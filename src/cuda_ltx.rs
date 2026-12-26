//! Whole LTX transformer passes on CUDA (LTX-2.5, LTX-2.3; [`LtxSession`], `crate::ltx::dit`):
//! both streams' rows stay in f32 device buffers through every block, and only a pass's inputs
//! (the rows after the patch projections, the text contexts, the modulation tables, the rotary
//! tables) go up and the rows after the last block come down for the output heads.
//!
//! The projections are the fast prefill GEMM of the language models' plans (`gemmh*_K`, stream-K:
//! f16 rows against the weights' values as f16, f32 sums) over the layers' own device copies:
//! bf16 as stored, ComfyUI's int8 ConvRot rows as their Q8 twins (`crate::ltx::device`), NVFP4
//! in ggml's blocks, LTX-2.3's scaled FP8 rows as E4M3 bytes (`K_F8`, their scale on the
//! outputs: `CudaBackend::upload_fp8`), the LoRA side paths as f16 layers. A GEMM's input rows are f16 after a
//! power of two per row (the largest |value| in [2^13, 2^14)), which the GEMM's consumer
//! multiplies back, written straight from the norm and modulation (`lt_rms_half` in
//! `cuda_ltx.cu`) or from the previous product with its bias, GELU or the heads' gates
//! (`lt_prep`); ConvRot inputs go through the regular Hadamard transform there. The gates'
//! logits are an f16 GEMM over the queries' input rows (their rows rotated alike). The side path `up (down x)` is a second pair of GEMMs, `down x` scaled by the
//! adapters' gains at run time (`Lin::side_gains`), `up`'s product added with its own row scale.
//!
//! Attention is MiniMax-H3's flash kernel (`minimax_h3/cuda.cu`, no score matrix): the video
//! stream's 128-wide heads with f16 operands (`half_attention`; else, and for the 64-wide heads
//! of the audio stream and of the audio-video cross-attention, operands as pairs of halves, about
//! float32), the values scaled per head into f16's range. Queries and keys are RMS-normed over
//! all heads and rotated in the split (rotate-half) form by `lt_heads`.
//!
//! Declined (the caller runs the CPU path, after one line saying why): a layer without a device
//! copy in a format the GEMMs take (VRAM short), a rotation other than ConvRot's 256-wide
//! groups, heads other than 64 or 128 wide or more than 64 of them, a pass whose activations are
//! not finite, not enough device memory for the activations.

use super::{F, MAX_DYNAMIC_SHARED, flash_smem, weight_kernels};
use crate::cuda::{CudaBackend, GemmH, GgKernels, Wg};
use crate::gpu::dit::{Lin, LtxAttn, LtxConnBlock, LtxIn, LtxModel, LtxPerturb, LtxSession};
use std::ffi::{CString, c_int, c_void};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

macro_rules! args {
    ($($v:expr),* $(,)?) => { [$( &$v as *const _ as *mut c_void ),*] };
}

static PASSES: AtomicU64 = AtomicU64::new(0);
static PASS_NS: AtomicU64 = AtomicU64::new(0);
static CONN: AtomicU64 = AtomicU64::new(0);
static CONN_NS: AtomicU64 = AtomicU64::new(0);

/// The stages of a pass's profile.
const STAGES: [&str; 8] = [
    "upload / download",
    "gemm",
    "attention",
    "norms / heads",
    "input rows",
    "residuals",
    "gate logits",
    "value planes",
];
static STAGE_NS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The passes run so far for `--profile`: their count and time, and with
/// [`crate::gpu::profiling`] the device time per stage (each stage then waits for the device).
pub(in crate::cuda) fn report() -> Option<String> {
    let (n, nc) = (PASSES.load(Relaxed), CONN.load(Relaxed));
    if n + nc == 0 {
        return None;
    }
    let ms = |a: &AtomicU64| a.load(Relaxed) as f64 / 1e6;
    let mut s = Vec::new();
    if n > 0 {
        s.push(format!("ltx: {n} whole transformer passes, {:.1} ms each", ms(&PASS_NS) / n as f64));
    }
    if nc > 0 {
        s.push(format!("ltx: {nc} connector passes, {:.1} ms each", ms(&CONN_NS) / nc as f64));
    }
    let mut s = s.join("\n  ");
    if STAGE_NS.iter().any(|a| a.load(Relaxed) != 0) {
        for (name, a) in STAGES.iter().zip(&STAGE_NS) {
            s.push_str(&format!("\n    {name:18} {:9.1} ms a pass", ms(a) / (n + nc) as f64));
        }
    }
    Some(s)
}

/// Says once per reason why whole passes are not taken.
fn note(why: &str) {
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut s = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !s.iter().any(|x| x == why) {
        eprintln!("[ltx cuda: no whole-pass session ({why}); running on the CPU]");
        s.push(why.to_string());
    }
}

/// `AttP` of `minimax_h3/cuda.cu` (without `FLASH_BIAS`).
#[repr(C)]
#[derive(Clone, Copy)]
struct AttP {
    qh: u64,
    ql: u64,
    kh: u64,
    kl: u64,
    vh: u64,
    vl: u64,
    vs: u64,
    out: u64,
    os: u64,
    n: u32,
    nk: u32,
    scale: f32,
    pad: u32,
}

/// `LtGain` of `cuda_ltx.cu`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LtGain {
    n: u32,
    start: [u32; 4],
    gain: [f32; 4],
}

struct Funcs {
    rms: F,
    rms_half: F,
    prep: F,
    heads: F,
    rows: F,
    glog: F,
    vs_fin: F,
    gadd: F,
    side_add: F,
    v_planes: F,
    /// [128 half, 128 split, 64 half, 64 split]; null when the device does not give a block its
    /// shared memory.
    attn: [F; 4],
}

/// The session's device buffers.
#[derive(Clone, Copy)]
enum B {
    Hv,
    Ha,
    Xf,
    Up,
    Xh,
    Rs,
    Xh2,
    Rs2,
    Q,
    K,
    V,
    Att,
    Tmp,
    G,
    Qp,
    Kp,
    Vp,
    QpL,
    KpL,
    VpL,
    Vs,
    /// The audio-video cross-attention's inputs: (half rows, row scales) of the video queries,
    /// audio keys, audio queries, video keys.
    XQv,
    RQv,
    XKa,
    RKa,
    XQa,
    RQa,
    XKv,
    RKv,
    CtxV,
    CtxA,
    CtxM,
    Vcos,
    Vsin,
    Acos,
    Asin,
    VCcos,
    VCsin,
    ACcos,
    ACsin,
    ClsV,
    ClsA,
    ModV,
    ModA,
    AvV,
    AvA,
    GateV,
    GateA,
    PromptV,
    PromptA,
    Stat,
    GateW,
    Gl,
    Vmax,
    U,
    Uh,
    Urs,
    Ys,
    Fix,
    Flag,
    N,
}

/// Float offsets into the static constants of one attention's biases, norms and gate.
#[derive(Clone, Copy, Default)]
struct AttnC {
    bq: usize,
    bk: usize,
    bv: usize,
    bo: Option<usize>,
    qn: usize,
    kn: usize,
    gw: usize,
    gb: usize,
}

#[derive(Clone, Copy, Default)]
struct StreamC {
    attn1: AttnC,
    attn2: AttnC,
    up_b: Option<usize>,
    down_b: Option<usize>,
}

#[derive(Clone, Copy, Default)]
struct BlockC {
    v: StreamC,
    a: StreamC,
    a2v: AttnC,
    v2a: AttnC,
}

/// The static constants of a model (floats, padded to 64 each) and the gates' weights as f16
/// rows (64 rows a gate, zeros past its heads; rotated as the queries' inputs are).
#[derive(Default)]
struct Consts(Vec<f32>, Vec<u16>);

impl Consts {
    fn put(&mut self, v: &[f32]) -> usize {
        let o = self.0.len();
        self.0.extend_from_slice(v);
        self.0.resize(self.0.len().next_multiple_of(64), 0.0);
        o
    }

    fn attn(&mut self, a: &LtxAttn) -> AttnC {
        AttnC {
            bq: self.put(a.q.bias.unwrap_or(&[])),
            bk: self.put(a.k.bias.unwrap_or(&[])),
            bv: self.put(a.v.bias.unwrap_or(&[])),
            bo: a.o.bias.map(|b| self.put(b)),
            qn: self.put(a.qn),
            kn: self.put(a.kn),
            gw: self.gate(a),
            gb: self.put(a.gate_b),
        }
    }

    /// The gate's weights into the f16 rows (their offset in halves).
    fn gate(&mut self, a: &LtxAttn) -> usize {
        let o = self.1.len();
        let n = a.q.n_in;
        let mut w = a.gate_w.to_vec();
        if a.q.rot.is_some() {
            // `G x = (G H) (H x)`: the rows in the queries' rotated basis.
            w.as_chunks_mut::<256>().0.iter_mut().for_each(|g| crate::hadamard::fwht_regular(g));
        }
        self.1.extend(w.iter().map(|&v| half::f16::from_f32(v).to_bits()));
        self.1.resize(o + 64 * n, 0);
        o
    }
}

/// A connector block's attention constants and feed-forward biases.
type ConnC = (AttnC, Option<usize>, Option<usize>);

/// A linear layer of a pass: its kernels and weights, and its side path's.
#[derive(Clone, Copy)]
struct L {
    k: GgKernels,
    w: Wg,
    n_out: u32,
    n_in: u32,
    rot: bool,
    side: Option<(GgKernels, Wg, GgKernels, Wg, u32)>,
    gains: LtGain,
}

pub(in crate::cuda) struct CudaLtx {
    be: &'static CudaBackend,
    f: Funcs,
    bufs: [(u64, usize); B::N as usize],
    /// The GEMM kernels of the gates' f16 rows.
    gate_k: GgKernels,
    /// The static constants uploaded for the model last run (its key) and their offsets.
    stat: Option<(usize, Vec<BlockC>)>,
    /// The same for the text connector last run.
    cstat: Option<(usize, Vec<ConnC>)>,
}

// SAFETY: the raw pointers are driver handles; every use binds the context, and the session is
// used behind its owner's lock.
unsafe impl Send for CudaLtx {}

impl Drop for CudaLtx {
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

/// The session's kernels (`minimax_h3/cuda.cu`'s flash attention and helpers, `cuda_ltx.cu`).
fn module(be: &CudaBackend) -> Option<*mut c_void> {
    let src = format!("{}\n{}", include_str!("minimax_h3/cuda.cu"), include_str!("cuda_ltx.cu"));
    match be.cached_module(&src, "ltx-{sm}", "ltx.cu") {
        Ok(m) => Some(m),
        Err(e) => {
            note(&format!("its kernels did not compile: {e}"));
            None
        }
    }
}

fn attn_layers<'l, 'a>(a: &'l LtxAttn<'a>) -> [&'l Lin<'a>; 4] {
    [&a.q, &a.k, &a.v, &a.o]
}

impl CudaLtx {
    pub(in crate::cuda) fn new(be: &'static CudaBackend) -> Option<Self> {
        if !be.bind() {
            return None;
        }
        let module = module(be)?;
        let get = |name: &str| -> Option<F> {
            let c = CString::new(name).ok()?;
            let mut f = std::ptr::null_mut();
            (unsafe { be.cu.cuModuleGetFunction(&mut f, module, c.as_ptr()) } == 0).then_some(f)
        };
        let flash = |name: &str, hd: usize, fq: usize, planes: usize| {
            get(name)
                .filter(|&f| unsafe { be.cu.cuFuncSetAttribute(f, MAX_DYNAMIC_SHARED, flash_smem(hd, fq, planes) as c_int) } == 0)
                .unwrap_or(std::ptr::null_mut())
        };
        let f = Funcs {
            rms: get("lt_rms_mod")?,
            rms_half: get("lt_rms_half")?,
            prep: get("lt_prep")?,
            heads: get("lt_heads")?,
            rows: get("lt_rows")?,
            glog: get("lt_gate_fin")?,
            vs_fin: get("lt_vs_fin")?,
            gadd: get("lt_gated_add")?,
            side_add: get("lt_side_add")?,
            v_planes: get("v_planes")?,
            attn: [
                flash("lt_attn_half", 128, 128, 1),
                flash("lt_attn_split", 128, 64, 2),
                flash("lt_attn_half64", 64, 128, 1),
                flash("lt_attn_split64", 64, 64, 2),
            ],
        };
        Some(Self {
            be,
            f,
            gate_k: be.gg_kernels(crate::ggml::GgmlType::F16)?,
            bufs: [(0, 0); B::N as usize],
            stat: None,
            cstat: None,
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

    /// Copies `v` to the start of buffer `b` (grown to hold it).
    fn upload<T>(&mut self, b: B, v: &[T]) -> bool {
        self.ensure(b, std::mem::size_of_val(v)) && (v.is_empty() || self.be.htod(self.at(b), v))
    }

    /// Frees every activation buffer (the next pass makes them again).
    fn release(&mut self) {
        if !self.be.bind() {
            return;
        }
        unsafe { self.be.cu.cuCtxSynchronize() };
        for b in self.bufs.iter_mut() {
            if b.0 != 0 {
                unsafe { self.be.cu.cuMemFree_v2(b.0) };
                *b = (0, 0);
            }
        }
        self.stat = None;
        self.cstat = None;
    }
}

/// The layer as the GEMMs take it (None: declined).
fn lin(be: &CudaBackend, l: &Lin) -> Option<L> {
    if !l.n_in.is_multiple_of(32) || !l.n_out.is_multiple_of(4) || l.rot.is_some_and(|g| g != 256 || !l.n_in.is_multiple_of(256)) {
        return None;
    }
    let (k, w) = weight_kernels(be, &l.w, l.dev, l.n_out, l.n_in)?;
    let side = match &l.side {
        None => None,
        Some((dn, up)) => {
            let (kd, wd) = weight_kernels(be, &dn.w, dn.dev, dn.n_out, dn.n_in)?;
            let (ku, wu) = weight_kernels(be, &up.w, up.dev, up.n_out, up.n_in)?;
            if dn.n_in != l.n_in || up.n_out != l.n_out || up.n_in != dn.n_out || !dn.n_out.is_multiple_of(32) {
                return None;
            }
            Some((kd, wd, ku, wu, dn.n_out as u32))
        }
    };
    if l.side_gains.len() > 4 {
        return None;
    }
    let mut gains = LtGain::default();
    for (i, &(s, g)) in l.side_gains.iter().enumerate() {
        gains.start[i] = s as u32;
        gains.gain[i] = g;
    }
    gains.n = l.side_gains.len() as u32;
    Some(L {
        k,
        w,
        n_out: l.n_out as u32,
        n_in: l.n_in as u32,
        rot: l.rot.is_some(),
        side,
        gains,
    })
}

/// One attention's layers.
struct AL {
    q: L,
    k: L,
    v: L,
    o: L,
    heads: usize,
    hd: usize,
}

fn attn_l(be: &CudaBackend, a: &LtxAttn) -> Option<AL> {
    let inner = a.heads * a.hd;
    let ok = matches!(a.hd, 64 | 128)
        && a.heads <= 64
        && a.q.rot == a.k.rot
        && a.k.rot == a.v.rot
        && a.q.n_out == inner
        && a.k.n_out == inner
        && a.v.n_out == inner
        && a.o.n_in == inner
        && a.k.n_in == a.v.n_in
        && a.q.bias.is_some_and(|b| b.len() == inner)
        && a.k.bias.is_some_and(|b| b.len() == inner)
        && a.v.bias.is_some_and(|b| b.len() == inner)
        && a.o.bias.is_none_or(|b| b.len() == a.o.n_out)
        && a.qn.len() == inner
        && a.kn.len() == inner
        && a.gate_w.len() == a.heads * a.q.n_in
        && a.gate_b.len() == a.heads;
    if !ok {
        return None;
    }
    Some(AL {
        q: lin(be, &a.q)?,
        k: lin(be, &a.k)?,
        v: lin(be, &a.v)?,
        o: lin(be, &a.o)?,
        heads: a.heads,
        hd: a.hd,
    })
}

/// The kernels of a pass over the session's buffers (all launches on the default stream, in
/// order).
struct Run<'s> {
    s: &'s CudaLtx,
    /// Attention operands as f16 for 128-wide heads.
    half_att: bool,
    eps: f32,
    stat: u64,
    prof: bool,
    tl: Instant,
}

impl Run<'_> {
    fn at(&self, b: B) -> u64 {
        self.s.at(b)
    }

    fn cf(&self, off: usize) -> u64 {
        self.stat + 4 * off as u64
    }

    fn mark(&mut self, stage: usize) {
        if self.prof {
            unsafe { self.s.be.cu.cuCtxSynchronize() };
            STAGE_NS[stage].fetch_add(self.tl.elapsed().as_nanos() as u64, Relaxed);
            self.tl = Instant::now();
        }
    }

    fn launch(&self, f: F, grid: (u32, u32), threads: u32, a: &mut [*mut c_void]) -> bool {
        self.s.be.launch(f, (grid.0.max(1), grid.1.max(1)), threads, a)
    }

    /// `y[rows][n_out] = xh[rows][n_in] W^T` (f16 rows `xs` halves apart, y rows `ys` floats apart).
    #[allow(clippy::too_many_arguments)]
    fn gemm_w(&self, k: &GgKernels, w: Wg, n_out: u32, n_in: u32, xh: u64, xs: usize, rows: usize, y: u64, ys: usize) -> bool {
        let be = self.s.be;
        let rows = rows as u32;
        let p = GemmH {
            xh,
            y,
            n_in,
            n_out,
            rows,
            xs: xs as u32,
            ys: ys as u32,
            mode: 0,
        };
        let fix = self.at(B::Fix);
        if let Some((f, g, threads, bm, bn, shm)) = crate::cuda::gemmh_stream_k(k, n_out, rows, n_in, w.rb) {
            be.launch_shm(f, (g, 1, 1), threads, shm, &mut args![w, p, fix])
                && be.launch(k.gemmhk_fix, (g, bm * bn / 1024), 256, &mut args![p, fix, bm, bn])
        } else {
            let (f, bm, bn) = crate::cuda::gemmh_tile(k, n_out, rows);
            be.launch(f, (n_out.div_ceil(bn), rows.div_ceil(bm)), 256, &mut args![w, p])
        }
    }

    /// The input rows of `l` from f32 rows `src` (`n` wide; overwritten when transformed): times
    /// `rs_in`, plus `bias`, GELU with `act`, times the heads' gates `g` (`(heads, hd)`), rotated
    /// when `l` is, into (xh, rs).
    #[allow(clippy::too_many_arguments)]
    fn prep(
        &self,
        src: u64,
        n: usize,
        rows: usize,
        rs_in: u64,
        bias: u64,
        act: bool,
        g: Option<(usize, usize)>,
        gains: LtGain,
        rot: bool,
        xh: B,
        rs: B,
    ) -> bool {
        let (gp, hd, heads) = match g {
            Some((h, d)) => (self.at(B::G), d as u32, h as u32),
            None => (0u64, 1u32, 1u32),
        };
        let (n, act, rot, xh, rs, flag) = (n as u32, act as u32, rot as u32, self.at(xh), self.at(rs), self.at(B::Flag));
        self.launch(
            self.s.f.prep,
            (rows as u32, 1),
            256,
            &mut args![src, n, rs_in, bias, act, gp, hd, heads, gains, rot, xh, rs, flag],
        )
    }

    /// `y = l x` (f32 outputs times the inverse row scale of the input `(xh, rs)`), with the side
    /// path added in the same frame.
    fn gemm(&self, l: &L, xh: B, rows: usize, y: u64) -> bool {
        let x = self.at(xh);
        let mut ok = self.gemm_w(&l.k, l.w, l.n_out, l.n_in, x, l.n_in as usize, rows, y, l.n_out as usize);
        if let Some((kd, wd, ku, wu, rank)) = &l.side {
            let (u, rk) = (self.at(B::U), *rank as usize);
            ok = ok
                && self.gemm_w(kd, *wd, *rank, l.n_in, x, l.n_in as usize, rows, u, rk)
                && self.prep(u, rk, rows, 0, 0, false, None, l.gains, false, B::Uh, B::Urs)
                && self.gemm_w(ku, *wu, l.n_out, *rank, self.at(B::Uh), rk, rows, self.at(B::Ys), l.n_out as usize);
            let (ys, urs, n) = (self.at(B::Ys), self.at(B::Urs), l.n_out);
            ok = ok
                && self.launch(
                    self.s.f.side_add,
                    ((n as usize).div_ceil(256).min(64) as u32, rows as u32),
                    256,
                    &mut args![y, ys, urs, n],
                );
        }
        ok
    }

    /// `ltx_rms_mod`: rows of `src` (n wide) into f32 rows of `dst`.
    #[allow(clippy::too_many_arguments)]
    fn rms(&self, src: u64, dst: u64, n: usize, rows: usize, tab: u64, ld_tab: usize, sc: usize, sh: usize, cls: u64, norm: bool) -> bool {
        let (ldx, nn, norm, eps, ld, sc, sh) = (n as u32, n as u32, norm as u32, self.eps, ld_tab as u32, sc as u32, sh as u32);
        self.launch(
            self.s.f.rms,
            (rows as u32, 1),
            256,
            &mut args![src, ldx, nn, norm, eps, tab, ld, sc, sh, cls, dst],
        )
    }

    /// [`Self::rms`] straight into a GEMM's input rows `out` (rotated with `rot`).
    #[allow(clippy::too_many_arguments)]
    fn rmsh(
        &mut self,
        src: u64,
        n: usize,
        rows: usize,
        tab: u64,
        ld_tab: usize,
        sc: usize,
        sh: usize,
        cls: u64,
        norm: bool,
        rot: bool,
        out: (B, B),
    ) -> bool {
        let ok = if n <= 4096 && n.is_multiple_of(if rot { 256 } else { 2 }) {
            let (ldx, nn, normu, eps, ld, scu, shu, rotu) = (
                n as u32,
                n as u32,
                norm as u32,
                self.eps,
                ld_tab as u32,
                sc as u32,
                sh as u32,
                rot as u32,
            );
            let (xh, rs, flag) = (self.at(out.0), self.at(out.1), self.at(B::Flag));
            self.launch(
                self.s.f.rms_half,
                (rows as u32, 1),
                256,
                &mut args![src, ldx, nn, normu, eps, tab, ld, scu, shu, cls, rotu, xh, rs, flag],
            )
        } else {
            self.rms(src, self.at(B::Xf), n, rows, tab, ld_tab, sc, sh, cls, norm)
                && self.prep(self.at(B::Xf), n, rows, 0, 0, false, None, LtGain::default(), rot, out.0, out.1)
        };
        self.mark(3);
        ok
    }

    /// `h[0..rows] += (Tmp rs + bias) gate`, gate `tab[cls][off..]` (tab 0: one).
    #[allow(clippy::too_many_arguments)]
    fn gated(&self, h: u64, n: usize, rows: usize, rs: B, bias: Option<usize>, tab: u64, ld_tab: usize, off: usize, cls: u64) -> bool {
        let (y, rs, b) = (self.at(B::Tmp), self.at(rs), bias.map_or(0, |o| self.cf(o)));
        let (ld, off, nn) = (ld_tab as u32, off as u32, n as u32);
        self.launch(
            self.s.f.gadd,
            (n.div_ceil(256).min(64) as u32, rows as u32),
            256,
            &mut args![h, y, rs, b, tab, ld, off, cls, nn],
        )
    }

    /// q / k planes of `rows` rows of `src` (`inner` wide, times `rs`, plus the bias at `bias`,
    /// normed with the weights at `norm`, rotated by `rope`).
    #[allow(clippy::too_many_arguments)]
    fn heads(
        &self,
        src: B,
        rs: B,
        inner: usize,
        hd: usize,
        bias: usize,
        norm: usize,
        rope: Option<(B, B)>,
        rows: usize,
        np: usize,
        hi: B,
        lo: Option<B>,
    ) -> bool {
        let (s, r, b, w, eps) = (self.at(src), self.at(rs), self.cf(bias), self.cf(norm), self.eps);
        let (c, sn) = rope.map_or((0, 0), |(c, s)| (self.at(c), self.at(s)));
        let (n, hd, np, hi, lo) = (inner as u32, hd as u32, np as u32, self.at(hi), lo.map_or(0, |b| self.at(b)));
        self.launch(
            self.s.f.heads,
            (rows as u32, 1),
            256,
            &mut args![s, n, r, b, w, eps, c, sn, hd, np, hi, lo],
        )
    }

    /// `out = y rs + bias` over rows of n.
    /// With `hd`, each head's largest |value| into Vmax.
    #[allow(clippy::too_many_arguments)]
    fn rows_of(&self, y: B, rs: B, bias: usize, n: usize, rows: usize, out: B, hd: Option<usize>) -> bool {
        let (y, r, b, o, nn) = (self.at(y), self.at(rs), self.cf(bias), self.at(out), n as u32);
        let (vm, hdu) = hd.map_or((0, 1u32), |h| (self.at(B::Vmax), h as u32));
        self.launch(
            self.s.f.rows,
            (n.div_ceil(256).min(64) as u32, rows as u32),
            256,
            &mut args![y, nn, r, b, o, vm, hdu],
        )
    }

    /// The attention of queries `qsrc` (f32 rows of `q.n_in`, `nq` of them) over keys / values
    /// from `kv` (f32 rows of `k.n_in`, `nk` of them; None: the queries' own), the out
    /// projection's product in Tmp (its input's row scale in Rs; the bias is the residual's).
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &mut self,
        a: &AL,
        c: &AttnC,
        (qx, qr): (B, B),
        nq: usize,
        kv: Option<(B, B, usize)>,
        qrope: Option<(B, B)>,
        krope: Option<(B, B)>,
    ) -> bool {
        let inner = a.heads * a.hd;
        let q_dim = a.q.n_in as usize;
        let (gb, heads) = (self.cf(c.gb), a.heads as u32);
        let nqu = nq as u32;
        let mut ok = true;
        // The gate: its f16 rows' product with the queries' input rows.
        let gk = self.s.gate_k;
        let gw = Wg {
            q: self.at(B::GateW) + 2 * c.gw as u64,
            rb: 2 * q_dim as u64,
            f: 1.0,
            sr: 1,
            sc: 1,
            ncb: 1,
            ..Wg::default()
        };
        let (gl, rs, gout, ld) = (self.at(B::Gl), self.at(qr), self.at(B::G), 64u32);
        ok = ok
            && self.gemm_w(&gk, gw, 64, q_dim as u32, self.at(qx), q_dim, nq, gl, 64)
            && self.launch(
                self.s.f.glog,
                (nq.div_ceil(4) as u32, 1),
                256,
                &mut args![gl, ld, rs, gb, heads, nqu, gout],
            );
        self.mark(6);
        ok = ok && self.gemm(&a.q, qx, nq, self.at(B::Q));
        let (nk, krs) = match kv {
            None => {
                ok = ok && self.gemm(&a.k, qx, nq, self.at(B::K)) && self.gemm(&a.v, qx, nq, self.at(B::V));
                (nq, qr)
            }
            Some((kx, kr, nk)) => {
                ok = ok && self.gemm(&a.k, kx, nk, self.at(B::K)) && self.gemm(&a.v, kx, nk, self.at(B::V));
                (nk, kr)
            }
        };
        self.mark(1);
        let split = !(a.hd == 128 && self.half_att);
        let np = nq.max(nk);
        let (lq, lk, lv) = if split {
            (Some(B::QpL), Some(B::KpL), Some(B::VpL))
        } else {
            (None, None, None)
        };
        ok = ok
            && self.heads(B::Q, qr, inner, a.hd, c.bq, c.qn, qrope, nq, np, B::Qp, lq)
            && self.heads(B::K, krs, inner, a.hd, c.bk, c.kn, krope, nk, np, B::Kp, lk)
            && self.rows_of(B::V, krs, c.bv, inner, nk, B::Att, Some(a.hd));
        self.mark(3);
        // The values' planes, scaled per head.
        let nkp = nk.next_multiple_of(64);
        let (att, xs, z, hdu, nku, nkpu, vs) = (
            self.at(B::Att),
            inner as u64,
            0u32,
            a.hd as u32,
            nk as u32,
            nkp as u32,
            self.at(B::Vs),
        );
        let (vh, vl, vm) = (self.at(B::Vp), lv.map_or(0, |b| self.at(b)), self.at(B::Vmax));
        ok = ok
            && self.launch(self.s.f.vs_fin, (1, 1), 64, &mut args![vm, heads, vs])
            && self.launch(
                self.s.f.v_planes,
                (nkp.div_ceil(2).div_ceil(256) as u32, (inner) as u32),
                256,
                &mut args![att, xs, z, hdu, hdu, nku, nkpu, vs, vh, vl],
            );
        self.mark(7);
        let (fi, fq, planes) = match (a.hd, split) {
            (128, false) => (0, 128, 1),
            (128, true) => (1, 64, 2),
            (_, false) => (2, 128, 1),
            (_, true) => (3, 64, 2),
        };
        let f = self.s.f.attn[fi];
        let p = AttP {
            qh: self.at(B::Qp),
            ql: lq.map_or(0, |b| self.at(b)),
            kh: self.at(B::Kp),
            kl: lk.map_or(0, |b| self.at(b)),
            vh,
            vl,
            vs,
            out: self.at(B::Att),
            os: inner as u64,
            n: np as u32,
            nk: nkp as u32,
            scale: 1.0 / (a.hd as f32).sqrt(),
            pad: 0,
        };
        ok = ok
            && !f.is_null()
            && self.s.be.launch_shm(
                f,
                (nq.div_ceil(fq) as u32, heads, 1),
                4 * fq as u32,
                flash_smem(a.hd, fq, planes),
                &mut args![p, nqu, nku],
            );
        self.mark(2);
        // The gate, then the out projection.
        ok = ok
            && self.prep(
                self.at(B::Att),
                inner,
                nq,
                0,
                0,
                false,
                Some((a.heads, a.hd)),
                LtGain::default(),
                a.o.rot,
                B::Xh,
                B::Rs,
            );
        self.mark(4);
        ok = ok && self.gemm(&a.o, B::Xh, nq, self.at(B::Tmp));
        self.mark(1);
        ok
    }

    /// A skipped self-attention (STG): `o(v(x) + bias)` into Tmp, no gate (`x`: the input rows).
    fn passthrough(&mut self, a: &AL, c: &AttnC, (xh, xr): (B, B), n: usize) -> bool {
        let inner = a.heads * a.hd;
        let mut ok = self.gemm(&a.v, xh, n, self.at(B::V)) && self.rows_of(B::V, xr, c.bv, inner, n, B::Att, None);
        ok =
            ok && self.prep(
                self.at(B::Att),
                inner,
                n,
                0,
                0,
                false,
                None,
                LtGain::default(),
                a.o.rot,
                B::Xh,
                B::Rs,
            ) && self.gemm(&a.o, B::Xh, n, self.at(B::Tmp));
        self.mark(1);
        ok
    }

    /// The feed-forward of `rows` input rows (Xh, Rs) into Tmp (row scale in Rs).
    fn ff(&mut self, up: &L, down: &L, up_b: Option<usize>, rows: usize) -> bool {
        let f = up.n_out as usize;
        let mut ok = self.gemm(up, B::Xh, rows, self.at(B::Up));
        self.mark(1);
        let (b, rs) = (up_b.map_or(0, |o| self.cf(o)), self.at(B::Rs));
        ok = ok
            && self.prep(
                self.at(B::Up),
                f,
                rows,
                rs,
                b,
                true,
                None,
                LtGain::default(),
                down.rot,
                B::Xh,
                B::Rs,
            );
        self.mark(4);
        ok = ok && self.gemm(down, B::Xh, rows, self.at(B::Tmp));
        self.mark(1);
        ok
    }
}

impl CudaLtx {
    fn flag_ok(&self) -> bool {
        let mut f = [0u32];
        unsafe { self.be.cu.cuMemcpyDtoH_v2(f.as_mut_ptr() as *mut c_void, self.at(B::Flag), 4) == 0 && f[0] == 0 }
    }

    fn run(
        &mut self,
        m: &LtxModel,
        v: &LtxIn,
        a: &LtxIn,
        ptb: &LtxPerturb,
        vout: &mut Vec<f32>,
        aout: &mut Vec<f32>,
    ) -> Result<(), String> {
        let be = self.be;
        let (dv, da) = (m.dim, m.audio_dim);
        if m.blocks.is_empty() || (v.rows == 0 && a.rows == 0) {
            return Err(String::new());
        }
        if !be.bind() {
            return Err("the device context".into());
        }
        if crate::gpu::exact() || crate::sd::ops::gpu_check::on() {
            return Err(String::new());
        }
        let no = || "a layer has no device kernels (its format, a rotation or VRAM)".to_string();
        struct SL {
            attn1: AL,
            attn2: AL,
            up: L,
            down: L,
        }
        struct BL {
            v: SL,
            a: SL,
            a2v: AL,
            v2a: AL,
        }
        let mut blocks = Vec::with_capacity(m.blocks.len());
        let mut rank = 64;
        let mut wide = 0;
        let mut sides = false;
        for b in &m.blocks {
            let stream = |s: &crate::gpu::dit::LtxStream| -> Option<SL> {
                Some(SL {
                    attn1: attn_l(be, &s.attn1)?,
                    attn2: attn_l(be, &s.attn2)?,
                    up: lin(be, &s.ff.up)?,
                    down: lin(be, &s.ff.down)?,
                })
            };
            let bl = BL {
                v: stream(&b.v).ok_or_else(no)?,
                a: stream(&b.a).ok_or_else(no)?,
                a2v: attn_l(be, &b.a2v).ok_or_else(no)?,
                v2a: attn_l(be, &b.v2a).ok_or_else(no)?,
            };
            for at in [&b.v.attn1, &b.v.attn2, &b.a.attn1, &b.a.attn2, &b.a2v, &b.v2a] {
                for l in attn_layers(at) {
                    if let Some((d, _)) = &l.side {
                        rank = rank.max(d.n_out);
                        sides = true;
                    }
                }
            }
            for l in [&b.v.ff.up, &b.v.ff.down, &b.a.ff.up, &b.a.ff.down] {
                if let Some((d, _)) = &l.side {
                    rank = rank.max(d.n_out);
                    sides = true;
                }
            }
            wide = wide.max(b.v.ff.up.n_out).max(b.a.ff.up.n_out);
            blocks.push(bl);
        }
        // Buffers.
        let (rv, ra, rc) = (v.rows, a.rows, v.n_ctx.max(a.n_ctx));
        let rmax = rv.max(ra).max(rc).max(1);
        let dmax = dv.max(da);
        let wide = wide.max(dmax);
        let np = rmax;
        let plane = np * dmax * 2;
        let vplane = rmax.next_multiple_of(64) * dmax * 2;
        let need = [
            (B::Hv, rv * dv * 4),
            (B::Ha, ra * da * 4),
            (B::Xf, rmax * dmax * 4),
            (B::Up, rmax * wide * 4),
            (B::Xh, rmax * wide * 2),
            (B::Rs, rmax * 4),
            (B::Xh2, rmax * dmax * 2),
            (B::Rs2, rmax * 4),
            (B::Q, rmax * dmax * 4),
            (B::K, rmax * dmax * 4),
            (B::V, rmax * dmax * 4),
            (B::Att, rmax * dmax * 4),
            (B::Tmp, rmax * dmax * 4),
            (B::G, rmax * 64 * 4),
            (B::Gl, rmax * 64 * 4),
            (B::Vmax, 256),
            (B::Qp, plane),
            (B::Kp, plane),
            (B::Vp, vplane),
            (B::QpL, plane),
            (B::KpL, plane),
            (B::VpL, vplane),
            (B::Vs, 64 * 4),
            (B::XQv, rv * dv * 2),
            (B::RQv, rv * 4),
            (B::XKa, ra * da * 2),
            (B::RKa, ra * 4),
            (B::XQa, ra * da * 2),
            (B::RQa, ra * 4),
            (B::XKv, rv * dv * 2),
            (B::RKv, rv * 4),
            (B::CtxM, rc * dmax * 4),
            (B::U, rmax * rank * 4),
            (B::Uh, rmax * rank * 2),
            (B::Urs, rmax * 4),
            (B::Ys, if sides { rmax * wide * 4 } else { 0 }),
            (B::Fix, crate::cuda::gemmh_fix_floats() * 4),
            (B::Flag, 4),
        ];
        for (b, bytes) in need {
            if bytes != 0 && !self.ensure(b, bytes) {
                let total = need.iter().map(|n| n.1).sum::<usize>() >> 20;
                self.release();
                return Err(format!("no device memory for the activations ({total} MB)"));
            }
        }
        // Static constants: once per model (the gates' weights change with a LoRA's strength).
        let key =
            (m.blocks[0].v.attn1.q.dev as *const _ as *const u8 as usize) ^ (m.blocks[0].v.attn1.gate_w.as_ptr() as usize).rotate_left(17);
        if self.stat.as_ref().map(|s| s.0) != Some(key) {
            let mut c = Consts::default();
            let mut offs = Vec::with_capacity(m.blocks.len());
            for b in &m.blocks {
                let mut stream = |s: &crate::gpu::dit::LtxStream| StreamC {
                    attn1: c.attn(&s.attn1),
                    attn2: c.attn(&s.attn2),
                    up_b: s.ff.up.bias.map(|b| c.put(b)),
                    down_b: s.ff.down.bias.map(|b| c.put(b)),
                };
                let (sv, sa) = (stream(&b.v), stream(&b.a));
                offs.push(BlockC {
                    v: sv,
                    a: sa,
                    a2v: c.attn(&b.a2v),
                    v2a: c.attn(&b.v2a),
                });
            }
            // (The transformer's constants go where the connector's were.)
            self.cstat = None;
            if !self.upload(B::Stat, &c.0) || !self.upload(B::GateW, &c.1) {
                return Err("no device memory for the constants".into());
            }
            self.stat = Some((key, offs));
        }
        let prof = crate::gpu::profiling();
        let t0 = Instant::now();
        let ok = self.upload(B::Hv, v.x)
            && self.upload(B::Ha, a.x)
            && self.upload(B::CtxV, v.ctx)
            && self.upload(B::CtxA, a.ctx)
            && self.upload(B::Vcos, v.cos)
            && self.upload(B::Vsin, v.sin)
            && self.upload(B::Acos, a.cos)
            && self.upload(B::Asin, a.sin)
            && self.upload(B::VCcos, v.ccos)
            && self.upload(B::VCsin, v.csin)
            && self.upload(B::ACcos, a.ccos)
            && self.upload(B::ACsin, a.csin)
            && self.upload(B::ClsV, v.cls)
            && self.upload(B::ClsA, a.cls)
            && self.upload(B::ModV, v.mods)
            && self.upload(B::ModA, a.mods)
            && self.upload(B::AvV, v.av)
            && self.upload(B::AvA, a.av)
            && self.upload(B::GateV, v.av_gate)
            && self.upload(B::GateA, a.av_gate)
            && self.upload(B::PromptV, v.prompt)
            && self.upload(B::PromptA, a.prompt)
            && self.upload(B::Flag, &[0u32])
            && self.upload(B::Vmax, &[0u32; 64]);
        if !ok {
            self.release();
            return Err("no device memory for the inputs".into());
        }
        let offs = std::mem::take(&mut self.stat.as_mut().unwrap().1);
        let mut r = Run {
            s: self,
            half_att: m.half_attention,
            eps: m.eps,
            stat: self.at(B::Stat),
            prof,
            tl: Instant::now(),
        };
        r.mark(0);
        let skip_self = |vid: bool, i: usize| {
            let s = if vid { &ptb.video_self } else { &ptb.audio_self };
            s.get(i).copied().unwrap_or(false)
        };
        let mut ok = true;
        for (i, b) in blocks.iter().enumerate() {
            if !ok {
                break;
            }
            let bc = &offs[i];
            for (vid, s, sc, sin) in [(true, &b.v, &bc.v, v), (false, &b.a, &bc.a, a)] {
                let (h, d, n) = if vid { (B::Hv, dv, sin.rows) } else { (B::Ha, da, sin.rows) };
                if n == 0 {
                    continue;
                }
                let cls = r.at(if vid { B::ClsV } else { B::ClsA });
                let ld = 9 * d;
                let tab = r.at(if vid { B::ModV } else { B::ModA }) + (i * sin.classes * ld * 4) as u64;
                let rope = if vid { (B::Vcos, B::Vsin) } else { (B::Acos, B::Asin) };
                let hp = r.at(h);
                // Self-attention.
                let x = (B::Xh, B::Rs);
                ok = ok && r.rmsh(hp, d, n, tab, ld, d, 0, cls, true, s.attn1.q.rot, x);
                ok = ok
                    && if skip_self(vid, i) {
                        r.passthrough(&s.attn1, &sc.attn1, x, n)
                    } else {
                        r.attention(&s.attn1, &sc.attn1, x, n, None, Some(rope), Some(rope))
                    };
                ok = ok && r.gated(hp, d, n, B::Rs, sc.attn1.bo, tab, ld, 2 * d, cls);
                // Text cross-attention: the context's own shift and scale.
                let (ctx, prompt) = if vid { (B::CtxV, B::PromptV) } else { (B::CtxA, B::PromptA) };
                let ptab = r.at(prompt) + (i * 2 * d * 4) as u64;
                let kv = (B::Xh2, B::Rs2);
                ok = ok
                    && r.rmsh(hp, d, n, tab, ld, 7 * d, 6 * d, cls, true, s.attn2.q.rot, x)
                    && r.rmsh(r.at(ctx), d, sin.n_ctx, ptab, 2 * d, d, 0, 0, false, s.attn2.k.rot, kv);
                ok = ok && sin.n_ctx > 0 && r.attention(&s.attn2, &sc.attn2, x, n, Some((kv.0, kv.1, sin.n_ctx)), None, None);
                ok = ok && r.gated(hp, d, n, B::Rs, sc.attn2.bo, tab, ld, 8 * d, cls);
                r.mark(5);
            }
            // Audio-video cross-attention over both streams as they are now.
            if ok && !ptb.cross && v.rows > 0 && a.rows > 0 {
                let tv = r.at(B::AvV) + (i * v.classes * 4 * dv * 4) as u64;
                let ta = r.at(B::AvA) + (i * a.classes * 4 * da * 4) as u64;
                let (cv, ca) = (r.at(B::ClsV), r.at(B::ClsA));
                let (hv, ha) = (r.at(B::Hv), r.at(B::Ha));
                ok = r.rmsh(hv, dv, v.rows, tv, 4 * dv, 0, dv, cv, true, b.a2v.q.rot, (B::XQv, B::RQv))
                    && r.rmsh(ha, da, a.rows, ta, 4 * da, 0, da, ca, true, b.a2v.k.rot, (B::XKa, B::RKa))
                    && r.rmsh(ha, da, a.rows, ta, 4 * da, 2 * da, 3 * da, ca, true, b.v2a.q.rot, (B::XQa, B::RQa))
                    && r.rmsh(hv, dv, v.rows, tv, 4 * dv, 2 * dv, 3 * dv, cv, true, b.v2a.k.rot, (B::XKv, B::RKv));
                ok =
                    ok && r.attention(
                        &b.a2v,
                        &bc.a2v,
                        (B::XQv, B::RQv),
                        v.rows,
                        Some((B::XKa, B::RKa, a.rows)),
                        Some((B::VCcos, B::VCsin)),
                        Some((B::ACcos, B::ACsin)),
                    ) && r.gated(hv, dv, v.rows, B::Rs, bc.a2v.bo, r.at(B::GateV) + (i * dv * 4) as u64, dv, 0, 0)
                        && r.attention(
                            &b.v2a,
                            &bc.v2a,
                            (B::XQa, B::RQa),
                            a.rows,
                            Some((B::XKv, B::RKv, v.rows)),
                            Some((B::ACcos, B::ACsin)),
                            Some((B::VCcos, B::VCsin)),
                        )
                        && r.gated(ha, da, a.rows, B::Rs, bc.v2a.bo, r.at(B::GateA) + (i * da * 4) as u64, da, 0, 0);
                r.mark(5);
            }
            // Feed-forwards.
            for (vid, s, sc, sin) in [(true, &b.v, &bc.v, v), (false, &b.a, &bc.a, a)] {
                let (h, d, n) = if vid { (B::Hv, dv, sin.rows) } else { (B::Ha, da, sin.rows) };
                if n == 0 || !ok {
                    continue;
                }
                let cls = r.at(if vid { B::ClsV } else { B::ClsA });
                let ld = 9 * d;
                let tab = r.at(if vid { B::ModV } else { B::ModA }) + (i * sin.classes * ld * 4) as u64;
                let hp = r.at(h);
                ok = r.rmsh(hp, d, n, tab, ld, 4 * d, 3 * d, cls, true, s.up.rot, (B::Xh, B::Rs));
                ok = ok && r.ff(&s.up, &s.down, sc.up_b, n) && r.gated(hp, d, n, B::Rs, sc.down_b, tab, ld, 5 * d, cls);
                r.mark(5);
            }
        }
        self.stat.as_mut().unwrap().1 = offs;
        if !ok {
            unsafe { be.cu.cuCtxSynchronize() };
            self.release();
            return Err("a kernel launch failed".into());
        }
        vout.clear();
        vout.resize(v.rows * dv, 0.0);
        aout.clear();
        aout.resize(a.rows * da, 0.0);
        let t = Instant::now();
        if !(be.dtoh(vout, self.at(B::Hv)) && be.dtoh(aout, self.at(B::Ha))) {
            self.release();
            return Err("a copy from the device failed".into());
        }
        if prof {
            STAGE_NS[0].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        }
        if !self.flag_ok() || vout.iter().chain(aout.iter()).any(|x| !x.is_finite()) {
            return Err("an activation is not finite".into());
        }
        PASSES.fetch_add(1, Relaxed);
        PASS_NS.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_connector(
        &mut self,
        blocks: &[LtxConnBlock],
        x: &[f32],
        rows: usize,
        cos: &[f32],
        sin: &[f32],
        eps: f32,
        half_att: bool,
        out: &mut Vec<f32>,
    ) -> Result<(), String> {
        let be = self.be;
        let Some(b0) = blocks.first() else { return Err(String::new()) };
        let d = b0.attn.q.n_in;
        if rows == 0 || x.len() != rows * d || cos.len() != rows * d / 2 || sin.len() != cos.len() {
            return Err(String::new());
        }
        if !be.bind() {
            return Err("the device context".into());
        }
        if crate::gpu::exact() || crate::sd::ops::gpu_check::on() {
            return Err(String::new());
        }
        let no = || "a connector layer has no device kernels".to_string();
        let mut bl = Vec::with_capacity(blocks.len());
        let (mut rank, mut wide) = (64, d);
        for b in blocks {
            let a = attn_l(be, &b.attn).ok_or_else(no)?;
            if b.attn.heads * b.attn.hd != d || b.attn.q.n_in != d || b.attn.k.n_in != d {
                return Err(no());
            }
            let (up, down) = (lin(be, &b.ff.up).ok_or_else(no)?, lin(be, &b.ff.down).ok_or_else(no)?);
            for l in attn_layers(&b.attn).into_iter().chain([&b.ff.up, &b.ff.down]) {
                if let Some((dn, _)) = &l.side {
                    rank = rank.max(dn.n_out);
                }
            }
            wide = wide.max(b.ff.up.n_out);
            bl.push((a, up, down));
        }
        let r = rows;
        let plane = r * d * 2;
        let vplane = r.next_multiple_of(64) * d * 2;
        let need = [
            (B::Hv, r * d * 4),
            (B::Xf, r * d * 4),
            (B::Up, r * wide * 4),
            (B::Xh, r * wide * 2),
            (B::Rs, r * 4),
            (B::Q, r * d * 4),
            (B::K, r * d * 4),
            (B::V, r * d * 4),
            (B::Att, r * d * 4),
            (B::Tmp, r * d * 4),
            (B::G, r * 64 * 4),
            (B::Gl, r * 64 * 4),
            (B::Vmax, 256),
            (B::Qp, plane),
            (B::Kp, plane),
            (B::Vp, vplane),
            (B::QpL, plane),
            (B::KpL, plane),
            (B::VpL, vplane),
            (B::Vs, 64 * 4),
            (B::U, r * rank * 4),
            (B::Uh, r * rank * 2),
            (B::Urs, r * 4),
            (B::Ys, r * wide * 4),
            (B::Fix, crate::cuda::gemmh_fix_floats() * 4),
            (B::Flag, 4),
        ];
        for (b, bytes) in need {
            if !self.ensure(b, bytes) {
                self.release();
                return Err("no device memory for the connector's activations".into());
            }
        }
        let key = (b0.attn.q.dev as *const _ as *const u8 as usize) ^ (b0.attn.gate_w.as_ptr() as usize).rotate_left(17);
        if self.cstat.as_ref().map(|s| s.0) != Some(key) {
            let mut c = Consts::default();
            let offs: Vec<_> = blocks
                .iter()
                .map(|b| (c.attn(&b.attn), b.ff.up.bias.map(|v| c.put(v)), b.ff.down.bias.map(|v| c.put(v))))
                .collect();
            // (The connector's constants go where the transformer's were.)
            self.stat = None;
            if !self.upload(B::Stat, &c.0) || !self.upload(B::GateW, &c.1) {
                return Err("no device memory for the constants".into());
            }
            self.cstat = Some((key, offs));
        }
        let t0 = Instant::now();
        if !(self.upload(B::Hv, x)
            && self.upload(B::Vcos, cos)
            && self.upload(B::Vsin, sin)
            && self.upload(B::Flag, &[0u32])
            && self.upload(B::Vmax, &[0u32; 64]))
        {
            self.release();
            return Err("no device memory for the inputs".into());
        }
        let offs = std::mem::take(&mut self.cstat.as_mut().unwrap().1);
        let mut run = Run {
            s: self,
            half_att,
            eps,
            stat: self.at(B::Stat),
            prof: crate::gpu::profiling(),
            tl: Instant::now(),
        };
        let mut ok = true;
        let hv = run.at(B::Hv);
        for ((a, up, down), (ac, ub, db)) in bl.iter().zip(&offs) {
            ok = ok
                && run.rmsh(hv, d, r, 0, 0, 0, 0, 0, true, a.q.rot, (B::Xh, B::Rs))
                && run.attention(a, ac, (B::Xh, B::Rs), r, None, Some((B::Vcos, B::Vsin)), Some((B::Vcos, B::Vsin)))
                && run.gated(hv, d, r, B::Rs, ac.bo, 0, 0, 0, 0)
                && run.rmsh(hv, d, r, 0, 0, 0, 0, 0, true, up.rot, (B::Xh, B::Rs))
                && run.ff(up, down, *ub, r)
                && run.gated(hv, d, r, B::Rs, *db, 0, 0, 0, 0);
        }
        self.cstat.as_mut().unwrap().1 = offs;
        out.clear();
        out.resize(rows * d, 0.0);
        if !ok || !be.dtoh(out, self.at(B::Hv)) {
            unsafe { be.cu.cuCtxSynchronize() };
            self.release();
            return Err("a kernel launch failed".into());
        }
        if !self.flag_ok() || out.iter().any(|v| !v.is_finite()) {
            return Err("an activation is not finite".into());
        }
        CONN.fetch_add(1, Relaxed);
        CONN_NS.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        Ok(())
    }
}

impl LtxSession for CudaLtx {
    fn forward(&mut self, m: &LtxModel, v: &LtxIn, a: &LtxIn, p: &LtxPerturb, vout: &mut Vec<f32>, aout: &mut Vec<f32>) -> bool {
        match self.run(m, v, a, p, vout, aout) {
            Ok(()) => true,
            Err(why) => {
                if !why.is_empty() {
                    note(&why);
                }
                false
            }
        }
    }

    fn connector(
        &mut self,
        blocks: &[LtxConnBlock],
        x: &[f32],
        rows: usize,
        cos: &[f32],
        sin: &[f32],
        eps: f32,
        half_attention: bool,
        out: &mut Vec<f32>,
    ) -> bool {
        match self.run_connector(blocks, x, rows, cos, sin, eps, half_attention, out) {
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

#[path = "cuda_ltx_na.rs"]
pub(in crate::cuda) mod na;

#[path = "cuda_ltx_voc.rs"]
pub(in crate::cuda) mod voc;

#[cfg(test)]
#[path = "cuda_ltx_tests.rs"]
mod tests;
