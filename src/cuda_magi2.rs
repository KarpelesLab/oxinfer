//! Whole MAGI-2-preview transformer passes on CUDA ([`Session`], `crate::magi2::dit`): the
//! residual (four hyper-connection streams of every token, modality order) stays in an f32
//! device buffer from the embedders through every layer to the output heads; only each
//! modality's input rows, the time rows, the permutation to token order and the rotary tables go
//! up, and the velocities come down. The embedders and heads are f32 tiled products
//! (`m2_sgemm`), the final norms in place (`m2_rms_rows`).
//!
//! Per layer and sublayer, chunk by chunk of rows: the mHC coefficients (the norm of the streams
//! times `phi`, sigmoids and the 20 Sinkhorn iterations) and the sublayer's input
//! (`m2_mhc_pre`), the sublayer's RMS norm (per modality) into the f16 rows of the GEMMs (f16
//! rows against the weights' values as f16, f32 sums: the bf16 projections on `m2hg_store` of
//! `cuda_magi2_gemm.cu`, quantized ones on the backend's `gemmh*_K`), then the stream mixing
//! with the output (`m2_mhc_post`). Attention: q / k RMS norms per head and the rotary embedding
//! into half planes in token order (`m2_heads`), FlashAttention-2's layout once per packed
//! sequence (`m2_fa256`: 32 queries a warp; `m2_fa`: 16, its value products summed per step in
//! f32) with one sink logit per head in the softmax's denominator, query heads over shared key /
//! value heads, the gate and the return to modality order (`m2_attn_out`). The MoE: the router
//! on the device (`m2_route`: float32 scores, sigmoid, top-k with `expert_bias`, the weights),
//! the entries grouped by expert (`m2_group`), the experts' gate / up product with the clamped
//! SwiGLU in its epilogue and the down product as grouped GEMMs over their device copies
//! (`gemmhxa_K`, `gemmhx_K`, one launch each for all experts, tiles of 64 or 128 entries; Q4 /
//! Q8 / bf16 as loaded), the weighted sum (`m2_moe_comb`), the merge, the shared and the
//! per-modality experts.
//!
//! Declined (the caller runs the host path, after one line saying why): streams other than 4,
//! heads other than 128 wide, query heads not a multiple of the key / value heads, a layer
//! without device kernels (its format or VRAM), more than 256 experts a head or MoE heads wider
//! than 512, not enough device memory for the activations, a pass whose activations are not
//! finite.

use super::{F, MAX_DYNAMIC_SHARED, flash_smem, weight_kernels};
use crate::cuda::{CudaBackend, CudaWeight, GemmH, GgKernels, MoeDev, Wg};
use crate::gpu::WeightRef;
use crate::gpu::dit::Lin;
use crate::magi2::dit::dev::{Input, Mlp, Model, Session};
use std::collections::HashMap;
use std::ffi::{CString, c_int, c_void};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

macro_rules! args {
    ($($v:expr),* $(,)?) => { [$( &$v as *const _ as *mut c_void ),*] };
}

static PASSES: AtomicU64 = AtomicU64::new(0);
static PASS_NS: AtomicU64 = AtomicU64::new(0);

/// The stages of a pass's profile ([`crate::gpu::profiling`]: each stage then waits for the
/// device).
const STAGES: [&str; 8] = [
    "upload / download",
    "mHC",
    "norms / rows",
    "gemm",
    "attention",
    "routing",
    "experts",
    "residuals",
];
static STAGE_NS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The passes so far for `--profile`.
pub(in crate::cuda) fn report() -> Option<String> {
    let n = PASSES.load(Relaxed);
    if n == 0 {
        return None;
    }
    let ms = |a: &AtomicU64| a.load(Relaxed) as f64 / 1e6;
    let mut s = format!("magi2: {n} whole transformer passes, {:.1} ms each", ms(&PASS_NS) / n as f64);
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
        eprintln!("[magi2 cuda: no whole-pass session ({why}); running layer by layer]");
        s.push(why.to_string());
    }
}

/// `AttP` of `minimax_h3/cuda.cu` compiled with `FLASH_SINK` (not `FLASH_BIAS`).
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
    sink: u64,
}

struct Funcs {
    mhc_pre: F,
    mhc_post: F,
    sgemm: F,
    put_time: F,
    rms_rows: F,
    norm_half: F,
    half: F,
    swiglu: F,
    heads: F,
    gate_fin: F,
    attn_out: F,
    /// MoE heads of at most 256 and 512.
    route: [F; 2],
    group: F,
    moe_act: F,
    moe_comb: F,
    vs_fin: F,
    v_planes: F,
    /// [half, split]; null when the device does not give a block its shared memory.
    attn: [F; 2],
    /// `m2_fa` and `m2_fa256` (FlashAttention-2's layout, f16 operands); null as above.
    fa: F,
    fa256: F,
    /// `m2hg_store` of `cuda_magi2_gemm.cu` (the bf16 projections; null as above, or
    /// `OXINFER_MAGI2_HGEMM=0`: the backend's `gemmh*_K`).
    hg: F,
}

/// Shared memory of a block of `m2_fa` (`M2_FA_SMEM`) and of `m2_fa256` (`M2_FA256_SMEM`).
const FA_SMEM: u32 = 128 * 256 + 2 * 64 * 256 + 2 * 128 * 64 * 2;
const FA256_SMEM: u32 = 256 * 256 + 2 * 32 * 256 + 2 * 128 * 32 * 2;

/// Which kernel runs the attention with f16 operands (`OXINFER_MAGI2_FA`: `old` MiniMax-H3's
/// flash kernel, `128` `m2_fa`; else `m2_fa256`).
fn fa_mode() -> usize {
    match std::env::var("OXINFER_MAGI2_FA").as_deref() {
        Ok("old") => 0,
        Ok("128") => 1,
        _ => 2,
    }
}

/// The session's device buffers.
#[derive(Clone, Copy)]
enum B {
    S,
    Coef,
    G,
    Qp,
    Kp,
    QpL,
    KpL,
    V,
    Vp,
    VpL,
    Vs,
    Vmax,
    Att,
    Cos,
    Sin,
    Perm,
    X,
    Xh,
    Rs,
    Y,
    Gl,
    Xh2,
    Rs2,
    Tmp,
    U1,
    U2,
    Xh3,
    Rs3,
    Xh4,
    Rs4,
    Tmp2,
    Tmp3,
    Mh,
    Rsm,
    Sel,
    SelW,
    List,
    Tiles,
    Raw,
    Acth,
    Rsa,
    D,
    Mo,
    Stat,
    Fix,
    Flag,
    In,
    Time,
    Out,
    N,
}

/// A linear layer as the GEMMs take it.
#[derive(Clone, Copy)]
struct L {
    k: GgKernels,
    w: Wg,
    n_out: u32,
    n_in: u32,
    /// bf16 rows (`m2hg_store` takes it).
    bf16: bool,
}

fn lin(be: &CudaBackend, l: &Lin) -> Option<L> {
    if !l.n_in.is_multiple_of(32) || !l.n_out.is_multiple_of(4) || l.rot.is_some() || l.side.is_some() || l.bias.is_some() {
        return None;
    }
    let (k, w) = weight_kernels(be, &l.w, l.dev, l.n_out, l.n_in)?;
    Some(L {
        k,
        w,
        n_out: l.n_out as u32,
        n_in: l.n_in as u32,
        bf16: matches!(l.w, WeightRef::Bf16(_)),
    })
}

fn lins(be: &CudaBackend, ls: &[Lin]) -> Option<Vec<L>> {
    let v: Vec<L> = ls.iter().map(|l| lin(be, l)).collect::<Option<_>>()?;
    (!v.is_empty() && v.iter().all(|l| l.n_in == v[0].n_in && l.n_out == v[0].n_out)).then_some(v)
}

/// A routed expert's matrix as the grouped GEMMs take it.
fn expert_wg(be: &CudaBackend, w: &WeightRef, cw: &CudaWeight, n_in: usize) -> Option<(GgKernels, Wg)> {
    match w {
        WeightRef::Bf16(_) => Some((
            be.gg_kernels(crate::ggml::GgmlType::BF16)?,
            Wg {
                q: cw.data,
                rb: 2 * n_in as u64,
                f: 1.0,
                sr: 1,
                sc: 1,
                ncb: 1,
                ..Wg::default()
            },
        )),
        WeightRef::Q8(_) | WeightRef::Q4(_) => be.quant_wg(w, cw, n_in),
        WeightRef::Gguf(_) => None,
    }
}

/// A MoE layer's expert tables on the device (`Wg` per expert, global expert order) and their
/// grouped GEMMs.
#[derive(Clone, Copy)]
struct Ex {
    tab_gu: u64,
    tab_d: u64,
    gx_gu: F,
    gx_d: F,
    /// `gemmhxa_K` of the gate / up format (null: none).
    gx_a: F,
    /// The down GEMM and the fused gate / up in tiles of 128 entries (null: none).
    gx_d2: F,
    gx_a2: F,
}

/// Whether the experts' gate / up GEMM runs fused with its activation (`gemmhxa_K`;
/// `OXINFER_MAGI2_MOE_FUSED=0`: f32 outputs, then `m2_moe_act`).
fn moe_fused() -> bool {
    std::env::var("OXINFER_MAGI2_MOE_FUSED").map_or(true, |v| v != "0")
}

/// Float offsets into the constants of one mHC half.
#[derive(Clone, Copy, Default)]
struct HalfC {
    phi: usize,
    sets: u32,
    par: usize,
}

/// A layer's constants.
#[derive(Clone, Copy, Default)]
struct LayerC {
    mhc_norm: usize,
    mhc_sets: u32,
    attn: HalfC,
    mlp: HalfC,
    pre_a: usize,
    sets_a: u32,
    qn: usize,
    kn: usize,
    sets_qk: u32,
    sink: Option<usize>,
    pre_m: usize,
    sets_m: u32,
    /// The router's transposed gate (`[heads][d_head][experts]`) and its bias.
    router: Option<(usize, usize)>,
}

/// The adapters' constants: per modality the embedder's weight, bias and n_in; for video and
/// audio the final norm, the head's weight and n_out.
#[derive(Clone, Copy, Default)]
struct AdaptC {
    embed: [(usize, usize, usize); 3],
    head: [(usize, usize, usize); 2],
}

#[derive(Default)]
struct Consts(Vec<f32>);

impl Consts {
    fn put(&mut self, v: &[f32]) -> usize {
        let o = self.0.len();
        self.0.extend_from_slice(v);
        self.0.resize(self.0.len().next_multiple_of(64), 0.0);
        o
    }
}

pub(in crate::cuda) struct CudaMagi2 {
    be: &'static CudaBackend,
    f: Funcs,
    bufs: [(u64, usize); B::N as usize],
    /// The constants of the model last run (its key) and their offsets.
    stat: Option<(usize, Vec<LayerC>, AdaptC)>,
    /// By the address of the experts' device state.
    experts: HashMap<usize, Ex>,
}

// SAFETY: the raw pointers are driver handles; every use binds the context, and the session is
// used behind its owner's lock.
unsafe impl Send for CudaMagi2 {}

impl Drop for CudaMagi2 {
    fn drop(&mut self) {
        if !self.be.bind() {
            return;
        }
        for b in &self.bufs {
            if b.0 != 0 {
                unsafe { self.be.cu.cuMemFree_v2(b.0) };
            }
        }
        for e in self.experts.values() {
            crate::cuda::mem_free(&self.be.cu, e.tab_gu);
            crate::cuda::mem_free(&self.be.cu, e.tab_d);
        }
    }
}

fn module(be: &CudaBackend) -> Option<*mut c_void> {
    let src = format!(
        "#define FLASH_SINK 1\n{}\n{}\n{}",
        include_str!("minimax_h3/cuda.cu"),
        include_str!("cuda_magi2.cu"),
        include_str!("cuda_magi2_gemm.cu")
    );
    match be.cached_module(&src, "magi2-{sm}", "magi2.cu") {
        Ok(m) => Some(m),
        Err(e) => {
            note(&format!("its kernels did not compile: {e}"));
            None
        }
    }
}

/// Rows `r0..r1` intersected with modality segment `seg` (start, len).
fn cut(seg: (usize, usize), r0: usize, r1: usize) -> (usize, usize) {
    (seg.0.max(r0), (seg.0 + seg.1).min(r1))
}

/// Entries of one expert per tile of `gemmhx_K` (its 64-row tile).
const MOE_BM: u32 = 64;

impl CudaMagi2 {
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
        let flash = |name: &str, fq: usize, planes: usize| {
            get(name)
                .filter(|&f| unsafe { be.cu.cuFuncSetAttribute(f, MAX_DYNAMIC_SHARED, flash_smem(128, fq, planes) as c_int) } == 0)
                .unwrap_or(std::ptr::null_mut())
        };
        let f = Funcs {
            mhc_pre: get("m2_mhc_pre")?,
            mhc_post: get("m2_mhc_post")?,
            sgemm: get("m2_sgemm")?,
            put_time: get("m2_put_time")?,
            rms_rows: get("m2_rms_rows")?,
            norm_half: get("m2_norm_half")?,
            half: get("m2_half")?,
            swiglu: get("m2_swiglu")?,
            heads: get("m2_heads")?,
            gate_fin: get("m2_gate_fin")?,
            attn_out: get("m2_attn_out")?,
            route: [get("m2_route")?, get("m2_route512")?],
            group: get("m2_group")?,
            moe_act: get("m2_moe_act")?,
            moe_comb: get("m2_moe_comb")?,
            vs_fin: get("m2_vs_fin")?,
            v_planes: get("v_planes")?,
            attn: [flash("m2_attn_half", 128, 1), flash("m2_attn_split", 64, 2)],
            fa: get("m2_fa")
                .filter(|&f| unsafe { be.cu.cuFuncSetAttribute(f, MAX_DYNAMIC_SHARED, FA_SMEM as c_int) } == 0)
                .unwrap_or(std::ptr::null_mut()),
            fa256: get("m2_fa256")
                .filter(|&f| unsafe { be.cu.cuFuncSetAttribute(f, MAX_DYNAMIC_SHARED, FA256_SMEM as c_int) } == 0)
                .unwrap_or(std::ptr::null_mut()),
            hg: std::env::var("OXINFER_MAGI2_HGEMM")
                .map_or(true, |v| v != "0")
                .then(|| get("m2hg_store"))
                .flatten()
                .filter(|&f| unsafe { be.cu.cuFuncSetAttribute(f, MAX_DYNAMIC_SHARED, crate::cuda::magi2_refiner::HG_SMEM as c_int) } == 0)
                .unwrap_or(std::ptr::null_mut()),
        };
        Some(Self {
            be,
            f,
            bufs: [(0, 0); B::N as usize],
            stat: None,
            experts: HashMap::new(),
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
    }

    fn flag_ok(&self) -> bool {
        let mut f = [0u32];
        unsafe { self.be.cu.cuMemcpyDtoH_v2(f.as_mut_ptr() as *mut c_void, self.at(B::Flag), 4) == 0 && f[0] == 0 }
    }

    /// The expert tables of a MoE layer (made once).
    fn experts_of(&mut self, m: &crate::magi2::dit::dev::Moe, d_head: usize) -> Option<Ex> {
        let key = m.experts as *const _ as *const u8 as usize;
        if let Some(e) = self.experts.get(&key) {
            return Some(*e);
        }
        let be = self.be;
        let md = m.experts.downcast_ref::<MoeDev>()?;
        let ne = m.heads * m.experts_per_head;
        if md.up.is_some() || md.gu.len() != ne || md.down.len() != ne || m.gate_up.len() != ne || m.down.len() != ne {
            return None;
        }
        let de = m.d_expert;
        let mut tg = Vec::with_capacity(ne);
        let mut td = Vec::with_capacity(ne);
        let null = std::ptr::null_mut;
        let (mut fg, mut fd, mut fa, mut fd2, mut fa2) = (null(), null(), null(), null(), null());
        for e in 0..ne {
            let (kg, wg) = expert_wg(be, &m.gate_up[e].as_ref(), &md.gu[e], d_head)?;
            let (kd, wd) = expert_wg(be, &m.down[e].as_ref(), &md.down[e], de)?;
            if e == 0 {
                (fg, fd, fa, fd2, fa2) = (kg.gemmhx, kd.gemmhx, kg.gemmhxa, kd.gemmhx2, kg.gemmhxa2);
            }
            if fg.is_null() || fd.is_null() || kg.gemmhx != fg || kd.gemmhx != fd {
                return None;
            }
            tg.push(wg);
            td.push(wd);
        }
        let up = |t: &[Wg]| be.upload_bytes(t.as_ptr() as *const u8, std::mem::size_of_val(t));
        let tab_gu = up(&tg)?;
        let Some(tab_d) = up(&td) else {
            crate::cuda::mem_free(&be.cu, tab_gu);
            return None;
        };
        let ex = Ex {
            tab_gu,
            tab_d,
            gx_gu: fg,
            gx_d: fd,
            gx_a: fa,
            gx_d2: fd2,
            gx_a2: fa2,
        };
        self.experts.insert(key, ex);
        Some(ex)
    }
}

/// A layer's GEMMs.
enum ML {
    Dense { up: Vec<L>, down: Vec<L>, halves: bool },
    Moe(Box<MoeL>),
}

/// A MoE layer's GEMMs, expert tables and routing.
struct MoeL {
    split: L,
    merge: L,
    shared_up: L,
    shared_down: L,
    modal_up: Vec<L>,
    modal_down: Vec<L>,
    halves: bool,
    ex: Ex,
    heads: usize,
    ne: usize,
    k: usize,
    de: usize,
    scale: f32,
    norm: bool,
    sigmoid: bool,
}

struct LL {
    qkv: Vec<L>,
    gate: Vec<L>,
    proj: Vec<L>,
    mlp: ML,
}

/// The kernels of a pass over the session's buffers (all launches on the default stream, in
/// order).
struct Run<'s> {
    s: &'s CudaMagi2,
    stat: u64,
    eps: f32,
    prof: bool,
    tl: Instant,
    /// Modality bounds of the sorted rows (end of video, end of audio).
    c0: u32,
    c1: u32,
    segs: [(usize, usize); 3],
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

    /// `y[rows][n_out] = xh[rows][n_in] W^T` (f16 rows, f32 outputs rows of n_out).
    fn gemm(&self, l: &L, xh: u64, rows: usize, y: u64) -> bool {
        if rows == 0 {
            return true;
        }
        let be = self.s.be;
        let (n_in, n_out, w) = (l.n_in, l.n_out, l.w);
        let rows = rows as u32;
        if l.bf16 && !self.s.f.hg.is_null() && n_out >= 64 && w.rb == 2 * n_in as u64 {
            let p = crate::cuda::magi2_refiner::M2Hg {
                xh,
                w: w.q,
                y,
                rs: 0,
                rows,
                n_out,
                n_in,
                lda: n_in,
                ldy: n_out,
                f: w.f,
            };
            let hs = crate::cuda::magi2_refiner::HG_SMEM;
            return be.launch_shm(
                self.s.f.hg,
                crate::cuda::magi2_refiner::hg_grid(n_out, rows),
                256,
                hs,
                &mut args![p],
            );
        }
        let p = GemmH {
            xh,
            y,
            n_in,
            n_out,
            rows,
            xs: n_in,
            ys: n_out,
            mode: 0,
        };
        let fix = self.at(B::Fix);
        if let Some((f, g, threads, bm, bn, shm)) = crate::cuda::gemmh_stream_k(&l.k, n_out, rows, n_in, w.rb) {
            be.launch_shm(f, (g, 1, 1), threads, shm, &mut args![w, p, fix])
                && be.launch(l.k.gemmhk_fix, (g, bm * bn / 1024), 256, &mut args![p, fix, bm, bn])
        } else {
            let (f, bm, bn) = crate::cuda::gemmh_tile(&l.k, n_out, rows);
            be.launch(f, (n_out.div_ceil(bn), rows.div_ceil(bm)), 256, &mut args![w, p])
        }
    }

    /// One projection per modality (or one) over the chunk's rows `r0..r0 + n` (local row 0).
    fn mgemm(&self, ls: &[L], r0: usize, n: usize, xh: u64, y: u64) -> bool {
        if ls.len() == 1 {
            return self.gemm(&ls[0], xh, n, y);
        }
        let (ni, no) = (ls[0].n_in as u64, ls[0].n_out as u64);
        let mut ok = true;
        for (m, l) in ls.iter().enumerate().take(3) {
            let (a, b) = cut(self.segs[m], r0, r0 + n);
            if b > a {
                let lo = (a - r0) as u64;
                ok = ok && self.gemm(l, xh + 2 * lo * ni, b - a, y + 4 * lo * no);
            }
        }
        ok
    }

    #[allow(clippy::too_many_arguments)]
    fn norm_half(&self, x: u64, n: usize, rows: usize, w: usize, sets: u32, row0: usize, xh: B, rs: B) -> bool {
        let (nn, ld, w, c0, c1, r0, eps) = (n as u32, n as u32, self.cf(w), self.c0, self.c1, row0 as u32, self.eps);
        let (xh, rs, flag) = (self.at(xh), self.at(rs), self.at(B::Flag));
        self.launch(
            self.s.f.norm_half,
            (rows as u32, 1),
            256,
            &mut args![x, nn, ld, w, sets, c0, c1, r0, eps, xh, rs, flag],
        )
    }

    fn half(&self, x: u64, n: usize, rows: usize, rs_in: u64, xh: B, rs: B) -> bool {
        let (nn, xh, rs, flag) = (n as u32, self.at(xh), self.at(rs), self.at(B::Flag));
        self.launch(self.s.f.half, (rows as u32, 1), 256, &mut args![x, nn, rs_in, xh, rs, flag])
    }

    #[allow(clippy::too_many_arguments)]
    fn swiglu(&self, u: B, f: usize, halves: bool, rows: usize, rs_in: B, xh: B, rs: B) -> bool {
        let (u, fu, hv, ri, xh, rs, flag) = (
            self.at(u),
            f as u32,
            halves as u32,
            self.at(rs_in),
            self.at(xh),
            self.at(rs),
            self.at(B::Flag),
        );
        self.launch(self.s.f.swiglu, (rows as u32, 1), 256, &mut args![u, fu, hv, ri, xh, rs, flag])
    }

    /// mHC before a sublayer over rows r0..r0 + n: the coefficients into Coef, the input into X.
    fn mhc_pre(&self, n: usize, r0: usize, c: usize, lc: &LayerC, h: &HalfC) -> bool {
        let w = 4 * c;
        let s = self.at(B::S) + (r0 * w * 4) as u64;
        let (rows, cu, nw, nws, phi, sets, par) = (
            n as u32,
            c as u32,
            self.cf(lc.mhc_norm),
            lc.mhc_sets,
            self.cf(h.phi),
            h.sets,
            self.cf(h.par),
        );
        let (c0, c1, row0, eps) = (self.c0, self.c1, r0 as u32, self.eps);
        let (coef, xin) = (self.at(B::Coef) + (r0 * 20 * 4) as u64, self.at(B::X));
        self.launch(
            self.s.f.mhc_pre,
            (n.div_ceil(4) as u32, 1),
            256,
            &mut args![s, rows, cu, nw, nws, phi, sets, par, c0, c1, row0, eps, coef, xin],
        )
    }

    /// mHC after a sublayer over rows r0..r0 + n with the outputs `ys` (rows of c, their scales).
    fn mhc_post(&self, n: usize, r0: usize, c: usize, ys: &[(B, B)]) -> bool {
        let s = self.at(B::S) + (r0 * 4 * c * 4) as u64;
        let coef = self.at(B::Coef) + (r0 * 20 * 4) as u64;
        let y = |i: usize| ys.get(i).map_or((0u64, 0u64), |&(y, r)| (self.at(y), self.at(r)));
        let ((y1, r1), (y2, r2), (y3, r3)) = (y(0), y(1), y(2));
        let cu = c as u32;
        self.launch(
            self.s.f.mhc_post,
            (n as u32, 1),
            256,
            &mut args![s, cu, coef, y1, r1, y2, r2, y3, r3],
        )
    }
}

impl CudaMagi2 {
    #[allow(clippy::too_many_lines)]
    fn run(&mut self, m: &Model, x: &Input, out: &mut Vec<f32>) -> Result<(), String> {
        let be = self.be;
        let t = x.perm.len();
        let (n, c, hq, hkv, hd, half) = (m.streams, m.hidden, m.heads, m.kv_heads, m.head_dim, m.rope_half);
        let w = n * c;
        if m.layers.is_empty() || t == 0 {
            return Err(String::new());
        }
        if n != 4
            || hd != 128
            || hkv == 0
            || !hq.is_multiple_of(hkv)
            || hq > 64
            || !half.is_multiple_of(4)
            || 2 * half > hd
            || !c.is_multiple_of(256)
        {
            return Err(format!("streams {n}, heads {hq} / {hkv} of {hd}, hidden {c}"));
        }
        let ad = &m.adapters;
        let ins = ad.embed.map(|e| e.2);
        let cout = ad.head.iter().map(|h| h.2).max().unwrap_or(0);
        if x.x.len() != x.counts.iter().zip(ins).map(|(c, n)| c * n).sum::<usize>()
            || !(x.time.is_empty() || (x.time.len() == t * x.time_channels && x.time_channels <= w))
            || ad.embed.iter().any(|e| e.0.len() != w * e.2 || e.1.len() != w)
            || ad.head.iter().any(|h| h.0.len() != w || h.1.len() != w * h.2)
            || x.cos.len() != t * half
            || x.sin.len() != t * half
            || x.counts.iter().sum::<usize>() != t
            || x.cu.first() != Some(&0)
            || x.cu.last() != Some(&t)
        {
            return Err("the inputs' sizes".into());
        }
        if !be.bind() {
            return Err("the device context".into());
        }
        if crate::gpu::exact() {
            return Err("exact products asked (gpu::set_exact)".into());
        }
        let no = || "a layer has no device kernels (its format or VRAM)".to_string();
        // The layers' GEMMs and the widest of each buffer.
        let (hqd, qw) = (hq * hd, (hq + 2 * hkv) * hd);
        let mut ll = Vec::with_capacity(m.layers.len());
        let (mut wy, mut wx2, mut wu1, mut wu2, mut moe_dims, mut mnh) =
            (qw, hqd.max(c), 0usize, 0usize, None::<(usize, usize, usize, usize)>, 0usize);
        for l in &m.layers {
            let a = &l.attn;
            let qkv = lins(be, &a.qkv).ok_or_else(no)?;
            let gate = lins(be, &a.gate).ok_or_else(no)?;
            let proj = lins(be, &a.proj).ok_or_else(no)?;
            if qkv[0].n_in as usize != c
                || qkv[0].n_out as usize != qw
                || gate[0].n_out as usize != hq
                || proj[0].n_in as usize != hqd
                || proj[0].n_out as usize != c
            {
                return Err(no());
            }
            let mlp = match &l.mlp {
                Mlp::Dense(d) => {
                    let (up, down) = (lins(be, &d.up).ok_or_else(no)?, lins(be, &d.down).ok_or_else(no)?);
                    let f = down[0].n_in as usize;
                    if up[0].n_in as usize != c || up[0].n_out as usize != 2 * f || down[0].n_out as usize != c || !f.is_multiple_of(2) {
                        return Err(no());
                    }
                    wy = wy.max(2 * f);
                    wx2 = wx2.max(f);
                    ML::Dense {
                        up,
                        down,
                        halves: d.halves,
                    }
                }
                Mlp::Moe(mo) => {
                    let one = |l: &Lin| lin(be, l).ok_or_else(no);
                    let (split, merge, shared_up, shared_down) =
                        (one(&mo.split)?, one(&mo.merge)?, one(&mo.shared_up)?, one(&mo.shared_down)?);
                    let (modal_up, modal_down) = (lins(be, &mo.modal_up).ok_or_else(no)?, lins(be, &mo.modal_down).ok_or_else(no)?);
                    let sp = split.n_out as usize;
                    let (nh, ne, k, de) = (mo.heads, mo.experts_per_head, mo.top_k, mo.d_expert);
                    if nh == 0 || !sp.is_multiple_of(nh) {
                        return Err(no());
                    }
                    let dh = sp / nh;
                    if ne > 256
                        || dh > 512
                        || !dh.is_multiple_of(32)
                        || !de.is_multiple_of(32)
                        || k == 0
                        || k > 32
                        || k > ne
                        || nh * ne > 4096
                    {
                        return Err(format!("MoE heads {nh} of {dh}, {ne} experts each, {k} active, {de} wide"));
                    }
                    let (si, mi) = (shared_down.n_in as usize, modal_down[0].n_in as usize);
                    if split.n_in as usize != c
                        || merge.n_in as usize != sp
                        || merge.n_out as usize != c
                        || shared_up.n_out as usize != 2 * si
                        || modal_up[0].n_out as usize != 2 * mi
                        || shared_down.n_out as usize != c
                        || modal_down[0].n_out as usize != c
                        || mo.router.len() != nh * ne * dh
                        || mo.bias.len() != nh * ne
                    {
                        return Err(no());
                    }
                    let ex = self
                        .experts_of(mo, dh)
                        .ok_or_else(|| "the routed experts have no device tables".to_string())?;
                    wy = wy.max(sp);
                    wx2 = wx2.max(sp);
                    mnh = mnh.max(nh);
                    wu1 = wu1.max(2 * si);
                    wu2 = wu2.max(2 * mi);
                    let d = moe_dims.get_or_insert((0, 0, 0, 0));
                    *d = (d.0.max(sp), d.1.max(nh * k), d.2.max(de), d.3.max(dh));
                    ML::Moe(Box::new(MoeL {
                        split,
                        merge,
                        shared_up,
                        shared_down,
                        modal_up,
                        modal_down,
                        halves: mo.halves,
                        ex,
                        heads: nh,
                        ne,
                        k,
                        de,
                        scale: mo.route_scale,
                        norm: mo.route_norm,
                        sigmoid: mo.sigmoid,
                    }))
                }
            };
            ll.push(LL { qkv, gate, proj, mlp });
        }
        // Rows per chunk of the row-wise stages.
        let ch = if m.chunk > 0 { m.chunk } else { 8192 };
        let r = t.min(ch);
        let split = m.split_attention || self.f.attn[0].is_null();
        let plane = hq * t * hd * 2;
        let kplane = hkv * t * hd * 2;
        let tk = t.next_multiple_of(64);
        let vplane = hkv * hd * tk * 2;
        let (sp, ek, de, dh) = moe_dims.unwrap_or((0, 0, 0, 0));
        let fused = moe_fused()
            && ll.iter().all(|l| match &l.mlp {
                ML::Moe(mo) => !mo.ex.gx_a.is_null() && mo.de.is_multiple_of(64),
                ML::Dense { .. } => true,
            });
        let ents = r * ek;
        let maxt = if ek > 0 {
            ents.div_ceil(MOE_BM as usize)
                + m.layers
                    .iter()
                    .map(|l| {
                        if let Mlp::Moe(mo) = &l.mlp {
                            mo.heads * mo.experts_per_head
                        } else {
                            0
                        }
                    })
                    .max()
                    .unwrap_or(0)
        } else {
            0
        };
        if maxt > 65535 {
            return Err(format!("{ents} expert entries a chunk"));
        }
        let need = [
            (B::S, t * w * 4),
            (B::In, x.x.len() * 4),
            (B::Time, x.time.len() * 4),
            (B::Out, t * cout * 4),
            (B::Coef, t * 20 * 4),
            (B::G, t * hq * 4),
            (B::Qp, plane),
            (B::Kp, kplane),
            (B::QpL, if split { plane } else { 0 }),
            (B::KpL, if split { kplane } else { 0 }),
            (B::V, t * hkv * hd * 4),
            (B::Vp, vplane),
            (B::VpL, if split { vplane } else { 0 }),
            (B::Vs, 64 * 4),
            (B::Vmax, 64 * 4),
            (B::Att, t * hqd * 4),
            (B::Cos, t * half * 4),
            (B::Sin, t * half * 4),
            (B::Perm, t * 4),
            (B::X, r * c * 4),
            (B::Xh, r * c * 2),
            (B::Rs, r * 4),
            (B::Y, r * wy * 4),
            (B::Gl, r * hq * 4),
            (B::Xh2, r * wx2 * 2),
            (B::Rs2, r * 4),
            (B::Tmp, r * c * 4),
            (B::U1, r * wu1 * 4),
            (B::U2, r * wu2 * 4),
            (B::Xh3, r * wu1 * 2),
            (B::Rs3, r * 4),
            (B::Xh4, r * wu2 * 2),
            (B::Rs4, r * 4),
            (B::Tmp2, if ek > 0 { r * c * 4 } else { 0 }),
            (B::Tmp3, if ek > 0 { r * c * 4 } else { 0 }),
            (B::Mh, r * sp * 2),
            (B::Rsm, r * mnh * 4),
            (B::Sel, ents * 4),
            (B::SelW, ents * 4),
            (B::List, ents * 4),
            (B::Tiles, (1 + 3 * maxt) * 4),
            (B::Raw, if fused { 0 } else { ents * 2 * de * 4 }),
            (B::Acth, ents * de * 2),
            (B::Rsa, ents * 4),
            (B::D, ents * dh * 4),
            (B::Mo, r * sp * 4),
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
        // Constants: once per model.
        if self.stat.as_ref().map(|s| s.0) != Some(m.key) {
            let mut k = Consts::default();
            let mut offs = Vec::with_capacity(m.layers.len());
            let kk = 2 * n + n * n;
            for l in &m.layers {
                let mut half_c = |h: &crate::magi2::dit::dev::MhcHalf| -> Result<HalfC, String> {
                    if h.phi.len() != h.sets * w * kk || h.bias.len() != kk || !(h.sets == 1 || h.sets == 3) {
                        return Err("an mHC layout".into());
                    }
                    let mut par = h.alpha.to_vec();
                    par.extend_from_slice(&h.bias);
                    Ok(HalfC {
                        phi: k.put(h.phi),
                        sets: h.sets as u32,
                        par: k.put(&par),
                    })
                };
                let (ha, hm) = (half_c(&l.mhc.attn)?, half_c(&l.mhc.mlp)?);
                let a = &l.attn;
                let sets = |v: &[f32], n: usize| -> Result<u32, String> {
                    let s = v.len() / n;
                    if v.len() != s * n || s > 3 || s == 2 {
                        return Err("a norm's weights".into());
                    }
                    Ok(s as u32)
                };
                let sink = match a.sinks {
                    Some(sk) if !sk.is_empty() && sk.len().is_multiple_of(hq) => {
                        let lse: Vec<f32> = (0..hq)
                            .map(|h| {
                                let v: Vec<f32> = sk.chunks(hq).map(|r| r[h]).collect();
                                let mx = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                                mx + v.iter().map(|x| (x - mx).exp()).sum::<f32>().ln()
                            })
                            .collect();
                        Some(k.put(&lse))
                    }
                    Some(_) => return Err("the sinks' shape".into()),
                    None => None,
                };
                let (pre_m, sets_m, router) = match &l.mlp {
                    Mlp::Dense(d) => (k.put(d.pre_norm), sets(d.pre_norm, c)?, None),
                    Mlp::Moe(mo) => {
                        let (nh, ne) = (mo.heads, mo.experts_per_head);
                        let dh = mo.router.len() / (nh * ne).max(1);
                        // `[nh][ne][dh]` -> `[nh][dh][ne]`.
                        let mut gt = vec![0f32; mo.router.len()];
                        for h in 0..nh {
                            for e in 0..ne {
                                for i in 0..dh {
                                    gt[(h * dh + i) * ne + e] = mo.router[(h * ne + e) * dh + i];
                                }
                            }
                        }
                        (k.put(mo.pre_norm), sets(mo.pre_norm, c)?, Some((k.put(&gt), k.put(mo.bias))))
                    }
                };
                offs.push(LayerC {
                    mhc_norm: k.put(l.mhc.norm),
                    mhc_sets: sets(l.mhc.norm, w)?,
                    attn: ha,
                    mlp: hm,
                    pre_a: k.put(a.pre_norm),
                    sets_a: sets(a.pre_norm, c)?,
                    qn: k.put(a.q_norm),
                    kn: k.put(a.k_norm),
                    sets_qk: sets(a.q_norm, hd)?.max(sets(a.k_norm, hd)?),
                    sink,
                    pre_m,
                    sets_m,
                    router,
                });
            }
            let mut adc = AdaptC::default();
            for (i, e) in ad.embed.iter().enumerate() {
                adc.embed[i] = (k.put(e.0), k.put(e.1), e.2);
            }
            for (i, h) in ad.head.iter().enumerate() {
                adc.head[i] = (k.put(h.0), k.put(h.1), h.2);
            }
            if !self.upload(B::Stat, &k.0) {
                return Err("no device memory for the constants".into());
            }
            self.stat = Some((m.key, offs, adc));
        }
        let prof = crate::gpu::profiling();
        let t0 = Instant::now();
        // Parity checks (`magi2::dit::Dit::probe_layers`): a residual in place of the embedders,
        // the residual after the layers handed back in place of the heads.
        let probe = crate::magi2::dit::take_probe_residual();
        if let Some(s0) = &probe
            && (s0.len() != t * w || !self.upload(B::S, s0))
        {
            self.release();
            return Err("the probe's residual".into());
        }
        let ok = self.upload(B::In, x.x)
            && self.upload(B::Time, x.time)
            && self.upload(B::Perm, x.perm)
            && self.upload(B::Cos, x.cos)
            && self.upload(B::Sin, x.sin)
            && self.upload(B::Flag, &[0u32])
            && self.upload(B::Vmax, &[0u32; 64]);
        if !ok {
            self.release();
            return Err("no device memory for the inputs".into());
        }
        let offs = std::mem::take(&mut self.stat.as_mut().unwrap().1);
        let adc = self.stat.as_ref().unwrap().2;
        let [cv, ca, ct] = x.counts;
        let mut run = Run {
            s: self,
            stat: self.at(B::Stat),
            eps: crate::magi2::nn::EPS,
            prof,
            tl: Instant::now(),
            c0: cv as u32,
            c1: (cv + ca) as u32,
            segs: [(0, cv), (cv, ca), (cv + ca, ct)],
        };
        run.mark(0);
        let ok = (probe.is_some() || run.embed(&adc, w, x.time_channels, !x.time.is_empty()))
            && run.layers(&ll, &offs, t, r, c, (hq, hkv), hd, half, split, (fused, m.moe_tile), x.cu)
            && (probe.is_some() || run.head(&adc, w, cout));
        self.stat.as_mut().unwrap().1 = offs;
        if !ok {
            unsafe { be.cu.cuCtxSynchronize() };
            self.release();
            return Err("a kernel launch failed".into());
        }
        out.clear();
        out.resize(t * if probe.is_some() { w } else { cout }, 0.0);
        let td = Instant::now();
        if !be.dtoh(out, self.at(if probe.is_some() { B::S } else { B::Out })) {
            self.release();
            return Err("a copy from the device failed".into());
        }
        if prof {
            STAGE_NS[0].fetch_add(td.elapsed().as_nanos() as u64, Relaxed);
        }
        if !self.flag_ok() || out.iter().any(|v| !v.is_finite()) {
            return Err("an activation is not finite".into());
        }
        // Parity checks (`magi2::dit::capture_session_routes`): the last MoE layer's selections
        // of its last chunk.
        if ents > 0 && crate::magi2::dit::session_routes_wanted() {
            let mut sel = vec![0f32; ents];
            if be.dtoh(&mut sel, self.at(B::Sel)) {
                crate::magi2::dit::put_session_routes(sel.iter().map(|v| v.to_bits()).collect());
            }
        }
        PASSES.fetch_add(1, Relaxed);
        PASS_NS.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        if crate::magi2::nn::trace() {
            let attn = if split {
                "split"
            } else if fa_mode() == 2 && !self.f.fa256.is_null() {
                "fa2 256"
            } else if fa_mode() >= 1 && !self.f.fa.is_null() {
                "fa2 128"
            } else {
                "flash"
            };
            eprintln!(
                "[magi2 cuda: whole pass of {t} rows in {:.1} ms; attention {attn}, experts' activation {}]",
                t0.elapsed().as_secs_f64() * 1e3,
                if fused { "fused" } else { "apart" }
            );
        }
        Ok(())
    }
}

impl Run<'_> {
    /// `y[rows][n_out] (ldy) = x[rows][n_in] (ldx) W^T + b` in f32 (b 0: none).
    #[allow(clippy::too_many_arguments)]
    fn sgemm(&self, x: u64, ldx: usize, w: u64, b: u64, n_out: usize, n_in: usize, rows: usize, y: u64, ldy: usize) -> bool {
        if rows == 0 {
            return true;
        }
        let (ldx, no, ni, ro, ldy) = (ldx as u32, n_out as u32, n_in as u32, rows as u32, ldy as u32);
        self.launch(
            self.s.f.sgemm,
            (no.div_ceil(64), ro.div_ceil(64)),
            256,
            &mut args![x, ldx, w, b, no, ni, ro, y, ldy],
        )
    }

    /// The pre-adapter: each modality's rows through its embedder into S, the time rows over
    /// their first channels.
    fn embed(&mut self, a: &AdaptC, w: usize, tc: usize, time: bool) -> bool {
        let mut ok = true;
        let mut off = 0u64;
        for (m, &(wo, bo, nin)) in a.embed.iter().enumerate() {
            let (r0, len) = self.segs[m];
            ok = ok
                && self.sgemm(
                    self.at(B::In) + 4 * off,
                    nin,
                    self.cf(wo),
                    self.cf(bo),
                    w,
                    nin,
                    len,
                    self.at(B::S) + (r0 * w * 4) as u64,
                    w,
                );
            off += (len * nin) as u64;
        }
        let t = self.segs[2].0 + self.segs[2].1;
        if time && t > 0 {
            let (s, wu, tm, tcu, tu) = (self.at(B::S), w as u32, self.at(B::Time), tc as u32, t as u32);
            ok = ok
                && self.launch(
                    self.s.f.put_time,
                    ((t * tc).div_ceil(256) as u32, 1),
                    256,
                    &mut args![s, wu, tm, tcu, tu],
                );
        }
        self.mark(0);
        ok
    }

    /// The post-adapter: the video and audio rows of S RMS-normed in place with their final
    /// norm, then their heads into Out (rows of `cout`, text rows and the columns past a head's
    /// n_out zero).
    fn head(&mut self, a: &AdaptC, w: usize, cout: usize) -> bool {
        let t = self.segs[2].0 + self.segs[2].1;
        let mut ok = unsafe { self.s.be.cu.cuMemsetD8_v2(self.at(B::Out), 0, t * cout * 4) } == 0;
        for (m, &(no, wo, nout)) in a.head.iter().enumerate() {
            let (r0, len) = self.segs[m];
            if len == 0 {
                continue;
            }
            let (x, wu, nw, eps) = (self.at(B::S) + (r0 * w * 4) as u64, w as u32, self.cf(no), self.eps);
            ok = ok
                && self.launch(self.s.f.rms_rows, (len as u32, 1), 256, &mut args![x, wu, nw, eps])
                && self.sgemm(x, w, self.cf(wo), 0, nout, w, len, self.at(B::Out) + (r0 * cout * 4) as u64, cout);
        }
        self.mark(0);
        ok
    }

    /// Every layer over the residual in S.
    #[allow(clippy::too_many_arguments)]
    fn layers(
        &mut self,
        ll: &[LL],
        offs: &[LayerC],
        t: usize,
        r: usize,
        c: usize,
        (hq, hkv): (usize, usize),
        hd: usize,
        half: usize,
        split: bool,
        (fused, moe_tile): (bool, usize),
        cu: &[usize],
    ) -> bool {
        let mut ok = true;
        let (hqd, hvd) = (hq * hd, hkv * hd);
        let fa = fa_mode();
        let chunks: Vec<(usize, usize)> = (0..t).step_by(r).map(|r0| (r0, r.min(t - r0))).collect();
        for (l, lc) in ll.iter().zip(offs) {
            if !ok {
                break;
            }
            // Attention: the operands of every chunk, then the attention, then the outputs.
            for &(r0, n) in &chunks {
                ok = ok && self.mhc_pre(n, r0, c, lc, &lc.attn);
                self.mark(1);
                ok = ok && self.norm_half(self.at(B::X), c, n, lc.pre_a, lc.sets_a, r0, B::Xh, B::Rs);
                self.mark(2);
                ok = ok
                    && self.mgemm(&l.qkv, r0, n, self.at(B::Xh), self.at(B::Y))
                    && self.mgemm(&l.gate, r0, n, self.at(B::Xh), self.at(B::Gl));
                self.mark(3);
                let (gl, rs, hqu, hkvu, nu, g) = (
                    self.at(B::Gl),
                    self.at(B::Rs),
                    hq as u32,
                    hkv as u32,
                    n as u32,
                    self.at(B::G) + (r0 * hq * 4) as u64,
                );
                let (y, nws, c0, c1, row0, eps) = (self.at(B::Y), lc.sets_qk, self.c0, self.c1, r0 as u32, self.eps);
                let (qn, kn) = (self.cf(lc.qn), self.cf(lc.kn));
                let (cs, sn) = (self.at(B::Cos) + (r0 * half * 4) as u64, self.at(B::Sin) + (r0 * half * 4) as u64);
                let (halfu, perm, np) = (half as u32, self.at(B::Perm) + (r0 * 4) as u64, t as u32);
                let (qh, kh) = (self.at(B::Qp), self.at(B::Kp));
                let (ql, kl) = if split { (self.at(B::QpL), self.at(B::KpL)) } else { (0, 0) };
                let (v, vmax) = (self.at(B::V), self.at(B::Vmax));
                ok =
                    ok && self.launch(
                        self.s.f.gate_fin,
                        ((n * hq).div_ceil(256) as u32, 1),
                        256,
                        &mut args![gl, rs, hqu, nu, g],
                    ) && self.launch(
                        self.s.f.heads,
                        (n as u32, 1),
                        256,
                        &mut args![
                            y, rs, hqu, hkvu, qn, kn, nws, c0, c1, row0, eps, cs, sn, halfu, perm, np, qh, ql, kh, kl, v, vmax
                        ],
                    );
                self.mark(2);
            }
            // The values' planes, scaled per head, then each packed sequence's attention.
            let (vmax, hkvu, vs, v) = (self.at(B::Vmax), hkv as u32, self.at(B::Vs), self.at(B::V));
            let tk = t.next_multiple_of(64);
            let (xs, z, hdu, nu, nku) = (hvd as u64, 0u32, hd as u32, t as u32, tk as u32);
            let (vh, vl) = (self.at(B::Vp), if split { self.at(B::VpL) } else { 0 });
            ok = ok
                && self.launch(self.s.f.vs_fin, (1, 1), 64, &mut args![vmax, hkvu, vs])
                && self.launch(
                    self.s.f.v_planes,
                    (tk.div_ceil(2).div_ceil(256) as u32, hvd as u32),
                    256,
                    &mut args![v, xs, z, hdu, hdu, nu, nku, vs, vh, vl],
                );
            let (f, fq, planes) = if split {
                (self.s.f.attn[1], 64, 2)
            } else {
                (self.s.f.attn[0], 128, 1)
            };
            let p = AttP {
                qh: self.at(B::Qp),
                ql: if split { self.at(B::QpL) } else { 0 },
                kh: self.at(B::Kp),
                kl: if split { self.at(B::KpL) } else { 0 },
                vh,
                vl,
                vs,
                out: self.at(B::Att),
                os: hqd as u64,
                n: t as u32,
                nk: tk as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                pad: 0,
                sink: lc.sink.map_or(0, |o| self.cf(o)),
            };
            let group = (hq / hkv) as u32;
            // (m2_fa256, else m2_fa, else MiniMax-H3's kernel.)
            let (ffa, fq_a, smem_a) = match fa {
                _ if split => (std::ptr::null_mut(), 0, 0),
                2 if !self.s.f.fa256.is_null() => (self.s.f.fa256, 256, FA256_SMEM),
                1 | 2 => (self.s.f.fa, 128, FA_SMEM),
                _ => (std::ptr::null_mut(), 0, 0),
            };
            for wnd in cu.windows(2) {
                let (lo, hi) = (wnd[0] as u32, wnd[1] as u32);
                if hi <= lo {
                    continue;
                }
                if !ffa.is_null() {
                    ok = ok
                        && self.s.be.launch_shm(
                            ffa,
                            ((hi - lo).div_ceil(fq_a), hq as u32, 1),
                            256,
                            smem_a,
                            &mut args![p, lo, hi, group],
                        );
                } else if group == 1 {
                    ok = ok
                        && !f.is_null()
                        && self.s.be.launch_shm(
                            f,
                            ((hi - lo).div_ceil(fq), hq as u32, 1),
                            4 * fq,
                            flash_smem(hd, fq as usize, planes),
                            &mut args![p, lo, hi],
                        );
                } else {
                    // `flash_body` reads key head `blockIdx.y`: one launch per query head, the
                    // planes offset to its key / value head.
                    for h in 0..hq {
                        let kv = (h / (hq / hkv)) as u64;
                        let off = |a: u64, per: u64| if a == 0 { 0 } else { a + per };
                        let (qp, kp, vp) = ((t * hd * 2) as u64, (t * hd * 2) as u64, (hd * tk * 2) as u64);
                        let ph = AttP {
                            qh: off(p.qh, h as u64 * qp),
                            ql: off(p.ql, h as u64 * qp),
                            kh: off(p.kh, kv * kp),
                            kl: off(p.kl, kv * kp),
                            vh: off(p.vh, kv * vp),
                            vl: off(p.vl, kv * vp),
                            vs: p.vs + 4 * kv,
                            out: p.out + (h * hd * 4) as u64,
                            sink: off(p.sink, 4 * h as u64),
                            ..p
                        };
                        ok = ok
                            && !f.is_null()
                            && self.s.be.launch_shm(
                                f,
                                ((hi - lo).div_ceil(fq), 1, 1),
                                4 * fq,
                                flash_smem(hd, fq as usize, planes),
                                &mut args![ph, lo, hi],
                            );
                    }
                }
            }
            self.mark(4);
            for &(r0, n) in &chunks {
                let (att, perm, g, hqu, hdu) = (
                    self.at(B::Att),
                    self.at(B::Perm) + (r0 * 4) as u64,
                    self.at(B::G) + (r0 * hq * 4) as u64,
                    hq as u32,
                    hd as u32,
                );
                let (xh, rs, flag) = (self.at(B::Xh2), self.at(B::Rs2), self.at(B::Flag));
                ok = ok
                    && self.launch(
                        self.s.f.attn_out,
                        (n as u32, 1),
                        256,
                        &mut args![att, perm, g, hqu, hdu, xh, rs, flag],
                    );
                self.mark(2);
                ok = ok && self.mgemm(&l.proj, r0, n, self.at(B::Xh2), self.at(B::Tmp));
                self.mark(3);
                ok = ok && self.mhc_post(n, r0, c, &[(B::Tmp, B::Rs2)]);
                self.mark(7);
            }
            // The MLP, chunk by chunk.
            for &(r0, n) in &chunks {
                ok = ok && self.mhc_pre(n, r0, c, lc, &lc.mlp);
                self.mark(1);
                ok = ok && self.norm_half(self.at(B::X), c, n, lc.pre_m, lc.sets_m, r0, B::Xh, B::Rs);
                self.mark(2);
                match &l.mlp {
                    ML::Dense { up, down, halves } => {
                        let f = down[0].n_in as usize;
                        ok = ok && self.mgemm(up, r0, n, self.at(B::Xh), self.at(B::Y));
                        self.mark(3);
                        ok = ok && self.swiglu(B::Y, f, *halves, n, B::Rs, B::Xh2, B::Rs2);
                        self.mark(2);
                        ok = ok && self.mgemm(down, r0, n, self.at(B::Xh2), self.at(B::Tmp));
                        self.mark(3);
                        ok = ok && self.mhc_post(n, r0, c, &[(B::Tmp, B::Rs2)]);
                        self.mark(7);
                    }
                    ML::Moe(mo) => {
                        let MoeL {
                            split: spl,
                            merge,
                            shared_up,
                            shared_down,
                            modal_up,
                            modal_down,
                            halves,
                            ex,
                            heads,
                            ne,
                            k,
                            de,
                            scale,
                            norm,
                            sigmoid,
                        } = &**mo;
                        let sp = spl.n_out as usize;
                        let dh = sp / heads;
                        let xh = self.at(B::Xh);
                        ok = ok
                            && self.gemm(spl, xh, n, self.at(B::Y))
                            && self.gemm(shared_up, xh, n, self.at(B::U1))
                            && self.mgemm(modal_up, r0, n, xh, self.at(B::U2));
                        self.mark(3);
                        let (si, mi) = (shared_down.n_in as usize, modal_down[0].n_in as usize);
                        ok = ok
                            && self.swiglu(B::U1, si, *halves, n, B::Rs, B::Xh3, B::Rs3)
                            && self.swiglu(B::U2, mi, *halves, n, B::Rs, B::Xh4, B::Rs4);
                        self.mark(2);
                        ok = ok
                            && self.gemm(shared_down, self.at(B::Xh3), n, self.at(B::Tmp2))
                            && self.mgemm(modal_down, r0, n, self.at(B::Xh4), self.at(B::Tmp3));
                        self.mark(3);
                        // The routed experts.
                        let (gt, eb) = lc.router.unwrap();
                        let (mi_p, rs, rows, nh, dhu, gtp, ebp, neu, ku) = (
                            self.at(B::Y),
                            self.at(B::Rs),
                            n as u32,
                            *heads as u32,
                            dh as u32,
                            self.cf(gt),
                            self.cf(eb),
                            *ne as u32,
                            *k as u32,
                        );
                        let (sig, nrm, sc) = (*sigmoid as u32, *norm as u32, *scale);
                        let (sel, selw, mh, rsm, flag) =
                            (self.at(B::Sel), self.at(B::SelW), self.at(B::Mh), self.at(B::Rsm), self.at(B::Flag));
                        let ents = (n * heads * k) as u32;
                        // Tiles of 128 entries when the experts average that many (each
                        // expert's weights then unpacked half as often).
                        let nexp = (heads * ne) as u32;
                        let big = fused
                            && !ex.gx_a2.is_null()
                            && !ex.gx_d2.is_null()
                            && match moe_tile {
                                64 => false,
                                128 => true,
                                _ => ents >= 2 * MOE_BM * nexp,
                            };
                        let (bm, list, tiles) = (if big { 2 * MOE_BM } else { MOE_BM }, self.at(B::List), self.at(B::Tiles));
                        ok =
                            ok && self.launch(
                                self.s.f.route[usize::from(dh > 256)],
                                (n.div_ceil(16) as u32, nh),
                                256,
                                &mut args![mi_p, rs, rows, nh, dhu, gtp, ebp, neu, ku, sig, nrm, sc, sel, selw, mh, rsm, flag],
                            ) && self.launch(self.s.f.group, (1, 1), 1024, &mut args![sel, ents, nexp, bm, list, tiles]);
                        self.mark(5);
                        let maxt = ents.div_ceil(bm) + nexp;
                        let Ex {
                            tab_gu,
                            tab_d,
                            gx_gu,
                            gx_d,
                            gx_a,
                            gx_d2,
                            gx_a2,
                        } = *ex;
                        let (gx_a, gx_d) = if big { (gx_a2, gx_d2) } else { (gx_a, gx_d) };
                        let (raw, acth, rsa, d) = (self.at(B::Raw), self.at(B::Acth), self.at(B::Rsa), self.at(B::D));
                        let deu = *de as u32;
                        let pg = GemmH {
                            xh: mh,
                            y: raw,
                            n_in: dhu,
                            n_out: 2 * deu,
                            rows: 0,
                            xs: dhu,
                            ys: 2 * deu,
                            mode: 0,
                        };
                        let pd = GemmH {
                            xh: acth,
                            y: d,
                            n_in: deu,
                            n_out: dhu,
                            rows: 0,
                            xs: deu,
                            ys: dhu,
                            mode: 0,
                        };
                        let one = 1u32;
                        let mo = self.at(B::Mo);
                        let gu_grid = ((2 * deu).div_ceil(128), maxt);
                        ok = ok
                            && if fused {
                                // The activation in the GEMM's epilogue: f16 rows of de times
                                // 2^8 (no per-row scale: rsa null).
                                let pa = GemmH { y: acth, ys: deu, ..pg };
                                self.launch(gx_a, gu_grid, 256, &mut args![tab_gu, pa, list, tiles, ku, rsm, ku])
                            } else {
                                self.launch(gx_gu, gu_grid, 256, &mut args![tab_gu, pg, list, tiles, ku])
                                    && self.launch(self.s.f.moe_act, (ents, 1), 256, &mut args![raw, rsm, ku, deu, acth, rsa, flag])
                            };
                        let rsa = if fused { 0 } else { rsa };
                        ok = ok
                            && self.launch(gx_d, (dhu.div_ceil(128), maxt), 256, &mut args![tab_d, pd, list, tiles, one])
                            && self.launch(self.s.f.moe_comb, (n as u32 * nh, 1), 256, &mut args![d, rsa, selw, ku, dhu, mo]);
                        self.mark(6);
                        ok = ok && self.half(mo, sp, n, 0, B::Xh2, B::Rs2);
                        self.mark(2);
                        ok = ok && self.gemm(merge, self.at(B::Xh2), n, self.at(B::Tmp));
                        self.mark(3);
                        ok = ok && self.mhc_post(n, r0, c, &[(B::Tmp, B::Rs2), (B::Tmp2, B::Rs3), (B::Tmp3, B::Rs4)]);
                        self.mark(7);
                    }
                }
            }
        }
        ok
    }
}

impl Session for CudaMagi2 {
    fn forward(&mut self, m: &Model, x: &Input, out: &mut Vec<f32>) -> bool {
        match self.run(m, x, out) {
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
