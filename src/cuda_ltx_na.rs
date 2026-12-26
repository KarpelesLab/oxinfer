//! LTX-2.5's DiffVAE blocks on CUDA ([`NaSession`], `crate::ltx::diffvae`): the rows of a run of
//! neighborhood-attention blocks stay in an f32 device buffer from the first block to the last.
//! The projections are the fast prefill GEMM (`gemmh*_K`: f16 rows after a power of two per row
//! against the weights' values as f16, f32 sums) over the layers' own device copies; q / k / v
//! are biased, RMS-normed, rotated (absolute 3D RoPE) and stored as half by `na_heads`; the
//! attention is `na_attn_k*` (NATTEN's windows over half operands, the scores and the softmax
//! in f32, the key rows staged in shared memory); the norms and SwiGLU's middle write the next
//! GEMM's scaled half rows (`cuda_ltx_na.cu`). The projections and the MLP run over chunks of
//! rows, so their f32 intermediates stay bounded. The same steps as Metal's session
//! (`metal_diffvae.rs`).
//!
//! Declined (the caller runs its CPU blocks): layers without a device copy the GEMMs take, side
//! paths or rotated inputs, heads other than 64 wide, windows other than 3 / 5 / 7 / 11 columns,
//! not enough device memory.

use super::super::weight_kernels;
use super::F;
use crate::cuda::{CudaBackend, GemmH, GgKernels, Wg};
use crate::gpu::dit::{Lin, NaBlock, NaSession};
use std::ffi::{CString, c_void};

macro_rules! args {
    ($($v:expr),* $(,)?) => { [$( &$v as *const _ as *mut c_void ),*] };
}

/// Whole block runs (calls of [`NaSession::blocks`] that ran on the device) and their blocks.
pub(in crate::cuda) static RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct Funcs {
    rms: F,
    heads: F,
    add: F,
    silu: F,
    /// By the window's width: 3, 5, 7, 11.
    na: [(usize, F); 4],
}

#[derive(Clone, Copy)]
enum B {
    H,
    Y,
    Rs,
    T,
    U,
    Gh,
    GRs,
    P,
    Q,
    K,
    V,
    Att,
    Ctx,
    CtxRs,
    Consts,
    Fix,
    N,
}

pub(in crate::cuda) struct CudaNa {
    be: &'static CudaBackend,
    f: Funcs,
    bufs: [(u64, usize); B::N as usize],
}

// SAFETY: the raw pointers are driver handles; every use binds the context, and the session is
// used behind its owner's lock.
unsafe impl Send for CudaNa {}

impl Drop for CudaNa {
    fn drop(&mut self) {
        if !self.be.bind() {
            return;
        }
        unsafe { self.be.cu.cuCtxSynchronize() };
        for b in &self.bufs {
            if b.0 != 0 {
                unsafe { self.be.cu.cuMemFree_v2(b.0) };
            }
        }
    }
}

/// Rows per chunk of the projections and the MLP.
const CHUNK: usize = 1 << 16;

/// `default_rope_dim_split(64)` as pairs: time, height (the rest: width).
const PAIRS: (usize, usize) = (8, 12);

/// cos then sin of `pos * 1 / 10000^(2 i / d)` per position (d = 2 pairs), as Metal's.
fn rope_table(pos: impl Iterator<Item = f32> + Clone, pairs: usize) -> Vec<f32> {
    let inv: Vec<f32> = (0..pairs)
        .map(|i| (1.0 / 10000f64.powf((2 * i) as f64 / (2 * pairs) as f64)) as f32)
        .collect();
    let mut c = Vec::new();
    let mut s = Vec::new();
    for p in pos {
        for &f in &inv {
            let a = p * f;
            c.push(a.cos());
            s.push(a.sin());
        }
    }
    c.extend(s);
    c
}

/// `NaQh` of `cuda_ltx_na.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
struct NaQh {
    dim: u32,
    heads: u32,
    qh: u32,
    qw: u32,
    kw: u32,
    halo: u32,
    r0: u32,
    pt: u32,
    ph: u32,
    ot: u32,
    oh: u32,
    ow: u32,
    scale: f32,
    eps: f32,
    nt: u32,
    nh: u32,
    nw: u32,
    pad: u32,
}

/// `NaAt` of `cuda_ltx_na.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
struct NaAt {
    qt: u32,
    qh: u32,
    qw: u32,
    kt: u32,
    kh: u32,
    kw: u32,
    ow: u32,
    kt_: u32,
    kh_: u32,
    heads: u32,
    dim: u32,
    hblocks: u32,
    row0: u32,
    wtiles: u32,
    pad0: u32,
    pad1: u32,
}

/// A layer as the GEMMs take it.
struct L {
    k: GgKernels,
    w: Wg,
    n_out: u32,
    n_in: u32,
}

fn lin(be: &CudaBackend, l: &Lin) -> Option<L> {
    if l.side.is_some() || l.rot.is_some() || !l.n_in.is_multiple_of(32) || !l.n_out.is_multiple_of(4) {
        return None;
    }
    let (k, w) = weight_kernels(be, &l.w, l.dev, l.n_out, l.n_in)?;
    Some(L {
        k,
        w,
        n_out: l.n_out as u32,
        n_in: l.n_in as u32,
    })
}

/// A block's layers.
struct BL {
    qkv: L,
    proj: L,
    gate: L,
    up: L,
    down: L,
    ctx: Option<L>,
}

impl CudaNa {
    pub(in crate::cuda) fn new(be: &'static CudaBackend) -> Option<Self> {
        if !be.bind() {
            return None;
        }
        let src = format!("{}\n{}", include_str!("minimax_h3/cuda.cu"), include_str!("cuda_ltx_na.cu"));
        let module = match be.cached_module(&src, "ltxna-{sm}", "ltx_na.cu") {
            Ok(m) => m,
            Err(e) => {
                eprintln!("[ltx diffvae cuda: its kernels did not compile ({e}); the blocks run on the CPU]");
                return None;
            }
        };
        let get = |name: &str| -> Option<F> {
            let c = CString::new(name).ok()?;
            let mut f = std::ptr::null_mut();
            (unsafe { be.cu.cuModuleGetFunction(&mut f, module, c.as_ptr()) } == 0).then_some(f)
        };
        Some(Self {
            be,
            f: Funcs {
                rms: get("na_rms")?,
                heads: get("na_heads")?,
                add: get("na_add")?,
                silu: get("na_silu_mul")?,
                na: [
                    (3, get("na_attn_k3")?),
                    (5, get("na_attn_k5")?),
                    (7, get("na_attn_k7")?),
                    (11, get("na_attn_k11")?),
                ],
            },
            bufs: [(0, 0); B::N as usize],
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

    /// Frees every buffer (a decode's rows are large; the next call makes them again).
    fn release(&mut self) {
        unsafe { self.be.cu.cuCtxSynchronize() };
        for b in self.bufs.iter_mut() {
            if b.0 != 0 {
                unsafe { self.be.cu.cuMemFree_v2(b.0) };
                *b = (0, 0);
            }
        }
    }

    fn launch(&self, f: F, grid: (u32, u32), threads: u32, a: &mut [*mut c_void]) -> bool {
        self.be.launch(f, (grid.0.max(1), grid.1.max(1)), threads, a)
    }

    /// `y[rows][n_out] = xh[rows][n_in] W^T` (f16 rows, the input's row scale not applied).
    fn gemm(&self, l: &L, xh: u64, rows: usize, y: u64) -> bool {
        let be = self.be;
        let rows = rows as u32;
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
        let (k, w) = (&l.k, l.w);
        let fix = self.at(B::Fix);
        if let Some((f, g, threads, bm, bn, shm)) = crate::cuda::gemmh_stream_k(k, l.n_out, rows, l.n_in, w.rb) {
            be.launch_shm(f, (g, 1, 1), threads, shm, &mut args![w, p, fix])
                && be.launch(k.gemmhk_fix, (g, bm * bn / 1024), 256, &mut args![p, fix, bm, bn])
        } else {
            let (f, bm, bn) = crate::cuda::gemmh_tile(k, l.n_out, rows);
            be.launch(f, (l.n_out.div_ceil(bn), rows.div_ceil(bm)), 256, &mut args![w, p])
        }
    }

    /// `h[rows][n] += y rs + bias` (rs, bias: 0 for none).
    fn add(&self, h: u64, y: u64, rs: u64, bias: u64, n: usize, rows: usize) -> bool {
        let n = n as u32;
        self.launch(self.f.add, (rows as u32, 1), 256, &mut args![h, y, rs, bias, n])
    }

    #[allow(clippy::too_many_arguments)]
    fn rms(&self, x: u64, n: usize, rows: usize, norm: bool, w: u64, m: Option<(u64, u64)>, xh: u64, rs: u64) -> bool {
        let (n, norm, eps) = (n as u32, norm as u32, 1e-6f32);
        let (sc, sh) = m.unwrap_or((0, 0));
        self.launch(self.f.rms, (rows as u32, 1), 256, &mut args![x, n, norm, w, sc, sh, eps, xh, rs])
    }

    fn run(&mut self, blocks: &[NaBlock], x: &mut [f32], ctx: Option<&[f32]>, d: [usize; 3]) -> Result<(), &'static str> {
        let be = self.be;
        let b0 = blocks.first().ok_or("no blocks")?;
        let dim = b0.dim;
        let n = d[0] * d[1] * d[2];
        if n == 0 || x.len() != n * dim || !dim.is_multiple_of(64) || dim / 64 > 64 {
            return Err("rows of another shape");
        }
        let heads = dim / 64;
        let mut hidden = 0;
        let mut ls = Vec::with_capacity(blocks.len());
        for b in blocks {
            let k = b.kernel;
            if b.dim != dim || (0..3).any(|a| k[a] > d[a] && !(a == 2 && b.replicate_w)) || !self.f.na.iter().any(|(w, _)| *w == k[2]) {
                return Err("a window the kernels do not take");
            }
            if b.qkv.n_out != 3 * dim || b.qkv.bias.is_none() || b.proj.n_out != dim || b.down.n_out != dim || b.gate.n_out != b.up.n_out {
                return Err("layers of other sizes");
            }
            if b.ctx.is_some() != ctx.is_some() || b.ctx.as_ref().is_some_and(|c| c.n_out != dim) {
                return Err("a context the blocks do not match");
            }
            if [&b.qkv, &b.proj, &b.gate, &b.up].iter().any(|l| l.n_in != dim) || b.down.n_in != b.gate.n_out {
                return Err("layers of other inputs");
            }
            hidden = hidden.max(b.gate.n_out);
            ls.push(BL {
                qkv: lin(be, &b.qkv).ok_or("the qkv layer: no device form")?,
                proj: lin(be, &b.proj).ok_or("the proj layer: no device form")?,
                gate: lin(be, &b.gate).ok_or("the gate layer: no device form")?,
                up: lin(be, &b.up).ok_or("the up layer: no device form")?,
                down: lin(be, &b.down).ok_or("the down layer: no device form")?,
                ctx: match &b.ctx {
                    Some(c) => Some(lin(be, c).ok_or("the context layer: no device form")?),
                    None => None,
                },
            });
        }
        let cdim = match (ctx, &b0.ctx) {
            (Some(c), Some(l)) => {
                if c.len() != n * l.n_in || !l.n_in.is_multiple_of(32) {
                    return Err("context rows of another width");
                }
                l.n_in
            }
            _ => 0,
        };
        let halo = blocks
            .iter()
            .map(|b| if b.replicate_w { b.kernel[2] / 2 } else { 0 })
            .max()
            .unwrap_or(0);
        if blocks.iter().any(|b| b.replicate_w && b.kernel[2] / 2 != halo) {
            return Err("blocks with different width halos");
        }
        let kw = d[2] + 2 * halo;
        let nk = d[0] * d[1] * kw;
        let ch = CHUNK.min(n);
        let wide = (3 * dim).max(hidden).max(cdim);
        // Constants: per block the norms, the q / k / v biases, the q / k norms, the other
        // biases and the modulations; then the RoPE tables (float offsets).
        let mut c: Vec<f32> = Vec::new();
        let mut put = |v: &[f32]| -> usize {
            let o = c.len();
            c.extend_from_slice(v);
            c.resize(c.len().next_multiple_of(64), 0.0);
            o
        };
        struct Off {
            n1: usize,
            n2: usize,
            qkv_b: usize,
            qn: usize,
            kn: usize,
            proj_b: Option<usize>,
            ctx_b: Option<usize>,
            gate_b: Option<usize>,
            up_b: Option<usize>,
            down_b: Option<usize>,
            mods: Option<[usize; 4]>,
        }
        let mut offs = Vec::with_capacity(blocks.len());
        for b in blocks {
            if b.norm1.len() != dim || b.norm2.len() != dim || b.q_norm.len() != 64 || b.k_norm.len() != 64 {
                return Err("norms of other sizes");
            }
            if b.mods.is_some_and(|m| m.iter().any(|v| v.len() != dim)) {
                return Err("modulations of another size");
            }
            let bias_ok = |l: &Lin| l.bias.is_none_or(|v| v.len() == l.n_out);
            if ![&b.qkv, &b.proj, &b.gate, &b.up, &b.down].into_iter().all(bias_ok) || b.ctx.as_ref().is_some_and(|l| !bias_ok(l)) {
                return Err("biases of other sizes");
            }
            offs.push(Off {
                n1: put(b.norm1),
                n2: put(b.norm2),
                qkv_b: put(b.qkv.bias.ok_or("no qkv bias")?),
                qn: put(b.q_norm),
                kn: put(b.k_norm),
                proj_b: b.proj.bias.map(&mut put),
                ctx_b: b.ctx.as_ref().and_then(|l| l.bias).map(&mut put),
                gate_b: b.gate.bias.map(&mut put),
                up_b: b.up.bias.map(&mut put),
                down_b: b.down.bias.map(&mut put),
                mods: b.mods.map(|m| [put(m[0]), put(m[1]), put(m[2]), put(m[3])]),
            });
        }
        let (pt, ph) = PAIRS;
        let pw = 32 - pt - ph;
        let tab = put(&rope_table((0..d[0]).map(|i| i as f32), pt));
        let ot = 0;
        let oh = put(&rope_table((0..d[1]).map(|i| i as f32), ph)) - tab;
        let ow = put(&rope_table((0..kw).map(|i| i as f32 - halo as f32), pw)) - tab;
        let ok = self.ensure(B::H, n * dim * 4)
            && self.ensure(B::Y, n * dim * 2)
            && self.ensure(B::Rs, n * 4)
            && self.ensure(B::T, ch * wide * 4)
            && self.ensure(B::U, ch * hidden * 4)
            && self.ensure(B::Gh, ch * hidden * 2)
            && self.ensure(B::GRs, ch * 4)
            && self.ensure(B::P, ch * dim * 4)
            && self.ensure(B::Q, n * dim * 2)
            && self.ensure(B::K, nk * dim * 2)
            && self.ensure(B::V, nk * dim * 2)
            && self.ensure(B::Att, n * dim * 2)
            && (cdim == 0 || (self.ensure(B::Ctx, n * cdim * 2) && self.ensure(B::CtxRs, n * 4)))
            && self.ensure(B::Consts, c.len() * 4)
            && self.ensure(B::Fix, crate::cuda::gemmh_fix_floats() * 4);
        if !ok {
            return Err("no device memory for the rows");
        }
        let cst = self.at(B::Consts);
        let cf = |o: usize| cst + 4 * o as u64;
        let cfo = |o: Option<usize>| o.map_or(0, cf);
        if !be.htod(cst, &c) || !be.htod(self.at(B::H), x) {
            return Err("an upload failed");
        }
        let (h, y, rs, t, u, gh, grs, pb) = (
            self.at(B::H),
            self.at(B::Y),
            self.at(B::Rs),
            self.at(B::T),
            self.at(B::U),
            self.at(B::Gh),
            self.at(B::GRs),
            self.at(B::P),
        );
        let (q, k, v, att) = (self.at(B::Q), self.at(B::K), self.at(B::V), self.at(B::Att));
        let (cx, cxr) = (self.at(B::Ctx), self.at(B::CtxRs));
        if let Some(cv) = ctx {
            // The context rows as scaled half rows, once for every block (through T a chunk at
            // a time).
            for r0 in (0..n).step_by(ch) {
                let rows = ch.min(n - r0);
                let ok = be.htod(t, &cv[r0 * cdim..(r0 + rows) * cdim])
                    && self.rms(t, cdim, rows, false, 0, None, cx + (r0 * cdim * 2) as u64, cxr + (r0 * 4) as u64);
                if !ok {
                    return Err("the context rows failed");
                }
            }
        }
        for (bi, (b, l)) in blocks.iter().zip(&ls).enumerate() {
            let o = &offs[bi];
            let chunks = |f: &mut dyn FnMut(usize, usize) -> bool| (0..n).step_by(ch).all(|r0| f(r0, ch.min(n - r0)));
            if let Some(cl) = &l.ctx {
                let ok = chunks(&mut |r0, rows| {
                    self.gemm(cl, cx + (r0 * cdim * 2) as u64, rows, pb)
                        && self.add(h + (r0 * dim * 4) as u64, pb, cxr + (r0 * 4) as u64, cfo(o.ctx_b), dim, rows)
                });
                if !ok {
                    return Err("the context projection failed");
                }
            }
            // Attention.
            let m1 = o.mods.map(|m| (cf(m[0]), cf(m[1])));
            if !self.rms(h, dim, n, true, cf(o.n1), m1, y, rs) {
                return Err("a norm failed");
            }
            let bh = if b.replicate_w { halo } else { 0 };
            let ok = chunks(&mut |r0, rows| {
                let p = NaQh {
                    dim: dim as u32,
                    heads: heads as u32,
                    qh: d[1] as u32,
                    qw: d[2] as u32,
                    kw: (d[2] + 2 * bh) as u32,
                    halo: bh as u32,
                    r0: r0 as u32,
                    pt: pt as u32,
                    ph: ph as u32,
                    ot: ot as u32,
                    oh: oh as u32,
                    ow: (ow + (halo - bh) * pw) as u32,
                    scale: 0.125,
                    eps: 1e-6,
                    nt: d[0] as u32,
                    nh: d[1] as u32,
                    nw: kw as u32,
                    pad: 0,
                };
                let (bq, qn, kn, tb) = (cf(o.qkv_b), cf(o.qn), cf(o.kn), cf(tab));
                self.gemm(&l.qkv, y + (r0 * dim * 2) as u64, rows, t)
                    && self.launch(self.f.heads, (rows as u32, 1), 256, &mut args![t, rs, bq, qn, kn, tb, q, k, v, p])
            });
            if !ok {
                return Err("the q / k / v projection failed");
            }
            let kk = b.kernel;
            let kd = [d[0], d[1], d[2] + 2 * bh];
            let ker = [kk[0].min(kd[0]), kk[1].min(kd[1]), kk[2]];
            let (hblocks, wtiles) = (d[1].div_ceil(4), d[2].div_ceil(32));
            let p = NaAt {
                qt: d[0] as u32,
                qh: d[1] as u32,
                qw: d[2] as u32,
                kt: kd[0] as u32,
                kh: kd[1] as u32,
                kw: kd[2] as u32,
                ow: bh as u32,
                kt_: ker[0] as u32,
                kh_: ker[1] as u32,
                heads: heads as u32,
                dim: dim as u32,
                hblocks: hblocks as u32,
                row0: 0,
                wtiles: wtiles as u32,
                pad0: 0,
                pad1: 0,
            };
            let naf = self.f.na.iter().find(|(w, _)| *w == kk[2]).ok_or("no kernel for the window")?.1;
            if !self.launch(
                naf,
                ((wtiles * heads) as u32, (d[0] * hblocks) as u32),
                128,
                &mut args![q, k, v, att, p],
            ) {
                return Err("the attention failed");
            }
            let ok = chunks(&mut |r0, rows| {
                self.gemm(&l.proj, att + (r0 * dim * 2) as u64, rows, pb)
                    && self.add(h + (r0 * dim * 4) as u64, pb, 0, cfo(o.proj_b), dim, rows)
            });
            if !ok {
                return Err("the output projection failed");
            }
            // SwiGLU.
            let m2 = o.mods.map(|m| (cf(m[2]), cf(m[3])));
            if !self.rms(h, dim, n, true, cf(o.n2), m2, y, rs) {
                return Err("a norm failed");
            }
            let f = l.gate.n_out;
            let ok = chunks(&mut |r0, rows| {
                let (xh, xr) = (y + (r0 * dim * 2) as u64, rs + (r0 * 4) as u64);
                let (gb, ub) = (cfo(o.gate_b), cfo(o.up_b));
                self.gemm(&l.gate, xh, rows, t)
                    && self.gemm(&l.up, xh, rows, u)
                    && self.launch(self.f.silu, (rows as u32, 1), 256, &mut args![t, u, xr, gb, ub, gh, grs, f])
                    && self.gemm(&l.down, gh, rows, pb)
                    && self.add(h + (r0 * dim * 4) as u64, pb, grs, cfo(o.down_b), dim, rows)
            });
            if !ok {
                return Err("the MLP failed");
            }
        }
        if !be.dtoh(x, h) {
            return Err("a download failed");
        }
        Ok(())
    }
}

impl NaSession for CudaNa {
    fn blocks(&mut self, blocks: &[NaBlock], x: &mut [f32], ctx: Option<&[f32]>, d: [usize; 3]) -> bool {
        if blocks.is_empty() {
            return true;
        }
        if !self.be.bind() {
            return false;
        }
        let r = match self.run(blocks, x, ctx, d) {
            Ok(()) => true,
            Err(why) => {
                if std::env::var("OXINFER_GPU_PLAN_DEBUG").is_ok_and(|v| v != "0") {
                    eprintln!("[ltx diffvae cuda: blocks declined: {why}]");
                }
                false
            }
        };
        // The rows of a decode's stages differ in size: their buffers go with each call.
        self.release();
        if r {
            RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        r
    }
}
