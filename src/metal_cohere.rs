//! Whole Cohere Transcribe 2 encoder passes on Metal ([`crate::gpu::cohere`]): every conformer
//! layer of a window in a few command buffers, the activations in device buffers that live as
//! long as the session. The matmuls are the half GEMMs (`MMA_SHADER_SRC`: half input rows with a
//! power-of-two scale, on the matrix units or the SIMD-group matrices), attention, the
//! convolution module's middle and the norms the `ca_*` kernels of `metal_cohere.metal`.
//!
//! The decoder's steps ([`MetalCohereDec`]) run there too: up to [`DEC_ROWS`] rows a step (a
//! token of each of several chunks), each matrix read once for all of them (the multi-token
//! matvecs of the decode plans), the per-head norms, RoPE and the cache stores and both
//! attentions (`cd_qk`, `cd_attn`) per row over its own chunk's caches, in one command buffer.

use super::decode::{FastEnc, Fns, MvMode, MvWeight, MvkPipe, NormParams, encode_mvk_t, mv_variant, run_concurrent};
use super::*;
use crate::gpu::cohere::{Cross, DecSession, Decoder, Encoder, Ffn, Lin, Session, Subsampler};

#[path = "metal_cohere_sub.rs"]
mod sub;

pub(crate) const SRC: &str = include_str!("metal_cohere.metal");

/// Layers per command buffer (the GPU starts on the first while the rest is encoded).
const LAYERS_PER_CB: usize = 8;

/// Profiling (`OXINFER_COHERE_SKIP=gemm,attn,conv,qk,rows`): ops left out of the passes (wrong
/// results).
fn skip_op(op: &str) -> bool {
    static S: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    S.get_or_init(|| std::env::var("OXINFER_COHERE_SKIP").unwrap_or_default())
        .split(',')
        .any(|x| x == op)
}

struct Pipes {
    sub_first: Id,
    sub_next: Id,
    sub_flat: Id,
    sub_bias: Id,
    res_norm: Id,
    glu_half: Id,
    qk: Id,
    /// `ca_attn_<hd / 32>` for heads of 64, 128, 160 and 256.
    attn: [Id; 4],
    conv_half: Id,
    copy: Id,
}

struct DBuf {
    id: Id,
    cap: usize,
}

/// Buffer slots of a session.
#[derive(Clone, Copy)]
enum B {
    X = 0,
    Xh,
    Rs,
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
    Consts,
}
const NBUF: usize = 15;

/// Byte offsets in `B::Consts` of a layer's vectors.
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
    /// The address of the first layer's first norm weight they were made from.
    key: usize,
    layers: Vec<LayerConsts>,
    out_norm: usize,
    zeros: usize,
}

pub(crate) struct MetalCohere {
    be: &'static MetalBackend,
    f: Fns,
    p: Pipes,
    bufs: Vec<DBuf>,
    consts: Option<Consts>,
}

// SAFETY: the session is used by one thread at a time (`&mut self`); the Objective-C objects
// it holds are thread-safe Metal buffers and pipelines.
unsafe impl Send for MetalCohere {}

#[repr(C)]
struct Car {
    d: u32,
    n: u32,
    scale: f32,
    eps: f32,
    has_y: u32,
    norm: u32,
    to_f32: u32,
    _p: u32,
}

impl MetalBackend {
    /// [`crate::gpu::Backend::cohere_session`]: needs the half GEMMs.
    pub(crate) fn cohere_session_impl(&'static self) -> Option<Box<dyn Session>> {
        self.mma()?;
        let pipe = |n: &str| self.named_pipeline(n);
        let p = Pipes {
            sub_first: pipe("ca_sub_first")?,
            sub_next: pipe("ca_sub_next")?,
            sub_flat: pipe("ca_sub_flat")?,
            sub_bias: pipe("ca_sub_bias")?,
            res_norm: pipe("ca_res_norm")?,
            glu_half: pipe("ca_glu_half")?,
            qk: pipe("ca_qk")?,
            attn: [pipe("ca_attn_2")?, pipe("ca_attn_4")?, pipe("ca_attn_5")?, pipe("ca_attn_8")?],
            conv_half: pipe("ca_conv_half")?,
            copy: pipe("ca_copy")?,
        };
        Some(Box::new(MetalCohere {
            be: self,
            f: Fns::new(self),
            p,
            bufs: (0..NBUF)
                .map(|_| DBuf {
                    id: std::ptr::null_mut(),
                    cap: 0,
                })
                .collect(),
            consts: None,
        }))
    }
}

impl Drop for MetalCohere {
    fn drop(&mut self) {
        let void: MsgVoid = self.be.o.msg_send();
        for b in &self.bufs {
            if !b.id.is_null() {
                unsafe { void(b.id, self.be.sels.release) };
            }
        }
    }
}

/// Whether the device has a half GEMM for `l`.
fn runnable(be: &MetalBackend, l: &Lin) -> bool {
    let Some(mw) = l.dev.downcast_ref::<MetalWeight>() else {
        return false;
    };
    l.n_out.is_multiple_of(4)
        && [Tile::Dense, Tile::Mid, Tile::Small]
            .into_iter()
            .all(|t| be.mma_pipe(&l.w, mw.offsets.is_some(), l.n_out, l.n_in, t).is_some())
}

/// Threadgroups below which a GEMM takes smaller row tiles (as the prefill plans do).
const FEW_TILES: usize = 160;

/// `y = W x` over `rows` rows (a multiple of [`MMA_TM`]) of scaled half rows `xh` (inverse
/// scales `rs`), at the given byte offset in `y`, rows `l.n_out` floats apart; no barrier. The row tiles as the prefill plans
/// choose them: 128 rows on the matrix units unless that leaves few threadgroups, else 64, or 32
/// where 64 still leaves few (a window's few hundred positions keep the GPU busy only so).
fn gemm_nb(e: &FastEnc, be: &MetalBackend, l: &Lin, xh: Id, rs: Id, rows: usize, y: (Id, usize)) {
    if skip_op("gemm") {
        return;
    }
    let mw = l.dev.downcast_ref::<MetalWeight>().unwrap();
    let affine = mw.offsets.is_some();
    let units = be.mma.as_ref().is_some_and(|m| m.units);
    let pipe = |t: Tile| be.mma_pipe(&l.w, affine, l.n_out, l.n_in, t).unwrap();
    let (pd, tn) = pipe(Tile::Dense);
    let few = |tm: usize| (l.n_out / tn) * rows.div_ceil(tm) < FEW_TILES;
    let ((pipe, tn), tm) = if units && !few(MMA_TM) {
        ((pd, tn), MMA_TM)
    } else if !few(64) {
        (pipe(Tile::Mid), 64)
    } else {
        (pipe(Tile::Small), MMA_TM_S)
    };
    let (_, elem_bytes, scale_bytes) = format_index(&l.w);
    let s_off = match &l.w {
        WeightRef::Gguf(m) => gguf_s_off(m, mw),
        _ => mw.scales.as_ref().map(|s| s.offset_bytes / scale_bytes).unwrap_or(0),
    };
    e.pipe(pipe);
    e.buf(mw.data.id, 0, 0);
    e.buf(mw.scales.as_ref().map(|s| s.id).unwrap_or(mw.data.id), 0, 1);
    e.buf(xh, 0, 2);
    e.buf(y.0, y.1, 3);
    e.bytes(
        &MmaParams {
            n_out: l.n_out as u32,
            n_in: l.n_in as u32,
            w_off: (mw.data.offset_bytes / elem_bytes) as u32,
            s_off: s_off as u32,
            rows: rows as u32,
            _p: [0, 0, 0],
        },
        4,
    );
    e.buf(rs, 0, 5);
    if let Some((ob, gpr, gk)) = &mw.offsets {
        e.buf(ob.id, 0, 6);
        e.bytes(
            &OffsetParams {
                o_off: (ob.offset_bytes / 2) as u32,
                gpr: *gpr,
                gk: *gk,
                _p: 0,
            },
            7,
        );
    }
    e.dispatch((l.n_out / tn, rows / tm), 128);
}

impl MetalCohere {
    /// Makes buffer `b` hold at least `bytes` (new buffers are zero-filled; contents are lost when
    /// one grows).
    fn ensure(&mut self, b: B, bytes: usize) -> bool {
        let s = &mut self.bufs[b as usize];
        if s.cap >= bytes && !s.id.is_null() {
            return true;
        }
        let new_len: MsgNewBufLen = self.be.o.msg_send();
        let void: MsgVoid = self.be.o.msg_send();
        let cap = bytes.max(256).div_ceil(PAGE) * PAGE;
        let id = unsafe { new_len(self.be.device, self.be.sels.new_buffer_len, cap, 0) };
        if id.is_null() {
            return false;
        }
        if !s.id.is_null() {
            unsafe { void(s.id, self.be.sels.release) };
        }
        s.id = id;
        s.cap = cap;
        true
    }

    fn host(&self, b: B) -> *mut f32 {
        self.f.contents(self.bufs[b as usize].id) as *mut f32
    }

    /// The layers' norms, biases and convolution weights in `B::Consts` (made once per model).
    fn make_consts(&mut self, m: &Encoder) -> bool {
        let key = m.layers.first().map_or(0, |l| l.norm_ff1.as_ptr() as usize);
        if self.consts.as_ref().is_some_and(|c| c.key == key) {
            return true;
        }
        fn put(v: &mut Vec<f32>, x: &[f32]) -> usize {
            let o = v.len();
            v.extend_from_slice(x);
            v.resize(v.len().next_multiple_of(64), 0.0);
            o * 4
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
        if !self.ensure(B::Consts, v.len() * 4) {
            return false;
        }
        // SAFETY: Consts holds v.len() floats; the device is idle.
        unsafe { par_copy(self.host(B::Consts), v.as_ptr(), v.len()) };
        self.consts = Some(Consts {
            key,
            layers,
            out_norm,
            zeros,
        });
        true
    }
}

impl Session for MetalCohere {
    fn subsamples(&self) -> bool {
        self.be.mma().is_some()
    }

    fn encode_features(
        &mut self,
        m: &Encoder,
        sub: &Subsampler,
        taps: &[usize],
        out: &mut Vec<f32>,
        tap_out: &mut Vec<(usize, Vec<f32>)>,
    ) -> bool {
        let Some(n) = self.subsample(sub, m.d) else { return false };
        self.encode_rows(m, None, n, taps, out, tap_out)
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
        self.encode_rows(m, Some(x), n, taps, out, tap_out)
    }
}

impl MetalCohere {
    /// With no host rows, subsampling already filled B::X to the padded size.
    fn encode_rows(
        &mut self,
        m: &Encoder,
        x: Option<&[f32]>,
        n: usize,
        taps: &[usize],
        out: &mut Vec<f32>,
        tap_out: &mut Vec<(usize, Vec<f32>)>,
    ) -> bool {
        let be = self.be;
        let (d, nh, hd, inter, kc) = (m.d, m.heads, m.head_dim, m.inter, m.kernel);
        if n == 0
            || x.is_some_and(|x| x.len() != n * d)
            || m.layers.is_empty()
            || nh * hd != d
            || ![64, 128, 160, 256].contains(&hd)
            || d > 2048
            || !d.is_multiple_of(4)
        {
            return false;
        }
        if !inter.is_multiple_of(4) || kc == 0 || kc.is_multiple_of(2) || m.inv_freq.len() != hd / 2 {
            return false;
        }
        let ok_shapes = m.layers.iter().all(|l| {
            let ff = |f: &Ffn| {
                f.gate.n_out == inter
                    && f.up.n_out == inter
                    && f.gate.n_in == d
                    && f.up.n_in == d
                    && f.down.n_in == inter
                    && f.down.n_out == d
            };
            ff(&l.ff1)
                && ff(&l.ff2)
                && [&l.q, &l.k, &l.v, &l.o, &l.pw2].iter().all(|x| x.n_out == d && x.n_in == d)
                && l.pw1.n_out == 2 * d
                && l.pw1.n_in == d
                && l.dw.len() == d * kc
                && l.dw_b.is_none_or(|b| b.len() == d)
                && l.q_norm.len() == hd
                && l.k_norm.len() == hd
                && [l.norm_ff1, l.norm_att, l.norm_conv, l.norm_ff2, l.bn_scale, l.bn_shift]
                    .iter()
                    .all(|v| v.len() == d)
        });
        if !ok_shapes || m.out_norm.len() != d || taps.iter().any(|&t| t >= m.layers.len()) {
            return false;
        }
        let lins = m.layers.iter().flat_map(|l| {
            [
                &l.ff1.gate,
                &l.ff1.up,
                &l.ff1.down,
                &l.q,
                &l.k,
                &l.v,
                &l.o,
                &l.pw1,
                &l.pw2,
                &l.ff2.gate,
                &l.ff2.up,
                &l.ff2.down,
            ]
        });
        for l in lins.clone() {
            if !runnable(be, l) {
                return false;
            }
        }
        if !self.make_consts(m) {
            return false;
        }
        for l in lins {
            if let Some(mw) = l.dev.downcast_ref::<MetalWeight>() {
                mw.keep_resident(&be.residency);
            }
        }
        let r = n.next_multiple_of(MMA_TM);
        let half = hd / 2;
        let ok = self.ensure(B::X, r * d * 4)
            && self.ensure(B::Xh, r * inter.max(2 * d) * 2)
            && self.ensure(B::Rs, r * 4)
            && self.ensure(B::G, r * inter * 4)
            && self.ensure(B::U, r * inter * 4)
            && self.ensure(B::Y, r * d * 4)
            && self.ensure(B::Q, r * d * 4)
            && self.ensure(B::K, r * d * 4)
            && self.ensure(B::V, r * d * 4)
            && self.ensure(B::Att, r * d * 4)
            && self.ensure(B::A, r * 2 * d * 4)
            && self.ensure(B::Out, r * d * 4)
            && self.ensure(B::Taps, taps.len().max(1) * r * d * 4)
            && self.ensure(B::Rope, 2 * r * half * 4);
        if !ok {
            return false;
        }
        // RoPE tables of positions 0 .. n (as the CPU's `rope_tables`): cos then sin.
        let positions: Vec<usize> = (0..n).collect();
        let (cos, sin) = crate::kernels::rope_tables(&positions, m.inv_freq);
        // SAFETY: every buffer was sized above; the device is idle (the last pass was waited for).
        unsafe {
            if let Some(x) = x {
                let xb = self.host(B::X);
                std::ptr::copy_nonoverlapping(x.as_ptr(), xb, n * d);
                std::ptr::write_bytes(xb.add(n * d), 0, (r - n) * d);
            }
            let rb = self.host(B::Rope);
            std::ptr::copy_nonoverlapping(cos.as_ptr(), rb, n * half);
            std::ptr::copy_nonoverlapping(sin.as_ptr(), rb.add(r * half), n * half);
        }
        let ids: [Id; NBUF] = std::array::from_fn(|i| self.bufs[i].id);
        let id = |b: B| ids[b as usize];
        let c = self.consts.as_ref().unwrap();
        let cst = id(B::Consts);
        let p = &self.p;
        let mma = be.mma.as_ref().unwrap();
        let nl = m.layers.len();
        let (nu, du) = (n as u32, d as u32);
        // x += scale * (Y + b) (when `y` is given), then the RMSNorm of x with weight `w` into
        // Xh (or into Out, f32, with `to_out`).
        let res_norm = |e: &FastEnc, y: Option<(usize, f32)>, w: Option<usize>, to_out: bool| {
            e.pipe(p.res_norm);
            e.buf(id(B::X), 0, 0);
            e.buf(id(B::Y), 0, 1);
            e.buf(cst, y.map_or(c.zeros, |y| y.0), 2);
            e.buf(cst, w.unwrap_or(c.zeros), 3);
            e.buf(id(B::Xh), 0, 4);
            e.buf(id(B::Rs), 0, 5);
            e.buf(id(B::Out), 0, 6);
            e.bytes(
                &Car {
                    d: du,
                    n: nu,
                    scale: y.map_or(1.0, |y| y.1),
                    eps: m.eps,
                    has_y: y.is_some() as u32,
                    norm: w.is_some() as u32,
                    to_f32: to_out as u32,
                    _p: 0,
                },
                7,
            );
            e.dispatch((r, 1), 256);
            e.barrier();
        };
        // The feed-forward from Xh (normed rows) into Y.
        let ffn = |e: &FastEnc, f: &Ffn, gb: usize, ub: usize| {
            gemm_nb(e, be, &f.gate, id(B::Xh), id(B::Rs), r, (id(B::G), 0));
            gemm_nb(e, be, &f.up, id(B::Xh), id(B::Rs), r, (id(B::U), 0));
            e.barrier();
            e.pipe(p.glu_half);
            e.buf(id(B::G), 0, 0);
            e.buf(id(B::U), 0, 1);
            e.buf(cst, gb, 2);
            e.buf(cst, ub, 3);
            e.buf(id(B::Xh), 0, 4);
            e.buf(id(B::Rs), 0, 5);
            e.bytes(&[inter as u32, nu, 0, 0], 6);
            e.dispatch((r, 1), 256);
            e.barrier();
            gemm_nb(e, be, &f.down, id(B::Xh), id(B::Rs), r, (id(B::Y), 0));
            e.barrier();
        };
        let parts: Vec<std::ops::Range<usize>> = (0..nl.div_ceil(LAYERS_PER_CB).max(1))
            .map(|i| i * LAYERS_PER_CB..((i + 1) * LAYERS_PER_CB).min(nl))
            .collect();
        let (ok, _) = run_concurrent(be, &self.f, &parts, |e, range| {
            if range.start == 0 {
                res_norm(e, None, Some(c.layers[0].norms[0]), false);
            }
            for li in range.clone() {
                let l = &m.layers[li];
                let lc = &c.layers[li];
                // Half a feed-forward.
                ffn(e, &l.ff1, lc.ffb[0], lc.ffb[1]);
                res_norm(e, Some((lc.ffb[2], m.ff_scale)), Some(lc.norms[1]), false);
                // Self-attention.
                gemm_nb(e, be, &l.q, id(B::Xh), id(B::Rs), r, (id(B::Q), 0));
                gemm_nb(e, be, &l.k, id(B::Xh), id(B::Rs), r, (id(B::K), 0));
                gemm_nb(e, be, &l.v, id(B::Xh), id(B::Rs), r, (id(B::V), 0));
                e.barrier();
                e.pipe(p.qk);
                e.buf(id(B::Q), 0, 0);
                e.buf(id(B::K), 0, 1);
                e.buf(id(B::V), 0, 2);
                e.buf(cst, lc.attb[0], 3);
                e.buf(cst, lc.attb[1], 4);
                e.buf(cst, lc.attb[2], 5);
                e.buf(cst, lc.qn, 6);
                e.buf(cst, lc.kn, 7);
                e.buf(id(B::Rope), 0, 8);
                e.buf(id(B::Rope), r * half * 4, 9);
                let has_bias = l.q.bias.is_some() || l.k.bias.is_some() || l.v.bias.is_some();
                e.bytes(
                    &[
                        du,
                        hd as u32,
                        nu,
                        m.eps.to_bits(),
                        (hd as f32).powf(-0.5).to_bits(),
                        has_bias as u32,
                        0,
                        0,
                    ],
                    10,
                );
                e.dispatch3((n, nh, if has_bias { 3 } else { 2 }), hd);
                e.barrier();
                if !skip_op("attn") {
                    e.pipe(p.attn[[2, 4, 5, 8].iter().position(|&x| x == hd / 32).unwrap()]);
                    e.buf(id(B::Q), 0, 0);
                    e.buf(id(B::K), 0, 1);
                    e.buf(id(B::V), 0, 2);
                    e.buf(id(B::Att), 0, 3);
                    e.bytes(&[nu, du, hd as u32, 0], 4);
                    e.dispatch((n.div_ceil(4), nh), 128);
                }
                e.barrier();
                e.pipe(mma.x_half);
                e.buf(id(B::Att), 0, 0);
                e.buf(id(B::Xh), 0, 1);
                e.buf(id(B::Rs), 0, 2);
                e.bytes(&[du, 0, du, 0], 3);
                e.buf(id(B::Att), 0, 4);
                e.dispatch((r, 1), 256);
                e.barrier();
                gemm_nb(e, be, &l.o, id(B::Xh), id(B::Rs), r, (id(B::Y), 0));
                e.barrier();
                res_norm(e, Some((lc.attb[3], 1.0)), Some(lc.norms[2]), false);
                // The convolution module.
                gemm_nb(e, be, &l.pw1, id(B::Xh), id(B::Rs), r, (id(B::A), 0));
                e.barrier();
                if !skip_op("conv") {
                    e.pipe(p.conv_half);
                    e.buf(id(B::A), 0, 0);
                    e.buf(cst, lc.pwb[0], 1);
                    e.buf(cst, lc.dw, 2);
                    e.buf(cst, lc.dwb.unwrap_or(c.zeros), 3);
                    e.buf(cst, lc.bns, 4);
                    e.buf(cst, lc.bnh, 5);
                    e.buf(id(B::Xh), 0, 6);
                    e.buf(id(B::Rs), 0, 7);
                    e.bytes(&[du, nu, kc as u32, lc.dwb.is_some() as u32], 8);
                    e.dispatch((r, 1), 256);
                }
                e.barrier();
                gemm_nb(e, be, &l.pw2, id(B::Xh), id(B::Rs), r, (id(B::Y), 0));
                e.barrier();
                res_norm(e, Some((lc.pwb[1], 1.0)), Some(lc.norms[3]), false);
                // The other half feed-forward, then the next layer's first norm (or the final
                // one); a tapped block's output is copied out between the two.
                ffn(e, &l.ff2, lc.ffb[3], lc.ffb[4]);
                let next = if li + 1 < nl { c.layers[li + 1].norms[0] } else { c.out_norm };
                if let Some(ti) = taps.iter().position(|&t| t == li) {
                    res_norm(e, Some((lc.ffb[5], m.ff_scale)), None, false);
                    e.pipe(p.copy);
                    e.buf(id(B::X), 0, 0);
                    e.buf(id(B::Taps), ti * r * d * 4, 1);
                    e.bytes(&((n * d / 4) as u32), 2);
                    e.dispatch(((n * d / 4).div_ceil(256), 1), 256);
                    res_norm(e, None, Some(next), li + 1 == nl);
                } else {
                    res_norm(e, Some((lc.ffb[5], m.ff_scale)), Some(next), li + 1 == nl);
                }
            }
        });
        if !ok {
            return false;
        }
        out.resize(n * d, 0.0);
        let o = self.host(B::Out) as *const f32;
        // SAFETY: Out holds r >= n rows of d floats; the passes have completed. (Plain copies, not
        // the pool's: a pass may run on a thread of its own beside the host's pool work.)
        unsafe { std::ptr::copy_nonoverlapping(o, out.as_mut_ptr(), n * d) };
        tap_out.clear();
        let t = self.host(B::Taps) as *const f32;
        for (ti, &li) in taps.iter().enumerate() {
            let mut v = vec![0f32; n * d];
            // SAFETY: tap ti's n rows are at ti * r * d.
            unsafe { std::ptr::copy_nonoverlapping(t.add(ti * r * d), v.as_mut_ptr(), n * d) };
            tap_out.push((li, v));
        }
        true
    }
}

// ---- Decoder steps -----------------------------------------------------------------------------

/// Most rows a decoder step takes (the multi-token matvecs' widest class).
const DEC_ROWS: usize = 16;
/// Most keys `cd_attn` takes (`CD_MAXK` in the shader).
const CD_MAXK: usize = 4096;

/// Buffer slots of a decoder session.
#[derive(Clone, Copy)]
enum D {
    X = 0,
    H,
    Q,
    K,
    V,
    Att,
    G,
    Log,
    Cs,
    Meta,
    SelfK,
    SelfV,
    CrossK,
    CrossV,
    Consts,
}
const NDBUF: usize = 15;

/// A matvec of the decoder: its weight and multi-token kernels.
struct DMv {
    w: MvWeight,
    pipes: MvkPipe,
}

/// The decoder's matvecs and norms, made once per decoder.
struct DecPrep {
    /// A decoder may reuse the prepared buffers only for the same shapes and weights.
    shape: [usize; 6],
    key: usize,
    /// Per layer: q, k, v, o, cross q, cross o, the gate (of the gate / up pair), down.
    mv: Vec<[DMv; 8]>,
    /// The gate / up pair's up matrix per layer.
    up: Vec<MvWeight>,
    head: DMv,
    /// Byte offsets in `D::Consts`: per layer self_norm, q_norm, k_norm, cross_norm, cq_norm,
    /// ffn_norm; the final norm.
    norms: Vec<[usize; 6]>,
    norm: usize,
}

impl DecPrep {
    fn shape(m: &Decoder) -> [usize; 6] {
        [m.d, m.heads, m.kv_heads, m.head_dim, m.inter, m.vocab]
    }

    fn live(&self, m: &Decoder) -> bool {
        let same = |w: &MvWeight, l: &Lin| l.bias.is_none() && MvWeight::new(&l.w, l.dev, l.n_out, l.n_in).as_ref() == Some(w);
        Self::shape(m) == self.shape
            && m.norm.as_ptr() as usize == self.key
            && self.mv.len() == m.layers.len()
            && same(&self.head.w, &m.head)
            && self.mv.iter().zip(&self.up).zip(&m.layers).all(|((mv, up), l)| {
                let layers = [&l.q, &l.k, &l.v, &l.o, &l.cq, &l.co, &l.ffn.gate, &l.ffn.down];
                same(up, &l.ffn.up) && mv.iter().zip(layers).all(|(p, l)| same(&p.w, l))
            })
    }
}

pub(crate) struct MetalCohereDec {
    be: &'static MetalBackend,
    f: Fns,
    norm: Id,
    qk: Id,
    attn: Id,
    bufs: Vec<DBuf>,
    prep: Option<DecPrep>,
    /// The sequences: their cross rows' offsets and counts, their next positions.
    cross: Vec<(usize, usize)>,
    pos: Vec<usize>,
    max_len: usize,
    /// Layer stride in cross rows. A device projection pads only the final chunk.
    sum_n: usize,
}

// SAFETY: as `MetalCohere`.
unsafe impl Send for MetalCohereDec {}

#[repr(C)]
struct Cdq {
    nh: u32,
    nkv: u32,
    hd: u32,
    rope: u32,
    eps: f32,
    scale: f32,
    max_len: u32,
    slots: u32,
    layer: u32,
    _p: [u32; 3],
}

#[repr(C)]
struct Cda {
    nh: u32,
    nkv: u32,
    hd: u32,
    cross: u32,
    max_len: u32,
    slots: u32,
    layer: u32,
    sum_n: u32,
}

impl MetalBackend {
    /// [`crate::gpu::Backend::cohere_dec_session`]: on the multi-token matvecs.
    pub(crate) fn cohere_dec_session_impl(&'static self) -> Option<Box<dyn DecSession>> {
        Some(Box::new(MetalCohereDec {
            be: self,
            f: Fns::new(self),
            norm: self.named_pipeline("dec_rms_norm")?,
            qk: self.named_pipeline("cd_qk")?,
            attn: self.named_pipeline("cd_attn")?,
            bufs: (0..NDBUF)
                .map(|_| DBuf {
                    id: std::ptr::null_mut(),
                    cap: 0,
                })
                .collect(),
            prep: None,
            cross: Vec::new(),
            pos: Vec::new(),
            max_len: 0,
            sum_n: 0,
        }))
    }
}

impl Drop for MetalCohereDec {
    fn drop(&mut self) {
        let void: MsgVoid = self.be.o.msg_send();
        for b in &self.bufs {
            if !b.id.is_null() {
                unsafe { void(b.id, self.be.sels.release) };
            }
        }
    }
}

/// Grows `s` to at least `bytes` (contents lost when it grows).
fn grow(be: &MetalBackend, s: &mut DBuf, bytes: usize) -> bool {
    if s.cap >= bytes && !s.id.is_null() {
        return true;
    }
    let new_len: MsgNewBufLen = be.o.msg_send();
    let void: MsgVoid = be.o.msg_send();
    let cap = bytes.max(256).div_ceil(PAGE) * PAGE;
    let id = unsafe { new_len(be.device, be.sels.new_buffer_len, cap, 0) };
    if id.is_null() {
        return false;
    }
    if !s.id.is_null() {
        unsafe { void(s.id, be.sels.release) };
    }
    s.id = id;
    s.cap = cap;
    true
}

impl MetalCohereDec {
    fn ensure(&mut self, b: D, bytes: usize) -> bool {
        grow(self.be, &mut self.bufs[b as usize], bytes)
    }

    fn host(&self, b: D) -> *mut f32 {
        self.f.contents(self.bufs[b as usize].id) as *mut f32
    }

    /// The matvecs' kernels and the norms' weights (once per decoder).
    fn prepare(&mut self, m: &Decoder) -> bool {
        if self.prep.as_ref().is_some_and(|p| p.live(m)) {
            return true;
        }
        let be = self.be;
        let keep = |l: &Lin| {
            if let Some(mw) = l.dev.downcast_ref::<MetalWeight>() {
                mw.keep_resident(&be.residency);
            }
        };
        let dmv = |l: &Lin, pair: bool| -> Option<DMv> {
            if l.bias.is_some() {
                return None;
            }
            let w = MvWeight::new(&l.w, l.dev, l.n_out, l.n_in)?;
            let (_, ks) = mv_variant(w.fmt, l.n_in);
            let pipes = be.mvk_pipes(w.fmt, l.n_out, l.n_in, ks, DEC_ROWS, pair)?;
            keep(l);
            Some(DMv { w, pipes })
        };
        let mut mv = Vec::with_capacity(m.layers.len());
        let mut up = Vec::with_capacity(m.layers.len());
        for l in &m.layers {
            let set = (|| {
                Some([
                    dmv(&l.q, false)?,
                    dmv(&l.k, false)?,
                    dmv(&l.v, false)?,
                    dmv(&l.o, false)?,
                    dmv(&l.cq, false)?,
                    dmv(&l.co, false)?,
                    dmv(&l.ffn.gate, true)?,
                    dmv(&l.ffn.down, false)?,
                ])
            })();
            let u = &l.ffn.up;
            let (Some(set), Some(uw)) = (set, MvWeight::new(&u.w, u.dev, u.n_out, u.n_in)) else {
                return false;
            };
            if uw.fmt != set[6].w.fmt || u.bias.is_some() {
                return false;
            }
            keep(u);
            mv.push(set);
            up.push(uw);
        }
        let Some(head) = dmv(&m.head, false) else {
            return false;
        };
        let mut consts: Vec<f32> = Vec::new();
        let mut put = |x: &[f32]| -> usize {
            let o = consts.len();
            consts.extend_from_slice(x);
            consts.resize(consts.len().next_multiple_of(64), 0.0);
            o * 4
        };
        let norms: Vec<[usize; 6]> = m
            .layers
            .iter()
            .map(|l| {
                [
                    put(l.self_norm),
                    put(l.q_norm),
                    put(l.k_norm),
                    put(l.cross_norm),
                    put(l.cq_norm),
                    put(l.ffn_norm),
                ]
            })
            .collect();
        let norm = put(m.norm);
        if !self.ensure(D::Consts, consts.len() * 4) {
            return false;
        }
        // SAFETY: sized above; the device is idle.
        unsafe { std::ptr::copy_nonoverlapping(consts.as_ptr(), self.host(D::Consts), consts.len()) };
        self.prep = Some(DecPrep {
            key: m.norm.as_ptr() as usize,
            shape: DecPrep::shape(m),
            mv,
            up,
            head,
            norms,
            norm,
        });
        true
    }

    /// Allocate the group once, whether its cross caches are uploaded or computed in place.
    fn begin(&mut self, m: &Decoder, ns: &[usize], max_len: usize, align: usize) -> bool {
        self.pos.clear();
        let (d, nh, nkv, hd, nl) = (m.d, m.heads, m.kv_heads, m.head_dim, m.layers.len());
        let s = ns.len();
        let shapes = (1..=DEC_ROWS).contains(&s)
            && (1..=128).contains(&nl)
            && (1..=8192).contains(&d)
            && nh.checked_mul(hd) == Some(d)
            && nkv > 0
            && nh.is_multiple_of(nkv)
            && hd.is_multiple_of(32)
            && (32..=256).contains(&hd)
            && (1..=CD_MAXK).contains(&max_len)
            && (1..=32768).contains(&m.inter)
            && (1..=1048576).contains(&m.vocab)
            && m.norm.len() == d
            && m.head.n_in == d
            && ns.iter().all(|&n| (1..=CD_MAXK).contains(&n))
            && m.head.n_out == m.vocab
            && m.layers.iter().all(|l| {
                [&l.q, &l.o, &l.cq, &l.co].iter().all(|x| x.n_out == d && x.n_in == d)
                    && [&l.k, &l.v].iter().all(|x| x.n_out == nkv * hd && x.n_in == d)
                    && [l.q_norm, l.k_norm, l.cq_norm].iter().all(|w| w.len() == hd)
                    && [l.self_norm, l.cross_norm, l.ffn_norm].iter().all(|w| w.len() == d)
                    && l.ffn.gate.n_in == d
                    && l.ffn.up.n_in == d
                    && l.ffn.gate.n_out == m.inter
                    && l.ffn.up.n_out == m.inter
                    && l.ffn.down.n_in == m.inter
                    && l.ffn.down.n_out == d
            });
        if !shapes || !self.prepare(m) {
            return false;
        }
        let sum_n = ns.iter().sum::<usize>().next_multiple_of(align);
        let kvd = nkv * hd;
        let ok = self.ensure(D::SelfK, nl * s * max_len * kvd * 4)
            && self.ensure(D::SelfV, nl * s * max_len * kvd * 4)
            && self.ensure(D::CrossK, nl * sum_n * d * 4)
            && self.ensure(D::CrossV, nl * sum_n * d * 4);
        if !ok {
            return false;
        }
        self.cross.clear();
        let mut off = 0;
        for &n in ns {
            self.cross.push((off, n));
            off += n;
        }
        self.pos = vec![0; s];
        self.max_len = max_len;
        self.sum_n = sum_n;
        true
    }
}

impl DecSession for MetalCohereDec {
    fn start(&mut self, m: &Decoder, cross: &[Vec<(Vec<f32>, Vec<f32>)>], ns: &[usize], max_len: usize) -> bool {
        let d = m.d;
        if cross.len() != ns.len() || !self.begin(m, ns, max_len, 1) {
            self.pos.clear();
            return false;
        }
        if !cross
            .iter()
            .zip(ns)
            .all(|(c, &n)| c.len() == m.layers.len() && c.iter().all(|(k, v)| k.len() == n * d && v.len() == n * d))
        {
            self.pos.clear();
            return false;
        }
        // SAFETY: sized above; the device is idle. Layer l's rows of every sequence in order.
        unsafe {
            let (kb, vb) = (self.host(D::CrossK), self.host(D::CrossV));
            for (c, &(o, n)) in cross.iter().zip(&self.cross) {
                for (l, (k, v)) in c.iter().enumerate() {
                    let at = (l * self.sum_n + o) * d;
                    std::ptr::copy_nonoverlapping(k.as_ptr(), kb.add(at), n * d);
                    std::ptr::copy_nonoverlapping(v.as_ptr(), vb.add(at), n * d);
                }
            }
        }
        true
    }

    fn projects_cross(&self) -> bool {
        self.be.mma().is_some()
    }

    fn start_encoded(&mut self, m: &Decoder, cross: &Cross, states: &[&[f32]], ns: &[usize], max_len: usize) -> bool {
        self.pos.clear();
        let be = self.be;
        let Some(mma) = be.mma() else { return false };
        let (d, hd, enc) = (m.d, m.head_dim, cross.bridge.n_in);
        let valid = |l: &Lin, ni| l.n_in == ni && l.n_out == d && l.bias.is_none() && runnable(be, l);
        if !(32..=8192).contains(&enc)
            || !enc.is_multiple_of(32)
            || states.len() != ns.len()
            || !ns.iter().zip(states).all(|(&n, x)| n.checked_mul(enc) == Some(x.len()))
            || cross.layers.len() != m.layers.len()
            || !valid(&cross.bridge, enc)
            || !cross.layers.iter().all(|l| l.norm.len() == hd && valid(&l.k, d) && valid(&l.v, d))
            || !self.begin(m, ns, max_len, MMA_TM)
        {
            return false;
        }
        // Reuse the token scratch. The bridge overwrites the original states once x_half
        // has packed them. Each layer's projections then share the same packed bridge.
        let r = self.sum_n;
        let elems = r * d.max(enc);
        if !self.ensure(D::X, elems * 4) || !self.ensure(D::H, elems * 2) || !self.ensure(D::G, r * 4) {
            self.pos.clear();
            return false;
        }
        // SAFETY: validated the input lengths above. All rows including padding fit X.
        unsafe {
            let x = self.host(D::X);
            let mut off = 0;
            for state in states {
                std::ptr::copy_nonoverlapping(state.as_ptr(), x.add(off), state.len());
                off += state.len();
            }
            std::ptr::write_bytes(x.add(off), 0, r * enc - off);
        }
        let id = |b: D| self.bufs[b as usize].id;
        let (x, xh, rs) = (id(D::X), id(D::H), id(D::G));
        let pack = |e: &FastEnc, width: usize| {
            e.pipe(mma.x_half);
            e.buf(x, 0, 0);
            e.buf(xh, 0, 1);
            e.buf(rs, 0, 2);
            e.bytes(&[width as u32, 0, width as u32, 0], 3);
            e.buf(x, 0, 4); // no gather
            e.dispatch((r, 1), 256);
            e.barrier();
        };
        let stride = r * d * 4;
        let (ok, _) = run_concurrent(be, &self.f, std::slice::from_ref(&(0..cross.layers.len())), |e, layers| {
            pack(e, enc);
            gemm_nb(e, be, &cross.bridge, xh, rs, r, (x, 0));
            e.barrier();
            pack(e, d);
            for li in layers.clone() {
                let l = &cross.layers[li];
                gemm_nb(e, be, &l.k, xh, rs, r, (id(D::CrossK), li * stride));
                gemm_nb(e, be, &l.v, xh, rs, r, (id(D::CrossV), li * stride));
            }
            e.barrier();
            // One SIMD group per key head. dec_rms_norm reads each head before writing it.
            for li in layers {
                e.pipe(self.norm);
                e.buf(id(D::CrossK), li * stride, 0);
                e.buf(id(D::CrossK), li * stride, 1);
                e.bytes_slice(cross.layers[li].norm, 2);
                e.bytes(
                    &NormParams {
                        n: hd as u32,
                        eps: m.eps,
                        has_w: 1,
                        add: 0,
                        x_stride: hd as u32,
                        o_stride: hd as u32,
                        pre: 1.0,
                        _p: 0,
                    },
                    3,
                );
                e.dispatch((r * m.heads, 1), 32);
            }
        });
        if !ok {
            self.pos.clear();
        }
        ok
    }

    fn step(&mut self, m: &Decoder, slots: &[usize], x: &[f32], cos: &[f32], sin: &[f32], logits: Option<&mut [f32]>) -> bool {
        let (d, nh, nkv, hd, nl, v) = (m.d, m.heads, m.kv_heads, m.head_dim, m.layers.len(), m.vocab);
        let t = slots.len();
        let half = hd / 2;
        let s = self.pos.len();
        let Some(pr) = self.prep.as_ref() else { return false };
        if !pr.live(m)
            || t == 0
            || t > DEC_ROWS
            || x.len() != t * d
            || cos.len() != t * half
            || sin.len() != t * half
            || slots.iter().any(|&j| j >= s || self.pos[j] >= self.max_len)
            || (1..t).any(|i| slots[..i].contains(&slots[i]))
            || logits.as_ref().is_some_and(|l| l.len() < t * v)
        {
            return false;
        }
        let kvd = nkv * hd;
        let ok = self.ensure(D::X, t * d * 4)
            && self.ensure(D::H, t * d * 4)
            && self.ensure(D::Q, t * d * 4)
            && self.ensure(D::K, t * kvd * 4)
            && self.ensure(D::V, t * kvd * 4)
            && self.ensure(D::Att, t * d * 4)
            && self.ensure(D::G, t * m.inter * 4)
            && self.ensure(D::Log, t * v * 4)
            && self.ensure(D::Cs, t * hd * 4)
            && self.ensure(D::Meta, t * 16);
        if !ok {
            return false;
        }
        // SAFETY: sized above; the device is idle (the last step was waited for).
        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr(), self.host(D::X), t * d);
            let cs = self.host(D::Cs);
            let meta = self.host(D::Meta) as *mut u32;
            for (j, &sl) in slots.iter().enumerate() {
                std::ptr::copy_nonoverlapping(cos.as_ptr().add(j * half), cs.add(j * hd), half);
                std::ptr::copy_nonoverlapping(sin.as_ptr().add(j * half), cs.add(j * hd + half), half);
                let (co, cn) = self.cross[sl];
                let row = [sl as u32, self.pos[sl] as u32, co as u32, cn as u32];
                std::ptr::copy_nonoverlapping(row.as_ptr(), meta.add(4 * j), 4);
            }
        }
        let ids: [Id; NDBUF] = std::array::from_fn(|i| self.bufs[i].id);
        let id = |b: D| ids[b as usize];
        let pr = self.prep.as_ref().unwrap();
        let cst = id(D::Consts);
        let (max_len, sum_n) = (self.max_len, self.sum_n);
        let want = logits.is_some();
        let norm_threads = (d / 8).next_multiple_of(32).clamp(32, 1024);
        let scale = (hd as f32).powf(-0.5);
        // The RMSNorm of X's rows with the weights at `w` into H.
        let norm = |e: &FastEnc, w: usize| {
            e.pipe(self.norm);
            e.buf(id(D::X), 0, 0);
            e.buf(id(D::H), 0, 1);
            e.buf(cst, w, 2);
            e.bytes(
                &NormParams {
                    n: d as u32,
                    eps: m.eps,
                    has_w: 1,
                    add: 0,
                    x_stride: d as u32,
                    o_stride: d as u32,
                    pre: 1.0,
                    _p: 0,
                },
                3,
            );
            e.dispatch((t, 1), norm_threads);
            e.barrier();
        };
        // `y = W x` (by `mode`) of every row, x / y rows `sx` / `sy` floats apart; no barrier.
        let mv = |e: &FastEnc, a: &DMv, w2: Option<&MvWeight>, mode: MvMode, xb: D, yb: D, sx: usize, sy: usize| {
            encode_mvk_t(
                e,
                a.pipes.pick(t),
                &a.w,
                w2,
                mode,
                t,
                (id(xb), 0),
                (id(yb), 0),
                (id(yb), 0),
                (sx, sy, 0),
            );
        };
        let qk = |e: &FastEnc, l: usize, nkh: usize, rope: bool, qn: usize, kn: usize| {
            e.pipe(self.qk);
            e.buf(id(D::Q), 0, 0);
            e.buf(id(D::K), 0, 1);
            e.buf(id(D::V), 0, 2);
            e.buf(cst, qn, 3);
            e.buf(cst, kn, 4);
            e.buf(id(D::Cs), 0, 5);
            e.buf(id(D::Meta), 0, 6);
            e.buf(id(D::SelfK), 0, 7);
            e.buf(id(D::SelfV), 0, 8);
            e.bytes(
                &Cdq {
                    nh: nh as u32,
                    nkv: nkh as u32,
                    hd: hd as u32,
                    rope: rope as u32,
                    eps: m.eps,
                    scale,
                    max_len: max_len as u32,
                    slots: s as u32,
                    layer: l as u32,
                    _p: [0; 3],
                },
                9,
            );
            e.dispatch((nh + 2 * nkh, t), hd);
            e.barrier();
        };
        let attn = |e: &FastEnc, l: usize, cross: bool| {
            e.pipe(self.attn);
            e.buf(id(D::Q), 0, 0);
            e.buf(id(if cross { D::CrossK } else { D::SelfK }), 0, 1);
            e.buf(id(if cross { D::CrossV } else { D::SelfV }), 0, 2);
            e.buf(id(D::Att), 0, 3);
            e.buf(id(D::Meta), 0, 4);
            e.bytes(
                &Cda {
                    nh: nh as u32,
                    nkv: if cross { nh } else { nkv } as u32,
                    hd: hd as u32,
                    cross: cross as u32,
                    max_len: max_len as u32,
                    slots: s as u32,
                    layer: l as u32,
                    sum_n: sum_n as u32,
                },
                5,
            );
            e.dispatch((nh, t), hd);
            e.barrier();
        };
        let (ok, _) = run_concurrent(self.be, &self.f, std::slice::from_ref(&(0..1)), |e, _| {
            for li in 0..nl {
                let (w, nm) = (&pr.mv[li], &pr.norms[li]);
                // Self-attention.
                norm(e, nm[0]);
                mv(e, &w[0], None, MvMode::Store, D::H, D::Q, d, d);
                mv(e, &w[1], None, MvMode::Store, D::H, D::K, d, kvd);
                mv(e, &w[2], None, MvMode::Store, D::H, D::V, d, kvd);
                e.barrier();
                qk(e, li, nkv, true, nm[1], nm[2]);
                attn(e, li, false);
                mv(e, &w[3], None, MvMode::Add, D::Att, D::X, d, d);
                e.barrier();
                // Cross-attention.
                norm(e, nm[3]);
                mv(e, &w[4], None, MvMode::Store, D::H, D::Q, d, d);
                e.barrier();
                qk(e, li, 0, false, nm[4], nm[4]);
                attn(e, li, true);
                mv(e, &w[5], None, MvMode::Add, D::Att, D::X, d, d);
                e.barrier();
                // The feed-forward.
                norm(e, nm[5]);
                mv(e, &w[6], Some(&pr.up[li]), MvMode::SiluPair, D::H, D::G, d, m.inter);
                e.barrier();
                mv(e, &w[7], None, MvMode::Add, D::G, D::X, m.inter, d);
                e.barrier();
            }
            if want {
                norm(e, pr.norm);
                mv(e, &pr.head, None, MvMode::Store, D::H, D::Log, d, v);
            }
        });
        if !ok {
            return false;
        }
        for &sl in slots {
            self.pos[sl] += 1;
        }
        if let Some(l) = logits {
            // SAFETY: Log holds t rows of the vocabulary; the step has completed.
            unsafe { std::ptr::copy_nonoverlapping(self.host(D::Log), l.as_mut_ptr(), t * v) };
        }
        true
    }
}
