//! Whole Cohere Transcribe 2 encoder passes on Metal ([`crate::gpu::cohere`]): every conformer
//! layer of a window in a few command buffers, the activations in device buffers that live as
//! long as the session. The matmuls are the half GEMMs (`MMA_SHADER_SRC`: half input rows with a
//! power-of-two scale, on the matrix units or the SIMD-group matrices), attention, the
//! convolution module's middle and the norms the `ca_*` kernels of `metal_cohere.metal`.

use super::decode::{FastEnc, Fns, run_concurrent};
use super::*;
use crate::gpu::cohere::{Encoder, Ffn, Lin, Session};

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
/// scales `rs`), rows `l.n_out` floats apart; no barrier. The row tiles as the prefill plans
/// choose them: 128 rows on the matrix units unless that leaves few threadgroups, else 64, or 32
/// where 64 still leaves few (a window's few hundred positions keep the GPU busy only so).
fn gemm_nb(e: &FastEnc, be: &MetalBackend, l: &Lin, xh: Id, rs: Id, rows: usize, y: Id) {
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
    e.buf(y, 0, 3);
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
    fn encode(
        &mut self,
        m: &Encoder,
        x: &[f32],
        n: usize,
        taps: &[usize],
        out: &mut Vec<f32>,
        tap_out: &mut Vec<(usize, Vec<f32>)>,
    ) -> bool {
        let be = self.be;
        let (d, nh, hd, inter, kc) = (m.d, m.heads, m.head_dim, m.inter, m.kernel);
        if n == 0 || x.len() != n * d || nh * hd != d || ![64, 128, 160, 256].contains(&hd) || d > 2048 || !d.is_multiple_of(4) {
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
            let xb = self.host(B::X);
            std::ptr::copy_nonoverlapping(x.as_ptr(), xb, n * d);
            std::ptr::write_bytes(xb.add(n * d), 0, (r - n) * d);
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
            gemm_nb(e, be, &f.gate, id(B::Xh), id(B::Rs), r, id(B::G));
            gemm_nb(e, be, &f.up, id(B::Xh), id(B::Rs), r, id(B::U));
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
            gemm_nb(e, be, &f.down, id(B::Xh), id(B::Rs), r, id(B::Y));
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
                gemm_nb(e, be, &l.q, id(B::Xh), id(B::Rs), r, id(B::Q));
                gemm_nb(e, be, &l.k, id(B::Xh), id(B::Rs), r, id(B::K));
                gemm_nb(e, be, &l.v, id(B::Xh), id(B::Rs), r, id(B::V));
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
                gemm_nb(e, be, &l.o, id(B::Xh), id(B::Rs), r, id(B::Y));
                e.barrier();
                res_norm(e, Some((lc.attb[3], 1.0)), Some(lc.norms[2]), false);
                // The convolution module.
                gemm_nb(e, be, &l.pw1, id(B::Xh), id(B::Rs), r, id(B::A));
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
                gemm_nb(e, be, &l.pw2, id(B::Xh), id(B::Rs), r, id(B::Y));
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
