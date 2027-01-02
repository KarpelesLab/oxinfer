//! Int8 prefill GEMM (aarch64 SDOT and SMMLA).
//!
//! The quantized matrices' rows are unpacked, four at a time, into int8 tiles with the rows
//! interleaved by groups of four values (`[block of 32][group of 4][row][4]`), plus their f32
//! scales per 32 (and integer scales per 16, mins per 32, as the format needs). The activations
//! are the per-32 int8 blocks the decode kernels use (`QAct`). A micro-kernel then broadcasts four
//! activation bytes of one token per `SDOT` (by element) against four rows, so each instruction
//! adds sixteen products into one int32 lane per row, without horizontal reductions; integer sums
//! per block of 32 are scaled into f32 accumulators.
//!
//! On Linux (Arm's own cores) the GEMM is cache-blocked by columns, and where the CPU has i8mm it runs
//! on `SMMLA` instead: weight rows and tokens two by two, 8 bytes of each per register, 32
//! products per instruction into a 2 x 2 tile of int32 sums ([`gemm_rows_mmla`]). On a
//! Cortex-X925 that instruction issues at SDOT's rate. Same integer sums, same f32 operations in
//! the same order: bit-identical results.
//!
//! Rounding the activations to int8 is the decode kernels' approximation (and llama.cpp's for
//! prefill); the f32 sums run in another order than the decode kernels', so rows are close to
//! but not bit-identical to them.
#![allow(unsafe_op_in_unsafe_fn)]

use crate::kernels::{I8Layout, QMat};
use crate::quant::QBLOCK;
use std::arch::aarch64::*;

/// One row unpacked by [`QMat::unpack_row_i8`]: `q` (`n_in`), `ds` and `mn` (`n_in / 32`), `sc`
/// (`n_in / 16`).
pub struct URow {
    pub q: Vec<i8>,
    pub ds: Vec<f32>,
    pub mn: Vec<f32>,
    pub sc: Vec<i32>,
}

impl URow {
    const fn new() -> Self {
        Self {
            q: Vec::new(),
            ds: Vec::new(),
            mn: Vec::new(),
            sc: Vec::new(),
        }
    }
    fn fit(&mut self, n_in: usize) {
        if self.q.len() < n_in {
            self.q.resize(n_in, 0);
            self.ds.resize(n_in / QBLOCK, 0.0);
            self.mn.resize(n_in / QBLOCK, 0.0);
            self.sc.resize(n_in / 16, 0);
        }
    }
}

/// Four rows interleaved: `q[b * 128 + 16 * g + 4 * r + e]` is element `32 b + 4 g + e` of row
/// `r`; `ds[4 b + r]`, `mn[4 b + r]`; `sc[8 b + 4 h + r]` scales half `h` of block `b`.
struct Tile {
    q: Vec<i8>,
    ds: Vec<f32>,
    mn: Vec<f32>,
    sc: Vec<i32>,
}

impl Tile {
    const fn new() -> Self {
        Self {
            q: Vec::new(),
            ds: Vec::new(),
            mn: Vec::new(),
            sc: Vec::new(),
        }
    }
    fn fit(&mut self, n_in: usize) {
        let nb = n_in / QBLOCK;
        if self.q.len() < nb * 128 {
            self.q.resize(nb * 128, 0);
            self.ds.resize(nb * 4, 0.0);
            self.mn.resize(nb * 4, 0.0);
            self.sc.resize(nb * 8, 0);
        }
    }

    /// Rows `r..r + 4` of `m` (rows past `n_out` as zeros).
    unsafe fn fill<M: QMat + ?Sized>(&mut self, m: &M, lay: I8Layout, r: usize, rows: &mut [URow; 4]) {
        let n_in = m.n_in();
        let nb = n_in / QBLOCK;
        self.fit(n_in);
        // A matrix stored four rows at a time fills it directly (the same values).
        let filled = if lay.min32 || lay.sc16 {
            m.fill_k_tile4(
                r,
                self.q.as_mut_ptr(),
                self.ds.as_mut_ptr(),
                self.mn.as_mut_ptr(),
                self.sc.as_mut_ptr(),
                None,
            )
        } else {
            m.fill_tile4(r, self.q.as_mut_ptr(), self.ds.as_mut_ptr())
        };
        if filled {
            return;
        }
        for (i, u) in rows.iter_mut().enumerate() {
            u.fit(n_in);
            if r + i < m.n_out() {
                m.unpack_row_i8(r + i, u.q.as_mut_ptr(), u.ds.as_mut_ptr(), u.mn.as_mut_ptr(), u.sc.as_mut_ptr());
            } else {
                u.q[..n_in].fill(0);
                u.ds[..nb].fill(0.0);
                u.mn[..nb].fill(0.0);
                u.sc[..n_in / 16].fill(0);
            }
        }
        let q = self.q.as_mut_ptr();
        for b in 0..nb {
            for h in 0..2 {
                let o = 32 * b + 16 * h;
                let v = rows.each_ref().map(|u| vreinterpretq_u32_s8(vld1q_s8(u.q.as_ptr().add(o))));
                let (t0, t1) = (vtrn1q_u32(v[0], v[1]), vtrn2q_u32(v[0], v[1]));
                let (t2, t3) = (vtrn1q_u32(v[2], v[3]), vtrn2q_u32(v[2], v[3]));
                let (t0, t1, t2, t3) = (
                    vreinterpretq_u64_u32(t0),
                    vreinterpretq_u64_u32(t1),
                    vreinterpretq_u64_u32(t2),
                    vreinterpretq_u64_u32(t3),
                );
                let w = [vtrn1q_u64(t0, t2), vtrn1q_u64(t1, t3), vtrn2q_u64(t0, t2), vtrn2q_u64(t1, t3)];
                for (g, wg) in w.iter().enumerate() {
                    vst1q_s8(q.add(b * 128 + 64 * h + 16 * g), vreinterpretq_s8_u64(*wg));
                }
            }
        }
        // The scale arrays already have the row order vst4 wants.
        // Interleave four groups at a time for the SDOT lanes.
        let pack = |dst: *mut u32, src: [*const u32; 4], len: usize| {
            let mut i = 0;
            while i + 4 <= len {
                let [a, b, c, d] = src.map(|x| vld1q_u32(x.add(i)));
                vst4q_u32(dst.add(4 * i), uint32x4x4_t(a, b, c, d));
                i += 4;
            }
            while i < len {
                for (r, x) in src.iter().enumerate() {
                    *dst.add(4 * i + r) = *x.add(i);
                }
                i += 1;
            }
        };
        pack(self.ds.as_mut_ptr().cast(), rows.each_ref().map(|u| u.ds.as_ptr().cast()), nb);
        if lay.min32 {
            pack(self.mn.as_mut_ptr().cast(), rows.each_ref().map(|u| u.mn.as_ptr().cast()), nb);
        }
        if lay.sc16 {
            pack(self.sc.as_mut_ptr().cast(), rows.each_ref().map(|u| u.sc.as_ptr().cast()), nb * 2);
        }
    }
}

/// `acc` (int32 per row) += sixteen products: rows' bytes `w` (4 per row) times bytes
/// `4L..4L + 4` of `x`, broadcast.
#[inline(always)]
unsafe fn sdot_lane<const L: i32>(acc: int32x4_t, w: int8x16_t, x: int8x16_t) -> int32x4_t {
    let mut r = acc;
    std::arch::asm!(
        ".arch_extension dotprod",
        "sdot {r:v}.4s, {w:v}.16b, {x:v}.4b[{l}]",
        r = inout(vreg) r,
        w = in(vreg) w,
        x = in(vreg) x,
        l = const L,
        options(pure, nomem, nostack)
    );
    r
}

/// Activations of the tokens of one micro-kernel call (`I8Act` from a token on).
#[derive(Clone, Copy)]
struct Xs {
    q: *const i8,
    s: *const f32,
    f: *const f32,
    n_in: usize,
}

/// Activations `[t, n_in]` for the GEMM: per block of 32, int8 values `q1` with scale
/// `s1 = amax / 127`, and with two planes (`np`) also the rounding residual in int8 at a step
/// of `s1 / 254`: `x ~ s1 / 254 * (254 q1 + q2)` (errors below `amax / 64516`, about 16-bit
/// precision; one plane gives the decode kernels' `amax / 254`). With three, what the two
/// leave, at a step of `s1 / 254 / 254` (a float32's own precision). A token's row holds, per
/// block and half of 16, `q1` (then `q2`, then `q3`) vectors. `s` is the scale of the integer
/// sums (`s1`, or `s1 / 254` with two planes and three: the third's sums take a 254th of it);
/// `f` the exact f32 block sums.
///
/// The residual is needed in every matrix: on Llama 3.2 1B, two planes for only the blocks with
/// the largest steps (95% of the squared rounding error) or for only the down projections left
/// the KL against f32 at 3e-4 / 5e-4, against 9.5e-4 for one plane and 2e-6 for two everywhere.
///
/// With `pairs` (for the SMMLA GEMM) tokens go two by two: pair `p` (tokens `2p`,
/// `2p + 1`; a missing last one is zeros) holds each block of 32 plane by plane.
/// Each plane has four groups of 8 bytes of each token. `s` / `f` hold
/// per pair and block the four values `[t0, t1, t0, t1]`, the order of an SMMLA's 2 x 2 sums.
pub(crate) struct I8Act {
    q: Vec<i8>,
    s: Vec<f32>,
    f: Vec<f32>,
    t: usize,
    n_in: usize,
    np: usize,
    pairs: bool,
}

/// Reuse a prompt's activation allocations across layers, including
/// both the original tokens and the larger batches of routed rows.
/// Keep at most eight sets, all released with the last ScratchScope.
type Bufs = (Vec<i8>, Vec<f32>, Vec<f32>);
static KEPT: std::sync::Mutex<Vec<Bufs>> = std::sync::Mutex::new(Vec::new());
const KEEP_BYTES: usize = 1 << 18;

pub(crate) fn drop_kept() {
    KEPT.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

impl Drop for I8Act {
    fn drop(&mut self) {
        if self.q.len() >= KEEP_BYTES && crate::kernels::scratch_open() {
            let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
            if kept.len() < 8 && crate::kernels::scratch_open() {
                kept.push((
                    std::mem::take(&mut self.q),
                    std::mem::take(&mut self.s),
                    std::mem::take(&mut self.f),
                ));
            }
        }
    }
}

impl I8Act {
    /// The activations in the layout of the GEMM that [`gemm_rows`] runs on this CPU.
    /// `np` planes: 1 to [`crate::kernels::I8_MAX_PLANES`].
    pub(crate) fn new(x: &[f32], t: usize, n_in: usize, np: usize) -> Self {
        Self::with_layout(x, t, n_in, np, mmla())
    }

    /// A pair straddling an expert boundary must be multiplied by both
    /// matrices. Keep SDOT for short or fragmented multi-plane segments.
    pub(crate) fn grouped(x: &crate::kernels::GroupedInput, t: usize, n_in: usize, np: usize, segs: &[(usize, usize)]) -> Self {
        let pairs = mmla()
            && (np == 1 || {
                let (mut count, mut rows, mut lanes) = (0, 0, 0);
                for &(s, len) in segs {
                    if len != 0 {
                        count += 1;
                        rows += len;
                        lanes += (s % 2 + len).next_multiple_of(2);
                    }
                }
                rows >= count * 4 && lanes - rows <= rows / 4
            });
        if let crate::kernels::GroupedInput::Routed { tokens, map, .. } = x {
            let n = tokens.len() / n_in;
            if n < t {
                // A token contributes to several experts. Round it once, then
                // gather the packed bytes, scales and sums in expert order.
                let a = Self::with_layout(tokens, n, n_in, np, false);
                return a.gathered(map, pairs);
            }
        }
        Self::with_layout(x.gathered(), t, n_in, np, pairs)
    }

    fn empty(t: usize, n_in: usize, planes: usize, pairs: bool) -> Self {
        let span = if pairs {
            t.checked_next_multiple_of(2).expect("activation too large")
        } else {
            t
        };
        let nq = span
            .checked_mul(n_in)
            .and_then(|v| v.checked_mul(planes))
            .expect("activation too large");
        let ns = span * (n_in / QBLOCK) * if pairs { 2 } else { 1 };
        let reused = if nq >= KEEP_BYTES && crate::kernels::scratch_open() {
            let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
            kept.iter()
                .position(|(q, s, _)| q.len() == nq && s.len() == ns)
                .map(|i| kept.swap_remove(i))
        } else {
            None
        };
        let (q, s, f) = match reused {
            None => (vec![0; nq], vec![0.; ns], vec![0.; ns]),
            Some((mut q, mut s, mut f)) => {
                // Only the second lane of the last pair can be unwritten.
                // Clear the pair together before its first lane is stored.
                if span != t {
                    q[nq - 2 * n_in * planes..].fill(0);
                    s[ns - 4 * (n_in / QBLOCK)..].fill(0.);
                    f[ns - 4 * (n_in / QBLOCK)..].fill(0.);
                }
                (q, s, f)
            }
        };
        Self {
            q,
            s,
            f,
            t,
            n_in,
            np: planes,
            pairs,
        }
    }

    /// Turn one row of SDOT activations per token into one row per
    /// route. SMMLA interleaves 8 bytes from each row of a pair.
    fn gathered(&self, map: &[usize], pairs: bool) -> Self {
        assert!(!self.pairs && map.iter().all(|&i| i < self.t));
        let (n_in, planes) = (self.n_in, self.np);
        let nb = n_in / QBLOCK;
        let mut a = Self::empty(map.len(), n_in, planes, pairs);
        struct P(*mut i8, *mut f32, *mut f32);
        // SAFETY: each task writes a unique row or row pair. The
        // checked source indices refer to immutable, separate buffers.
        unsafe impl Sync for P {}
        let p = P(a.q.as_mut_ptr(), a.s.as_mut_ptr(), a.f.as_mut_ptr());
        if !pairs {
            crate::pool::run(map.len(), &|i| unsafe {
                let p = &p;
                let r = map[i];
                let nq = n_in * planes;
                std::ptr::copy_nonoverlapping(self.q.as_ptr().add(r * nq), p.0.add(i * nq), nq);
                std::ptr::copy_nonoverlapping(self.s.as_ptr().add(r * nb), p.1.add(i * nb), nb);
                std::ptr::copy_nonoverlapping(self.f.as_ptr().add(r * nb), p.2.add(i * nb), nb);
            });
            return a;
        }
        crate::pool::run(map.len().div_ceil(2), &|i| unsafe {
            let p = &p;
            let r = map[2 * i];
            let other = map.get(2 * i + 1).copied();
            let r1 = other.unwrap_or(r);
            let x = self.q.as_ptr().add(r * n_in * planes);
            let y = self.q.as_ptr().add(r1 * n_in * planes);
            let dst = p.0.add(2 * i * n_in * planes);
            for b in 0..nb {
                for h in 0..2 {
                    for plane in 0..planes {
                        let k = (b * 32 + h * 16) * planes + plane * 16;
                        let o = b * 64 * planes + h * 32 + plane * 64;
                        let v = vreinterpretq_s64_s8(vld1q_s8(x.add(k)));
                        let w = if other.is_some() {
                            vreinterpretq_s64_s8(vld1q_s8(y.add(k)))
                        } else {
                            vdupq_n_s64(0)
                        };
                        vst2q_s64(dst.add(o).cast(), int64x2x2_t(v, w));
                    }
                }
            }
            let interleave = |dst: *mut f32, src: &[f32]| {
                let a = src.as_ptr().add(r * nb);
                let b = src.as_ptr().add(r1 * nb);
                let out = dst.add(4 * i * nb);
                let mut j = 0;
                while j + 4 <= nb {
                    let x = vld1q_f32(a.add(j));
                    let y = if other.is_some() { vld1q_f32(b.add(j)) } else { vdupq_n_f32(0.) };
                    vst4q_f32(out.add(4 * j), float32x4x4_t(x, y, x, y));
                    j += 4;
                }
                while j < nb {
                    let x = *a.add(j);
                    let y = if other.is_some() { *b.add(j) } else { 0. };
                    std::ptr::copy_nonoverlapping([x, y, x, y].as_ptr(), out.add(4 * j), 4);
                    j += 1;
                }
            };
            interleave(p.1, &self.s);
            interleave(p.2, &self.f);
        });
        a
    }

    fn with_layout(x: &[f32], t: usize, n_in: usize, planes: usize, pairs: bool) -> Self {
        assert_eq!(t.checked_mul(n_in), Some(x.len()));
        assert!(n_in.is_multiple_of(QBLOCK) && (1..=crate::kernels::I8_MAX_PLANES).contains(&planes));
        let nb = n_in / QBLOCK;
        let two = planes > 1;
        let mut a = Self::empty(t, n_in, planes, pairs);
        struct P(*mut i8, *mut f32, *mut f32);
        unsafe impl Sync for P {}
        let p = P(a.q.as_mut_ptr(), a.s.as_mut_ptr(), a.f.as_mut_ptr());
        let run = |c: usize| unsafe {
            let p = &p;
            for b in 0..nb {
                let src = x.as_ptr().add(c * n_in + 32 * b);
                let v: [float32x4_t; 8] = std::array::from_fn(|i| vld1q_f32(src.add(4 * i)));
                let mut m = vdupq_n_f32(0.0);
                let mut sum = vdupq_n_f32(0.0);
                for x in v {
                    m = vmaxnmq_f32(m, vabsq_f32(x));
                    sum = vaddq_f32(sum, x);
                }
                let amax = vmaxnmvq_f32(m);
                let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                let s1 = amax / 127.0;
                let (s2, _) = crate::kernels::i8_plane_step(s1, inv, 1);
                let (_, i3) = crate::kernels::i8_plane_step(s1, inv, 2);
                let o = p.0.add((c * n_in + 32 * b) * planes);
                // Pair layout: this token's 8 bytes of each 16 of its pair.
                let (pr, k) = (c / 2, c % 2);
                let op = p.0.wrapping_add((pr * 2 * n_in + 64 * b) * planes + 8 * k);
                for h in 0..2 {
                    let mut q1 = [vdupq_n_s32(0); 4];
                    let mut q2 = [vdupq_n_s32(0); 4];
                    let mut q3 = [vdupq_n_s32(0); 4];
                    for i in 0..4 {
                        let xv = v[4 * h + i];
                        q1[i] = vcvtaq_s32_f32(vmulq_n_f32(xv, inv));
                        if two {
                            let e = vfmsq_n_f32(xv, vcvtq_f32_s32(q1[i]), s1);
                            q2[i] = vcvtaq_s32_f32(vmulq_n_f32(e, inv * 254.0));
                            if planes > 2 {
                                // (The stored `q2`: an int8.)
                                let k = vmaxq_s32(vminq_s32(q2[i], vdupq_n_s32(127)), vdupq_n_s32(-128));
                                let e = vfmsq_n_f32(e, vcvtq_f32_s32(k), s2);
                                q3[i] = vcvtaq_s32_f32(vmulq_n_f32(e, i3));
                            }
                        }
                    }
                    let n8 = |q: &[int32x4_t; 4]| {
                        vcombine_s8(
                            vqmovn_s16(vcombine_s16(vqmovn_s32(q[0]), vqmovn_s32(q[1]))),
                            vqmovn_s16(vcombine_s16(vqmovn_s32(q[2]), vqmovn_s32(q[3]))),
                        )
                    };
                    if pairs {
                        let store = |plane: usize, v| {
                            let p = op.add(64 * plane + 32 * h);
                            vst1_s8(p, vget_low_s8(v));
                            vst1_s8(p.add(16), vget_high_s8(v));
                        };
                        store(0, n8(&q1));
                        if two {
                            store(1, n8(&q2));
                        }
                        if planes == 3 {
                            store(2, n8(&q3));
                        }
                        continue;
                    }
                    vst1q_s8(o.add(16 * planes * h), n8(&q1));
                    if two {
                        vst1q_s8(o.add(16 * planes * h + 16), n8(&q2));
                    }
                    if planes > 2 {
                        vst1q_s8(o.add(16 * planes * h + 32), n8(&q3));
                    }
                }
                if pairs {
                    let (ps, pf) = (p.1.add((pr * nb + b) * 4), p.2.add((pr * nb + b) * 4));
                    let fs = vaddvq_f32(sum);
                    for j in [k, 2 + k] {
                        *ps.add(j) = if two { s1 / 254.0 } else { s1 };
                        *pf.add(j) = fs;
                    }
                    continue;
                }
                *p.1.add(c * nb + b) = if two { s1 / 254.0 } else { s1 };
                *p.2.add(c * nb + b) = vaddvq_f32(sum);
            }
        };
        if t == 1 {
            run(0);
        } else {
            crate::pool::run(t, &|c| run(c));
        }
        a
    }

    fn at(&self, c: usize) -> Xs {
        let nb = self.n_in / QBLOCK;
        debug_assert!(!self.pairs);
        Xs {
            q: unsafe { self.q.as_ptr().add(c * self.n_in * self.np) },
            s: unsafe { self.s.as_ptr().add(c * nb) },
            f: unsafe { self.f.as_ptr().add(c * nb) },
            n_in: self.n_in,
        }
    }

    /// The pair layout from pair `p` on.
    fn pair_at(&self, p: usize) -> Xs {
        let nb = self.n_in / QBLOCK;
        debug_assert!(self.pairs);
        Xs {
            q: unsafe { self.q.as_ptr().add(p * 2 * self.n_in * self.np) },
            s: unsafe { self.s.as_ptr().add(p * nb * 4) },
            f: unsafe { self.f.as_ptr().add(p * nb * 4) },
            n_in: self.n_in,
        }
    }
}

/// Whether the GEMM is the SMMLA one ([`gemm_rows_mmla`]): the CPU has i8mm and the tuning asks
/// for it (see [`tuning`]).
pub(crate) fn mmla() -> bool {
    tuning().4 && crate::kernels::cpu_has_i8mm()
}

/// `acc` (2 x 2 int32: rows of `a` by rows of `b`) += the 2 x 8 bytes of `a` times the 2 x 8
/// bytes of `b` transposed: 32 products.
#[inline(always)]
unsafe fn smmla(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut r = acc;
    std::arch::asm!(
        ".arch_extension i8mm",
        "smmla {r:v}.4s, {a:v}.16b, {b:v}.16b",
        r = inout(vreg) r,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack)
    );
    r
}

/// Row pairs per [`MTile`] (8 rows).
const MRP: usize = 4;

/// Maximum token pairs per kernel call. Partial sums use the active pair count.
const MTP: usize = 4;

/// Eight rows for the SMMLA GEMM, by pairs: `q[(i * MRP + p) * 16 + 8 k + e]` is input
/// `8 i + e` of row `2 p + k`; `ds` and `mn` hold per block of 32 and pair `[r0, r0, r1, r1]`
/// (`[(b * MRP + p) * 4]`, the order of an SMMLA's 2 x 2 sums), `sc` the same per half block
/// (`[((2 b + h) * MRP + p) * 4]`).
struct MTile {
    q: Vec<i8>,
    ds: Vec<f32>,
    mn: Vec<f32>,
    sc: Vec<i32>,
}

impl MTile {
    const fn new() -> Self {
        Self {
            q: Vec::new(),
            ds: Vec::new(),
            mn: Vec::new(),
            sc: Vec::new(),
        }
    }

    /// Rows `r..r + 8` of `m` (rows from `r1` on as zeros).
    unsafe fn fill<M: QMat + ?Sized>(&mut self, m: &M, lay: I8Layout, r: usize, r1: usize, rows: &mut [URow; 4]) {
        let n_in = m.n_in();
        let nb = n_in / QBLOCK;
        if self.q.len() < n_in * 2 * MRP {
            self.q.resize(n_in * 2 * MRP, 0);
            self.ds.resize(nb * 4 * MRP, 0.0);
            self.mn.resize(nb * 4 * MRP, 0.0);
            self.sc.resize(nb * 8 * MRP, 0);
        }
        let q = self.q.as_mut_ptr();
        // Pack four rows (two pairs) directly where the format supports it.
        let mut direct = [false; MRP];
        for p in (0..MRP).step_by(2) {
            if r + 2 * p + 4 > r1 {
                continue;
            }
            let filled = if lay.min32 || lay.sc16 {
                m.fill_k_tile4(
                    r + 2 * p,
                    q,
                    self.ds.as_mut_ptr(),
                    self.mn.as_mut_ptr(),
                    self.sc.as_mut_ptr(),
                    Some((p, MRP)),
                )
            } else {
                m.fill_pairs4(r + 2 * p, q, self.ds.as_mut_ptr(), p, MRP)
            };
            if filled {
                direct[p] = true;
                direct[p + 1] = true;
            }
        }
        for p in (0..MRP).filter(|&p| !direct[p]) {
            for (k, u) in rows.iter_mut().enumerate().take(2) {
                u.fit(n_in);
                if r + 2 * p + k < r1 {
                    m.unpack_row_i8(
                        r + 2 * p + k,
                        u.q.as_mut_ptr(),
                        u.ds.as_mut_ptr(),
                        u.mn.as_mut_ptr(),
                        u.sc.as_mut_ptr(),
                    );
                } else {
                    u.q[..n_in].fill(0);
                    u.ds[..nb].fill(0.0);
                    u.mn[..nb].fill(0.0);
                    u.sc[..n_in / 16].fill(0);
                }
            }
            let (u0, u1) = (&rows[0], &rows[1]);
            for o in (0..n_in).step_by(16) {
                let a = vreinterpretq_s64_s8(vld1q_s8(u0.q.as_ptr().add(o)));
                let b = vreinterpretq_s64_s8(vld1q_s8(u1.q.as_ptr().add(o)));
                let d = q.add((o / 8 * MRP + p) * 16);
                vst1q_s8(d, vreinterpretq_s8_s64(vzip1q_s64(a, b)));
                vst1q_s8(d.add(16 * MRP), vreinterpretq_s8_s64(vzip2q_s64(a, b)));
            }
            // Pair metadata is repeated for both token lanes. Zip four
            // groups at once, then duplicate each lane in the store order.
            let pack = |dst: *mut u32, a: *const u32, b: *const u32, len: usize| {
                let out = |i| dst.add((i * MRP + p) * 4);
                let mut i = 0;
                while i + 4 <= len {
                    let (a, b) = (vld1q_u32(a.add(i)), vld1q_u32(b.add(i)));
                    let (x, y) = (vzip1q_u32(a, b), vzip2q_u32(a, b));
                    vst1q_u32(out(i), vzip1q_u32(x, x));
                    vst1q_u32(out(i + 1), vzip2q_u32(x, x));
                    vst1q_u32(out(i + 2), vzip1q_u32(y, y));
                    vst1q_u32(out(i + 3), vzip2q_u32(y, y));
                    i += 4;
                }
                while i < len {
                    vst1q_u32(out(i), vcombine_u32(vld1_dup_u32(a.add(i)), vld1_dup_u32(b.add(i))));
                    i += 1;
                }
            };
            pack(self.ds.as_mut_ptr().cast(), u0.ds.as_ptr().cast(), u1.ds.as_ptr().cast(), nb);
            if lay.min32 {
                pack(self.mn.as_mut_ptr().cast(), u0.mn.as_ptr().cast(), u1.mn.as_ptr().cast(), nb);
            }
            if lay.sc16 {
                pack(self.sc.as_mut_ptr().cast(), u0.sc.as_ptr().cast(), u1.sc.as_ptr().cast(), nb * 2);
            }
        }
    }
}

/// `RP` row pairs of a tile (from pair `p0`) against `TP` token pairs over the blocks of 32
/// `b0..b1`, added to the partial sums at `f` (`[(p * TP + t) * 4]`: rows by tokens of pair
/// `p` and token pair `t`). Every sum takes the operations of [`block`] in the same order
/// (the integer sum of a block of 32, or of its halves times their scales, converted and
/// multiplied by the row's and the token's scales with one fused multiply-add, then the
/// offset), so the results are those of the SDOT GEMM bit for bit: an SMMLA makes the same
/// integer sums 32 products at a time, for two rows and two tokens.
#[inline(always)]
unsafe fn mkern<const RP: usize, const TP: usize, const SC16: bool, const MIN: bool>(
    tile: &MTile,
    p0: usize,
    x: Xs,
    b0: usize,
    b1: usize,
    f: *mut f32,
) {
    let n_in = x.n_in;
    let nb = n_in / QBLOCK;
    let zero = vdupq_n_s32(0);
    let (tq, tds, tmn, tsc) = (tile.q.as_ptr(), tile.ds.as_ptr(), tile.mn.as_ptr(), tile.sc.as_ptr());
    let mut fv: [[float32x4_t; TP]; RP] = std::array::from_fn(|p| std::array::from_fn(|t| vld1q_f32(f.add(((p0 + p) * TP + t) * 4))));
    for b in b0..b1 {
        // [half (SC16) or 0][row pair][token pair]
        let mut a = [[[zero; TP]; RP]; 2];
        for h in 0..2 {
            let hs = if SC16 { h } else { 0 };
            for g in 0..2 {
                let i = 4 * b + 2 * h + g;
                let w: [int8x16_t; RP] = std::array::from_fn(|p| vld1q_s8(tq.add((i * MRP + p0 + p) * 16)));
                let xv: [int8x16_t; TP] = std::array::from_fn(|t| vld1q_s8(x.q.add(t * 2 * n_in + 16 * i)));
                for p in 0..RP {
                    for t in 0..TP {
                        a[hs][p][t] = smmla(a[hs][p][t], w[p], xv[t]);
                    }
                }
            }
        }
        let xs: [float32x4_t; TP] = std::array::from_fn(|t| vld1q_f32(x.s.add((t * nb + b) * 4)));
        for p in 0..RP {
            let ds = vld1q_f32(tds.add((b * MRP + p0 + p) * 4));
            for t in 0..TP {
                let sum = if SC16 {
                    let s0 = vld1q_s32(tsc.add((2 * b * MRP + p0 + p) * 4));
                    let s1 = vld1q_s32(tsc.add(((2 * b + 1) * MRP + p0 + p) * 4));
                    vmlaq_s32(vmulq_s32(a[0][p][t], s0), a[1][p][t], s1)
                } else {
                    a[0][p][t]
                };
                let mut v = vfmaq_f32(fv[p][t], vcvtq_f32_s32(sum), vmulq_f32(ds, xs[t]));
                if MIN {
                    let mn = vld1q_f32(tmn.add((b * MRP + p0 + p) * 4));
                    v = vfmsq_f32(v, mn, vld1q_f32(x.f.add((t * nb + b) * 4)));
                }
                fv[p][t] = v;
            }
        }
    }
    for p in 0..RP {
        for t in 0..TP {
            vst1q_f32(f.add(((p0 + p) * TP + t) * 4), fv[p][t]);
        }
    }
}

/// One token pair against eight rows, with two or three activation planes.
/// Reuse each row pair's weights for all the planes before advancing so the
/// two half-block sums of a per-16 format stay in registers. Combine them
/// in the same order as [`block`].
unsafe fn mkern_planes<const PL: usize, const SC16: bool, const MIN: bool>(tile: &MTile, x: Xs, b0: usize, b1: usize, f: *mut f32) {
    let zero = vdupq_n_s32(0);
    let mut out: [_; MRP] = std::array::from_fn(|p| vld1q_f32(f.add(p * 4)));
    for b in b0..b1 {
        let q: [[_; 4]; PL] = std::array::from_fn(|a| std::array::from_fn(|i| vld1q_s8(x.q.add((b * PL + a) * 64 + i * 16))));
        let xs = vld1q_f32(x.s.add(b * 4));
        for (p, y) in out.iter_mut().enumerate() {
            let w: [_; 4] = std::array::from_fn(|i| vld1q_s8(tile.q.as_ptr().add(((4 * b + i) * MRP + p) * 16)));
            let sum = |a: usize| {
                let low = smmla(smmla(zero, w[0], q[a][0]), w[1], q[a][1]);
                let high = smmla(smmla(if SC16 { zero } else { low }, w[2], q[a][2]), w[3], q[a][3]);
                if SC16 {
                    let sc = tile.sc.as_ptr().add((2 * b * MRP + p) * 4);
                    vmlaq_s32(vmulq_s32(low, vld1q_s32(sc)), high, vld1q_s32(sc.add(MRP * 4)))
                } else {
                    high
                }
            };
            let iv = if SC16 {
                vfmaq_n_f32(vcvtq_f32_s32(sum(1)), vcvtq_f32_s32(sum(0)), 254.0)
            } else {
                vcvtq_f32_s32(vmlaq_n_s32(sum(1), sum(0), 254))
            };
            let ds = vld1q_f32(tile.ds.as_ptr().add((b * MRP + p) * 4));
            *y = vfmaq_f32(*y, iv, vmulq_f32(ds, xs));
            if PL == 3 {
                *y = vfmaq_f32(*y, vcvtq_f32_s32(sum(2)), vmulq_f32(ds, vmulq_n_f32(xs, 1.0 / 254.0)));
            }
            if MIN {
                let mn = vld1q_f32(tile.mn.as_ptr().add((b * MRP + p) * 4));
                *y = vfmsq_f32(*y, mn, vld1q_f32(x.f.add(b * 4)));
            }
        }
    }
    for (p, v) in out.into_iter().enumerate() {
        vst1q_f32(f.add(p * 4), v);
    }
}

/// One block `b` of [`kern`] added into `f`: `PL` planes of activations (the first two as one
/// integer sum, `254 q1 + q2`; the third's sum scaled and added after it).
#[inline(always)]
unsafe fn block<const G: usize, const T: usize, const SC16: bool, const MIN: bool, const PL: usize>(
    tiles: &[&Tile; G],
    x: &Xs,
    b: usize,
    f: &mut [[float32x4_t; T]; G],
) {
    let n_in = x.n_in;
    let nb = n_in / QBLOCK;
    let np = PL;
    let zero = vdupq_n_s32(0);
    // [plane][half (SC16) or 0][g][t]
    let mut a = [[[[zero; T]; G]; 2]; 3];
    for h in 0..2 {
        let w: [[int8x16_t; 4]; G] =
            std::array::from_fn(|g| std::array::from_fn(|j| vld1q_s8(tiles[g].q.as_ptr().add(b * 128 + 64 * h + 16 * j))));
        let hs = if SC16 { h } else { 0 };
        for t in 0..T {
            for p in 0..np {
                let xv = vld1q_s8(x.q.add(PL * (t * n_in + 32 * b + 16 * h) + 16 * p));
                for g in 0..G {
                    let mut s = a[p][hs][g][t];
                    s = sdot_lane::<0>(s, w[g][0], xv);
                    s = sdot_lane::<1>(s, w[g][1], xv);
                    s = sdot_lane::<2>(s, w[g][2], xv);
                    s = sdot_lane::<3>(s, w[g][3], xv);
                    a[p][hs][g][t] = s;
                }
            }
        }
    }
    for g in 0..G {
        let ds = vld1q_f32(tiles[g].ds.as_ptr().add(4 * b));
        let (s0, s1) = if SC16 {
            let p = tiles[g].sc.as_ptr().add(8 * b);
            (vld1q_s32(p), vld1q_s32(p.add(4)))
        } else {
            (zero, zero)
        };
        let mn = if MIN {
            vld1q_f32(tiles[g].mn.as_ptr().add(4 * b))
        } else {
            vdupq_n_f32(0.0)
        };
        for t in 0..T {
            let sum = |p: usize| {
                if SC16 {
                    vmlaq_s32(vmulq_s32(a[p][0][g][t], s0), a[p][1][g][t], s1)
                } else {
                    a[p][0][g][t]
                }
            };
            let iv = if PL == 1 {
                vcvtq_f32_s32(sum(0))
            } else if SC16 {
                vfmaq_n_f32(vcvtq_f32_s32(sum(1)), vcvtq_f32_s32(sum(0)), 254.0)
            } else {
                vcvtq_f32_s32(vmlaq_n_s32(a[1][0][g][t], a[0][0][g][t], 254))
            };
            let xs = *x.s.add(t * nb + b);
            let mut v = vfmaq_f32(f[g][t], iv, vmulq_n_f32(ds, xs));
            if PL == 3 {
                v = vfmaq_f32(v, vcvtq_f32_s32(sum(2)), vmulq_n_f32(ds, xs * (1.0 / 254.0)));
            }
            if MIN {
                v = vfmsq_f32(v, mn, vdupq_n_f32(*x.f.add(t * nb + b)));
            }
            f[g][t] = v;
        }
    }
}

/// `G` tiles (4 rows each) against `T` tokens over all of `n_in`: `out[g][t]` = 4 rows. `PL`:
/// the activations' planes (see [`I8Act`]).
#[inline(always)]
unsafe fn kern<const G: usize, const T: usize, const SC16: bool, const MIN: bool, const PL: usize>(
    tiles: [&Tile; G],
    x: Xs,
) -> [[float32x4_t; T]; G] {
    let nb = x.n_in / QBLOCK;
    let mut f = [[vdupq_n_f32(0.0); T]; G];
    for b in 0..nb {
        block::<G, T, SC16, MIN, PL>(&tiles, &x, b, &mut f);
    }
    f
}

/// `G` tiles (4 rows each) against `T` tokens over the blocks of 32 `b0..b1` only, added to the
/// partial sums at `f[g]` (`T` vectors of 4 rows). A row's sum over all blocks, taken in order
/// from zero through any split into ranges, is the same chain of f32 operations as [`kern`]'s.
#[inline(always)]
unsafe fn kern_range<const G: usize, const T: usize, const SC16: bool, const MIN: bool, const PL: usize>(
    tiles: [&Tile; G],
    x: Xs,
    b0: usize,
    b1: usize,
    f: [*mut f32; G],
) {
    let mut v: [[float32x4_t; T]; G] = std::array::from_fn(|g| std::array::from_fn(|t| vld1q_f32(f[g].add(4 * t))));
    for b in b0..b1 {
        block::<G, T, SC16, MIN, PL>(&tiles, &x, b, &mut v);
    }
    for g in 0..G {
        for (t, s) in v[g].iter().enumerate() {
            vst1q_f32(f[g].add(4 * t), *s);
        }
    }
}

/// Row tiles (of 4) per micro-kernel call: one (two measured no faster, three spill).
const G: usize = 1;

/// Cache blocking of the GEMM (none of it changes a result): columns per block
/// (`OXINFER_I8_KB`, a multiple of 32; 0: whole rows, no blocking) and rows per group
/// (`OXINFER_I8_ROWS`, a multiple of 4).
///
/// Without blocking, each tile of 4 rows passes over every token of the job, so every 4 rows
/// read the job's activations again (`tokens * n_in` bytes: megabytes), one byte per four
/// multiply-adds. That is free where they stay in a large shared L2 (Apple Silicon, which keeps
/// that path) and bound by L3 or memory where a core has 0.5-2 MiB of L2 (Cortex-X925 / A725).
/// Blocked, a group of rows is unpacked once and the columns go in blocks: the group's weights
/// of one column block stay in L1 (32 rows x 512 columns: 16 KiB) while the tokens' activations
/// of that block (256 tokens x 512: 128 KiB, in L2) pass once.
///
/// Then the rows per pool job of a prefill matmul on this GEMM (`OXINFER_I8_JOB_ROWS`, a
/// multiple of 4; 0: the driver's blocks, which are sized by weight bytes for the decode
/// kernels, 128 KiB at least: ~100 rows of a 2048-wide Q4_K matrix, 20 jobs for the whole
/// matrix). A job is one row group here, so that cores of unequal speed share a matrix in
/// small pieces: jobs are claimed one at a time, and one taken by a slow core near the end is
/// what the whole matmul waits for. Whether an SDOT kernel call takes two tiles
/// (`OXINFER_I8_PAIR`). Whether the GEMM is the SMMLA one where the
/// CPU has i8mm (`OXINFER_I8_MMLA`), and its row pairs and token pairs per single-plane call
/// (`OXINFER_I8_MMLA_RP`: 2 or 4, `OXINFER_I8_MMLA_TP`: 1 to 4).
///
/// These are the defaults on Linux, where they were measured (Cortex-X925 / A725). Elsewhere
/// (Apple's cores, Android, Windows) the whole-row SDOT GEMM stays: on Apple's cores SMMLA
/// issues at half SDOT's rate for twice the products, and nothing of this was measured there.
#[allow(clippy::type_complexity)]
pub(crate) fn tuning() -> (usize, usize, usize, bool, bool, usize, usize) {
    static V: std::sync::OnceLock<(usize, usize, usize, bool, bool, usize, usize)> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let e = |k: &str, d: usize, q: usize| {
            let v: usize = std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
            v / q * q
        };
        // Measured on a DGX Spark (20 threads, 256 tokens, Q4_K, TOP/s): 5120 x 17408 at 3.9 with
        // 512 columns and 32-row jobs, 3.6 with 1024 columns, 2.6 with 16-row jobs (a group's
        // activations pass once per group); the 2048-wide shapes within the noise of each other.
        let (kb, job, pair) = if cfg!(any(target_os = "linux", target_os = "fullrust")) {
            (512, 32, 1)
        } else {
            (0, 0, 0)
        };
        (
            e("OXINFER_I8_KB", kb, QBLOCK),
            e("OXINFER_I8_ROWS", 32, 4).max(4),
            e("OXINFER_I8_JOB_ROWS", job, 4),
            e("OXINFER_I8_PAIR", pair, 1) != 0,
            e("OXINFER_I8_MMLA", pair, 1) != 0,
            if e("OXINFER_I8_MMLA_RP", 4, 1) == 2 { 2 } else { 4 },
            e("OXINFER_I8_MMLA_TP", 2, 1).clamp(1, MTP),
        )
    })
}

/// Rows per pool job and whether to split the last wave for balance.
/// None keeps the driver's blocks (see [`tuning`]).
pub(crate) fn job_rows(tokens: usize, threads: usize) -> Option<(usize, bool)> {
    static AUTO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let (_, group, rows, ..) = tuning();
    // The mixed Cortex-X925/A725 pool balances a short pass better
    // with three SMMLA tiles per job. For longer passes, sharing the
    // activation reads across four tiles pays for the larger jobs.
    // Narrow only the job, leaving kernel blocking and sums unchanged.
    if cfg!(target_os = "linux")
        && rows == 32
        && group == 32
        && threads >= 16
        && (16..=128).contains(&tokens)
        && mmla()
        && *AUTO.get_or_init(|| std::env::var_os("OXINFER_I8_JOB_ROWS").is_none() && std::env::var_os("OXINFER_I8_ROWS").is_none())
    {
        return Some((24, true));
    }
    (rows > 0).then_some((rows, false))
}

/// Tokens per micro-kernel call: 4 with one activation plane, 2 with two or three (more spill,
/// and the per-16 scale formats spill earlier: Q6_K at 4 tokens with two planes ran at 0.65x).
fn tokens_per_call(np: usize) -> usize {
    if np > 1 { 2 } else { 4 }
}

/// Per-thread unpacking buffers.
struct Scratch {
    tiles: [Tile; G],
    rows: [URow; 4],
    /// The blocked GEMM's row group, unpacked, and its partial sums `[tile][token group][4][4]`.
    group: Vec<Tile>,
    acc: Vec<f32>,
    /// The SMMLA GEMM's row group.
    mgroup: Vec<MTile>,
}

// Already `const`; clippy misreads the emulated-TLS expansion on Android.
#[allow(clippy::missing_const_for_thread_local)]
mod scratch {
    use std::cell::RefCell;
    thread_local! {
        pub(super) static SCRATCH: RefCell<super::Scratch> = const {
            RefCell::new(super::Scratch {
                tiles: [const { super::Tile::new() }; super::G],
                rows: [const { super::URow::new() }; 4],
                group: Vec::new(),
                acc: Vec::new(),
                mgroup: Vec::new(),
            })
        };
    }
}

/// `y[c * n_out + r]` for tokens `c0..c1` and rows `r0..r1` (`r0` a multiple of 4) of `m`, which
/// must have an [`QMat::i8_layout`].
pub(crate) unsafe fn gemm_rows<M: QMat + ?Sized>(m: &M, xa: &I8Act, c0: usize, c1: usize, r0: usize, r1: usize, y: *mut f32) {
    let (kb, rg, _, pair, _, rp, tp) = tuning();
    if xa.pairs {
        gemm_rows_mmla(m, xa, c0, c1, r0, r1, y, kb, rg, rp, tp)
    } else if kb == 0 {
        gemm_rows_whole(m, xa, c0, c1, r0, r1, y)
    } else {
        gemm_rows_blocked(m, xa, c0, c1, r0, r1, y, kb, rg, pair)
    }
}

/// [`gemm_rows`] by column blocks of `kb` inputs and groups of `rg` rows, with two tiles per
/// kernel call if `pair` (see [`tuning`]).
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_rows_blocked<M: QMat + ?Sized>(
    m: &M,
    xa: &I8Act,
    c0: usize,
    c1: usize,
    r0: usize,
    r1: usize,
    y: *mut f32,
    kb: usize,
    rg: usize,
    pair: bool,
) {
    let lay = m.i8_layout().expect("no int8 GEMM layout");
    let (n_in, n_out) = (m.n_in(), m.n_out());
    debug_assert!(xa.n_in == n_in && c1 <= xa.t);
    if c0 >= c1 || r0 >= r1 {
        return;
    }
    let nb = n_in / QBLOCK;
    let kbb = (kb / QBLOCK).max(1);
    let tmax = tokens_per_call(xa.np);
    let ntg = (c1 - c0).div_ceil(tmax);
    // Two tiles per call, 8 chains of SDOTs instead of 4, where their sums fit the registers
    // (one activation plane, one integer sum per block of 32): +10% on a Cortex-X925, +4% on
    // an A725 (Q4_K, Q8_0); with a sum per 16 inputs (Q6_K, Q3_K) it spills, at 0.65x.
    let pair = pair && xa.np == 1 && !lay.sc16;
    scratch::SCRATCH.with(|sc| {
        let mut sc = sc.borrow_mut();
        let Scratch { rows, group, acc, .. } = &mut *sc;
        let nt_max = rg.div_ceil(4);
        if group.len() < nt_max {
            group.resize_with(nt_max, Tile::new);
        }
        let mut r = r0;
        while r < r1 {
            let nt = (r1 - r).div_ceil(4).min(nt_max);
            for (i, tile) in group.iter_mut().enumerate().take(nt) {
                tile.fill(m, lay, r + 4 * i, rows);
            }
            acc.clear();
            acc.resize(nt * ntg * 16, 0.0);
            let ap = acc.as_mut_ptr();
            let mut b0 = 0;
            while b0 < nb {
                let b1 = (b0 + kbb).min(nb);
                for tg in 0..ntg {
                    let c = c0 + tg * tmax;
                    let tc = (c1 - c).min(tmax);
                    let x = xa.at(c);
                    let fp = |i: usize| ap.add((i * ntg + tg) * 16);
                    macro_rules! go {
                        ($G:literal, $T:literal, $tiles:expr, $f:expr) => {
                            match (lay.sc16, lay.min32, xa.np) {
                                (false, false, 1) => kern_range::<$G, $T, false, false, 1>($tiles, x, b0, b1, $f),
                                (false, true, 1) => kern_range::<$G, $T, false, true, 1>($tiles, x, b0, b1, $f),
                                (true, false, 1) => kern_range::<$G, $T, true, false, 1>($tiles, x, b0, b1, $f),
                                (true, true, 1) => kern_range::<$G, $T, true, true, 1>($tiles, x, b0, b1, $f),
                                (false, false, 2) => kern_range::<$G, $T, false, false, 2>($tiles, x, b0, b1, $f),
                                (false, true, 2) => kern_range::<$G, $T, false, true, 2>($tiles, x, b0, b1, $f),
                                (true, false, 2) => kern_range::<$G, $T, true, false, 2>($tiles, x, b0, b1, $f),
                                (true, true, 2) => kern_range::<$G, $T, true, true, 2>($tiles, x, b0, b1, $f),
                                (false, false, _) => kern_range::<$G, $T, false, false, 3>($tiles, x, b0, b1, $f),
                                (false, true, _) => kern_range::<$G, $T, false, true, 3>($tiles, x, b0, b1, $f),
                                (true, false, _) => kern_range::<$G, $T, true, false, 3>($tiles, x, b0, b1, $f),
                                (true, true, _) => kern_range::<$G, $T, true, true, 3>($tiles, x, b0, b1, $f),
                            }
                        };
                    }
                    let mut i = 0;
                    while pair && tc == 4 && i + 2 <= nt {
                        go!(2, 4, [&group[i], &group[i + 1]], [fp(i), fp(i + 1)]);
                        i += 2;
                    }
                    while i < nt {
                        let (tiles, f) = ([&group[i]], [fp(i)]);
                        match tc {
                            1 => go!(1, 1, tiles, f),
                            2 => go!(1, 2, tiles, f),
                            3 => go!(1, 3, tiles, f),
                            4 => go!(1, 4, tiles, f),
                            _ => unreachable!(),
                        }
                        i += 1;
                    }
                }
                b0 = b1;
            }
            for tg in 0..ntg {
                let c = c0 + tg * tmax;
                for t in 0..(c1 - c).min(tmax) {
                    let o = y.add((c + t) * n_out + r);
                    for i in 0..nt {
                        let a = acc.as_ptr().add((i * ntg + tg) * 16 + 4 * t);
                        if r + 4 * i + 4 <= r1 {
                            vst1q_f32(o.add(4 * i), vld1q_f32(a));
                        } else {
                            for j in 0..r1 - (r + 4 * i) {
                                *o.add(4 * i + j) = *a.add(j);
                            }
                        }
                    }
                }
            }
            r += 4 * nt;
        }
    });
}

/// [`gemm_rows`] on SMMLA (activations in the pair layout), by column blocks of `kb` inputs
/// (0: whole rows) and groups of `rg` rows: tiles of 8 rows, `rp` row pairs and up to `tp`
/// token pairs per single-plane call. With two or three planes the tile uses all four row
/// pairs and one token pair. A pair that straddles `c0` or `c1` is computed whole and its
/// outside token dropped.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_rows_mmla<M: QMat + ?Sized>(
    m: &M,
    xa: &I8Act,
    c0: usize,
    c1: usize,
    r0: usize,
    r1: usize,
    y: *mut f32,
    kb: usize,
    rg: usize,
    rp: usize,
    tp: usize,
) {
    let lay = m.i8_layout().expect("no int8 GEMM layout");
    let (n_in, n_out) = (m.n_in(), m.n_out());
    debug_assert!(xa.n_in == n_in && c1 <= xa.t && xa.pairs);
    if c0 >= c1 || r0 >= r1 {
        return;
    }
    let nb = n_in / QBLOCK;
    let kbb = if kb == 0 { nb } else { (kb / QBLOCK).max(1) };
    let tp = if xa.np > 1 { 1 } else { tp };
    let (p0, p1) = (c0 / 2, c1.div_ceil(2));
    let ntg = (p1 - p0).div_ceil(tp);
    // Each call packs only its live token pairs. Reserve tp pairs per group
    // and read the last group's tightly packed rows with its own stride.
    let av = MRP * tp * 4;
    scratch::SCRATCH.with(|sc| {
        let mut sc = sc.borrow_mut();
        let Scratch { rows, mgroup, acc, .. } = &mut *sc;
        let nt_max = rg.div_ceil(2 * MRP);
        if mgroup.len() < nt_max {
            mgroup.resize_with(nt_max, MTile::new);
        }
        let mut r = r0;
        while r < r1 {
            let nt = (r1 - r).div_ceil(2 * MRP).min(nt_max);
            for (i, tile) in mgroup.iter_mut().enumerate().take(nt) {
                tile.fill(m, lay, r + 2 * MRP * i, r1, rows);
            }
            acc.clear();
            acc.resize(nt * ntg * av, 0.0);
            let ap = acc.as_mut_ptr();
            let mut b0 = 0;
            while b0 < nb {
                let b1 = (b0 + kbb).min(nb);
                for tg in 0..ntg {
                    let pa = p0 + tg * tp;
                    let tc = (p1 - pa).min(tp);
                    let x = xa.pair_at(pa);
                    for (i, tile) in mgroup.iter().enumerate().take(nt) {
                        let f = ap.add((i * ntg + tg) * av);
                        if xa.np > 1 {
                            macro_rules! planes {
                                ($np:literal) => {
                                    match (lay.sc16, lay.min32) {
                                        (false, false) => mkern_planes::<$np, false, false>(tile, x, b0, b1, f),
                                        (false, true) => mkern_planes::<$np, false, true>(tile, x, b0, b1, f),
                                        (true, false) => mkern_planes::<$np, true, false>(tile, x, b0, b1, f),
                                        (true, true) => mkern_planes::<$np, true, true>(tile, x, b0, b1, f),
                                    }
                                };
                            }
                            if xa.np == 2 {
                                planes!(2);
                            } else {
                                planes!(3);
                            }
                            continue;
                        }
                        macro_rules! go {
                            ($RP:literal, $TP:literal, $q:expr) => {
                                match (lay.sc16, lay.min32) {
                                    (false, false) => mkern::<$RP, $TP, false, false>(tile, $q, x, b0, b1, f),
                                    (false, true) => mkern::<$RP, $TP, false, true>(tile, $q, x, b0, b1, f),
                                    (true, false) => mkern::<$RP, $TP, true, false>(tile, $q, x, b0, b1, f),
                                    (true, true) => mkern::<$RP, $TP, true, true>(tile, $q, x, b0, b1, f),
                                }
                            };
                        }
                        macro_rules! tokens {
                            ($RP:literal, $q:expr) => {
                                match tc {
                                    1 => go!($RP, 1, $q),
                                    2 => go!($RP, 2, $q),
                                    3 => go!($RP, 3, $q),
                                    4 => go!($RP, 4, $q),
                                    _ => unreachable!(),
                                }
                            };
                        }
                        // Row pairs past `r1` are zeros: skipped.
                        let live = (r1 - (r + 2 * MRP * i)).div_ceil(2).min(MRP);
                        if rp == 4 && live > 2 {
                            tokens!(4, 0);
                        } else {
                            tokens!(2, 0);
                            if live > 2 {
                                tokens!(2, 2);
                            }
                        }
                    }
                }
                b0 = b1;
            }
            for tg in 0..ntg {
                let pa = p0 + tg * tp;
                let stride = (p1 - pa).min(tp);
                for t in 0..stride {
                    for i in 0..nt {
                        let row = r + 2 * MRP * i;
                        let c = 2 * (pa + t);
                        if row + 2 * MRP <= r1 {
                            // An SMMLA result is [r0c0,r0c1,r1c0,r1c1].
                            // Unzip two pairs for four contiguous output rows.
                            let a = acc.as_ptr().add((i * ntg + tg) * av + 4 * t);
                            for p in (0..MRP).step_by(2) {
                                let x = vld1q_f32(a.add(4 * p * stride));
                                let z = vld1q_f32(a.add(4 * (p + 1) * stride));
                                if c >= c0 {
                                    vst1q_f32(y.add(c * n_out + row + 2 * p), vuzp1q_f32(x, z));
                                }
                                if c + 1 < c1 {
                                    vst1q_f32(y.add((c + 1) * n_out + row + 2 * p), vuzp2q_f32(x, z));
                                }
                            }
                            continue;
                        }
                        for p in 0..MRP {
                            let a = acc.as_ptr().add((i * ntg + tg) * av + (p * stride + t) * 4);
                            for j in 0..4 {
                                let (row, c) = (r + 2 * MRP * i + 2 * p + j / 2, 2 * (pa + t) + j % 2);
                                if row < r1 && c >= c0 && c < c1 {
                                    *y.add(c * n_out + row) = *a.add(j);
                                }
                            }
                        }
                    }
                }
            }
            r += 2 * MRP * nt;
        }
    });
}

/// [`gemm_rows`] with each tile of 4 rows over every token in turn (whole rows, no blocking).
unsafe fn gemm_rows_whole<M: QMat + ?Sized>(m: &M, xa: &I8Act, c0: usize, c1: usize, r0: usize, r1: usize, y: *mut f32) {
    let lay = m.i8_layout().expect("no int8 GEMM layout");
    let n_in = m.n_in();
    let n_out = m.n_out();
    debug_assert!(xa.n_in == n_in && c1 <= xa.t);
    if c0 >= c1 {
        return;
    }
    scratch::SCRATCH.with(|sc| {
        let mut sc = sc.borrow_mut();
        let Scratch { tiles: tl, rows, .. } = &mut *sc;
        let tmax = tokens_per_call(xa.np);
        let mut r = r0;
        while r < r1 {
            let groups = (r1 - r).div_ceil(4).min(G);
            for (g, tile) in tl.iter_mut().enumerate().take(groups) {
                tile.fill(m, lay, r + 4 * g, rows);
            }
            let mut c = c0;
            while c < c1 {
                let tc = (c1 - c).min(tmax);
                let x = xa.at(c);
                let store = |g: usize, t: usize, v: float32x4_t| {
                    let rr = r + 4 * g;
                    let o = y.add((c + t) * n_out + rr);
                    if rr + 4 <= r1 {
                        vst1q_f32(o, v);
                    } else {
                        let a: [f32; 4] = std::mem::transmute(v);
                        for (i, av) in a.iter().enumerate().take(r1.saturating_sub(rr)) {
                            *o.add(i) = *av;
                        }
                    }
                };
                macro_rules! go {
                    ($G:literal, $T:literal) => {{
                        let tiles: [&Tile; $G] = std::array::from_fn(|g| &tl[g]);
                        let f = match (lay.sc16, lay.min32, xa.np) {
                            (false, false, 1) => kern::<$G, $T, false, false, 1>(tiles, x),
                            (false, true, 1) => kern::<$G, $T, false, true, 1>(tiles, x),
                            (true, false, 1) => kern::<$G, $T, true, false, 1>(tiles, x),
                            (true, true, 1) => kern::<$G, $T, true, true, 1>(tiles, x),
                            (false, false, 2) => kern::<$G, $T, false, false, 2>(tiles, x),
                            (false, true, 2) => kern::<$G, $T, false, true, 2>(tiles, x),
                            (true, false, 2) => kern::<$G, $T, true, false, 2>(tiles, x),
                            (true, true, 2) => kern::<$G, $T, true, true, 2>(tiles, x),
                            (false, false, _) => kern::<$G, $T, false, false, 3>(tiles, x),
                            (false, true, _) => kern::<$G, $T, false, true, 3>(tiles, x),
                            (true, false, _) => kern::<$G, $T, true, false, 3>(tiles, x),
                            (true, true, _) => kern::<$G, $T, true, true, 3>(tiles, x),
                        };
                        for (g, fg) in f.iter().enumerate() {
                            for (t, v) in fg.iter().enumerate() {
                                store(g, t, *v);
                            }
                        }
                    }};
                }
                match (groups, tc) {
                    (1, 1) => go!(1, 1),
                    (1, 2) => go!(1, 2),
                    (1, 3) => go!(1, 3),
                    (1, 4) => go!(1, 4),
                    _ => unreachable!(),
                }
                c += tc;
            }
            r += 4 * groups;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml::{GgmlType, GgufMatrix, random_blocks};

    #[test]
    fn reused_odd_pair_has_zero_padding() {
        crate::pool::init(4);
        let _scope = crate::kernels::ScratchScope::open();
        let (t, n_in) = (128, 2048);
        let mut x = vec![0.25; t * n_in];
        for planes in 1..=3 {
            x[(t - 1) * n_in..].fill(0.25);
            drop(I8Act::with_layout(&x, t, n_in, planes, true));
            let got = I8Act::with_layout(&x[..(t - 1) * n_in], t - 1, n_in, planes, true);
            x[(t - 1) * n_in..].fill(0.);
            let want = I8Act::with_layout(&x, t, n_in, planes, true);
            assert_eq!(got.q, want.q);
            assert_eq!(got.s, want.s);
            assert_eq!(got.f, want.f);
        }
    }

    /// Repeated source rows and odd final pairs must give the same
    /// bytes, scales and sums as gathering floats before quantization.
    #[test]
    fn gathered_activations_match_float_gather() {
        crate::pool::init(4);
        let map = [3, 0, 2, 1, 0, 2, 3, 3, 1];
        for n_in in [32, 96, 128, 256, 416, 2048] {
            let x: Vec<f32> = (0..4 * n_in).map(|i| ((i * 7919) % 2001) as f32 / 1000.0 - 1.0).collect();
            for np in 1..=3 {
                let packed = I8Act::with_layout(&x, 4, n_in, np, false);
                for n in [8, 9] {
                    let map = &map[..n];
                    let input = crate::kernels::GroupedInput::routed(&x, n_in, map);
                    for pairs in [false, true] {
                        let got = packed.gathered(map, pairs);
                        let want = I8Act::with_layout(input.gathered(), n, n_in, np, pairs);
                        assert_eq!(got.q, want.q);
                        assert_eq!(got.s, want.s);
                        assert_eq!(got.f, want.f);
                    }
                }
            }
        }
    }

    /// The GEMM over row and token counts that leave partial tiles: with one plane against the
    /// one-token decode kernels (same int8 activations; only the f32 summation order differs),
    /// with two and three against the dequantized weights times the f32 activations.
    fn check<M: QMat>(m: &M, name: &str) {
        m.i8_layout().expect("layout");
        let (n_out, n_in, t) = (m.n_out(), m.n_in(), 11);
        let x: Vec<f32> = (0..t * n_in)
            .map(|i| (((i * 7919) % 2001) as f32 / 1000.0 - 1.0) * if i % 61 == 0 { 9.0 } else { 1.0 })
            .collect();
        // (The per-32 form only: the decode kernels then round the activations as the GEMM does.)
        let xa = crate::quant::quantize_act_with(&x, t, n_in, true, false);
        let mut dec = vec![0f32; t * n_out];
        for c in 0..t {
            unsafe { m.rows_t1(&xa, c, dec.as_mut_ptr().add(c * n_out), 0, n_out) };
        }
        let mut w = vec![0f32; n_out * n_in];
        m.dequantize_rows(0, n_out, &mut w);
        let exact: Vec<f32> = (0..t * n_out)
            .map(|i| {
                let (c, r) = (i / n_out, i % n_out);
                (0..n_in).map(|k| w[r * n_in + k] as f64 * x[c * n_in + k] as f64).sum::<f64>() as f32
            })
            .collect();
        for (np, want, tol) in [(1, &dec, 2e-5), (2, &exact, 1e-4), (3, &exact, 3e-6)] {
            let ga = I8Act::with_layout(&x, t, n_in, np, false);
            let mut got = vec![f32::NAN; t * n_out];
            // Rows 0..8 for tokens 0..5 then 5..11, the other rows in one call (row starts are
            // multiples of 4).
            unsafe {
                gemm_rows_whole(m, &ga, 0, 5, 0, 8, got.as_mut_ptr());
                gemm_rows_whole(m, &ga, 5, t, 0, 8, got.as_mut_ptr());
                gemm_rows_whole(m, &ga, 0, t, 8, n_out, got.as_mut_ptr());
            }
            // The SMMLA GEMM gives the SDOT GEMM's bits, whatever its blocks and tiles and
            // through token ranges that cut pairs.
            if crate::kernels::cpu_has_i8mm() {
                let gp = I8Act::with_layout(&x, t, n_in, np, true);
                for (kb, rg, rp, tp) in [(0, 8, 4, 2), (32, 8, 2, 1), (96, 16, 4, 4), (1024, 32, 2, 3), (64, 24, 4, 3)] {
                    let mut mm = vec![f32::NAN; t * n_out];
                    unsafe {
                        gemm_rows_mmla(m, &gp, 0, 5, 0, 8, mm.as_mut_ptr(), kb, rg, rp, tp);
                        gemm_rows_mmla(m, &gp, 5, t, 0, 8, mm.as_mut_ptr(), kb, rg, rp, tp);
                        gemm_rows_mmla(m, &gp, 0, 3, 8, n_out, mm.as_mut_ptr(), kb, rg, rp, tp);
                        gemm_rows_mmla(m, &gp, 3, t, 8, n_out, mm.as_mut_ptr(), kb, rg, rp, tp);
                    }
                    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&mm), bits(&got), "{name} SMMLA planes={np} kb={kb} rg={rg} rp={rp} tp={tp}");
                }
            }
            // Column blocks and row groups do not change a bit.
            for (kb, rg, pair) in [(32, 4, false), (96, 8, true), (1024, 32, true), (64, 12, true)] {
                let mut blocked = vec![f32::NAN; t * n_out];
                let mut whole = vec![f32::NAN; t * n_out];
                unsafe {
                    gemm_rows_blocked(m, &ga, 0, 5, 0, 8, blocked.as_mut_ptr(), kb, rg, pair);
                    gemm_rows_blocked(m, &ga, 5, t, 0, 8, blocked.as_mut_ptr(), kb, rg, pair);
                    gemm_rows_blocked(m, &ga, 0, t, 8, n_out, blocked.as_mut_ptr(), kb, rg, pair);
                    gemm_rows_whole(m, &ga, 0, t, 0, n_out, whole.as_mut_ptr());
                }
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&blocked), bits(&whole), "{name} planes={np} kb={kb} rg={rg} pair={pair}");
            }
            let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
            for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= tol * scale,
                    "{name} planes={np} [{}, {}]: {a} vs {b} (scale {scale})",
                    i / n_out,
                    i % n_out
                );
            }
        }
    }

    /// The planes are those of every CPU's int8 GEMM (`kernels::i8_planes_ref`).
    #[test]
    fn planes_match_the_scalar_form() {
        let (t, n_in) = (5, 96);
        let mut x: Vec<f32> = (0..t * n_in)
            .map(|i| (((i * 7919) % 2001) as f32 / 1000.0 - 1.0) * if i % 61 == 0 { 9.0 } else { 1.0 })
            .collect();
        x[..32].copy_from_slice(&std::array::from_fn::<f32, 32, _>(|i| (i as f32 - 16.0) / 2.0));
        x[32..64].fill(0.0);
        for np in 1..=crate::kernels::I8_MAX_PLANES {
            let got = I8Act::with_layout(&x, t, n_in, np, false);
            for c in 0..t {
                for b in 0..n_in / 32 {
                    let want = crate::kernels::i8_planes_ref(x[c * n_in + 32 * b..][..32].try_into().unwrap(), np);
                    for (p, (_, q)) in want.iter().enumerate() {
                        for (i, &q) in q.iter().enumerate() {
                            let at = np * (c * n_in + 32 * b + 16 * (i / 16)) + 16 * p + i % 16;
                            assert_eq!(got.q[at], q, "{np} planes: plane {p} token {c} input {}", 32 * b + i);
                        }
                    }
                    let s = if np > 1 { want[1].0 } else { want[0].0 };
                    assert_eq!(got.s[c * (n_in / 32) + b], s);
                }
            }
        }
    }

    /// Finish an incomplete vector of per-block scales and mins, with
    /// both a partial row tile and a token range that cuts a pair.
    #[test]
    fn short_rows_match_decode_kernels() {
        for (kind, n_in) in [(GgmlType::Q8_0, 96), (GgmlType::Q4_1, 224)] {
            let n_out = 15;
            let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut 89);
            let m = GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap();
            check(&m, kind.name());
        }
    }

    #[test]
    fn gguf_matches_decode_kernels() {
        let (n_out, n_in) = (15, 512);
        let mut n = 0;
        for kind in GgmlType::ALL {
            let mut seed = 3u64;
            let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
            let m = GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap();
            if m.i8_layout().is_some() {
                check(&m, kind.name());
                n += 1;
            }
        }
        assert_eq!(n, 22, "formats");
    }

    /// Direct four-row packing must match the single-row path bit for bit.
    /// Include the second pair group and ranges that end inside a group.
    #[test]
    fn direct_tiles_match_row_unpacking() {
        crate::pool::init(2);
        let (n_out, n_in) = (12, 5 * 256);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        use GgmlType::*;
        for kind in [Q4_K, Q5_K, Q6_K, Q3_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS] {
            // An extra leading row makes the same data unaligned to the
            // four-row packers, forcing the generic single-row path.
            let bytes = random_blocks(kind, (n_out + 1) * n_in / kind.block_size(), &mut 17);
            let shifted = GgufMatrix::from_bytes(kind, &bytes, n_out + 1, n_in).unwrap();
            let plain = GgufMatrix::from_bytes(kind, &bytes[kind.row_bytes(n_in)..], n_out, n_in).unwrap();
            let x4 = crate::ggml::can_interleave(kind, n_out, n_in).then(|| plain.to_interleaved().unwrap());
            let lay = plain.i8_layout().unwrap();
            for (r, end) in [(0, 8), (4, 10), (8, 12)] {
                let pack = |m: &GgufMatrix, r: usize, end: usize| {
                    let mut rows = std::array::from_fn(|_| URow::new());
                    let mut tile = Tile::new();
                    let mut pairs = MTile::new();
                    unsafe {
                        tile.fill(m, lay, r, &mut rows);
                        pairs.fill(m, lay, r, end, &mut rows);
                    }
                    (
                        (tile.q, bits(&tile.ds), bits(&tile.mn), tile.sc),
                        (pairs.q, bits(&pairs.ds), bits(&pairs.mn), pairs.sc),
                    )
                };
                let reference = pack(&shifted, r + 1, end + 1);
                assert_eq!(pack(&plain, r, end), reference, "{kind} rows {r}..{end}");
                if let Some(x4) = &x4 {
                    assert_eq!(pack(x4, r, end), reference, "{kind} x4 rows {r}..{end}");
                }
            }
        }
    }

    /// Interleaved matrices (`ggml::repack`) through every GEMM path, tiles filled from the
    /// groups included.
    #[test]
    fn interleaved_gguf_matches_decode_kernels() {
        crate::pool::init(2);
        let (n_out, n_in) = (16, 512);
        for kind in [GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K] {
            let mut seed = 5u64;
            let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
            let m = GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap().to_interleaved().unwrap();
            assert!(m.x4);
            check(&m, kind.name());
        }
    }

    #[test]
    fn oxinfer_formats_match_decode_kernels() {
        let (n_out, n_in) = (13, 256);
        let w: Vec<f32> = (0..n_out * n_in).map(|i| ((i * 104729) % 1999) as f32 / 999.0 - 1.0).collect();
        check(&crate::quant::quantize_f32(&w, n_out, n_in), "Q8");
        let mut q4 = crate::quant::quantize_q4_f32(&w, n_out, n_in);
        check(&q4, "Q4");
        let group = 64;
        let mut v = crate::quant::PageVec::<u16>::zeroed(n_out * n_in / group);
        for (i, o) in v.iter_mut().enumerate() {
            *o = ((((i * 37) % 11) as f32 * 0.01 - 0.05).to_bits() >> 16) as u16;
        }
        q4.offsets = Some(crate::quant::Offsets { v: v.into(), group });
        check(&q4, "Q4 affine");
    }
}
