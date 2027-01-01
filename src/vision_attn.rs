//! Bidirectional attention of the image towers on the CPU, for long inputs: one task per
//! (sequence, head, 2 blocks of 64 queries) streaming blocks of 64 keys with an online softmax
//! ("flash" attention), as [`crate::sd::ops::attention_fast`] does, but with everything laid out
//! along the queries: the scores of a block are `[key, query]`, the `P V` sums `[channel,
//! query]`, so that both products, the softmax (running maxima, exponentials, sums) and the
//! rescaling of the sums run on vectors of 16 queries (AVX-512), every product a broadcast key
//! or value element times such a vector, and nothing is transposed or stored one value at a time
//! (the f32 GEMM's micro-kernel, which `sd::ops` uses, stores its `[token, row]` outputs one by
//! one: 256 stores for 1024 multiply-adds at these 64-deep products). x86-64 with AVX-512, and
//! aarch64 (`arm`: the same operations on 4-wide NEON registers, so the same bits); on SAM's
//! 16384-token grid, 12 heads, it took 0.24 to 0.27 s with the position terms where
//! `attention_fast` took 0.44 to 0.50 s and `attention` 0.60 to 0.67 s without them. The softmax
//! is written with intrinsics too (`x86::softmax_block`): left to the compiler it took more time
//! than both products.
//!
//! Optionally with SAM's decomposed relative positions (`q . Rh[qy - ky] + q . Rw[qx - kx]`
//! added to the scaled scores, `crate::unlimited_ocr`). Equal to the plain softmax attention up
//! to rounding: the queries are scaled before the product, the maxima are running ones, and the
//! exponentials are [`exp_fma`] ([`crate::kernels::fast_exp`]'s polynomial with fused
//! multiply-adds and ties to even: relative error about 1e-7).

use crate::kernels::{dot, for_chunks};

/// Query rows per block (a multiple of 16: `NV` AVX-512 vectors).
const QB: usize = 64;
/// AVX-512 vectors per row of a block's queries.
#[cfg(target_arch = "x86_64")]
const NV: usize = QB / 16;
/// Query blocks per task: the keys and values each block of keys brings into the core's caches
/// serve them all (at 47000 tokens a head's keys and values are 24 MB, past the L3 cache; with the
/// AVX-512 softmax, 2, 4 and 8 blocks there took 1.13 to 1.24 s a layer each, 32 threads).
const QG: usize = 2;
/// Keys per block (a multiple of [`RB`]).
const KB: usize = 64;
/// Keys (score products) or channels (`P V`) per register block: `RB x QB` sums, 16 AVX-512
/// registers. (One core, 64-channel heads: 64 x 4 tiles took 0.43 + 0.47 ns a query-key pair
/// for the two products, 32 x 8 tiles 0.51 + 0.54.)
const RB: usize = 4;

/// Whether [`attention`] runs here: on x86-64 with AVX-512 (the products are written for its
/// 16-wide registers) and on aarch64 (NEON, the same operations on 4-wide registers); elsewhere
/// the callers keep their own paths.
pub(crate) fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    return crate::kernels::simd::avx512();
    #[cfg(target_arch = "aarch64")]
    return true;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    return false;
}

#[cfg(target_arch = "aarch64")]
use arm as kern;
#[cfg(target_arch = "x86_64")]
use x86 as kern;

/// Rows of one operand: row `i`, head `h` is `data[i * stride + off + h * dh..][..dh]`.
#[derive(Clone, Copy)]
pub(crate) struct Rows<'a> {
    pub data: &'a [f32],
    pub stride: usize,
    pub off: usize,
}

impl Rows<'_> {
    #[inline(always)]
    fn row(&self, i: usize, h: usize, dh: usize) -> &[f32] {
        &self.data[i * self.stride + self.off + h * dh..i * self.stride + self.off + (h + 1) * dh]
    }
}

/// SAM's relative position tables for a `gh` x `gw` grid: `rel_h` `[2 gh - 1, dh]`, `rel_w`
/// `[2 gw - 1, dh]` (`get_rel_pos`, resampled already).
#[derive(Clone, Copy)]
pub(crate) struct RelPos<'a> {
    pub gh: usize,
    pub gw: usize,
    pub rel_h: &'a [f32],
    pub rel_w: &'a [f32],
}

/// Attention within each of `nseq` sequences of `n` tokens (the rows of sequence `s` are
/// `s * n..(s + 1) * n` of `q`, `k`, `v`), `heads` heads of `dh` (a multiple of 8) channels, scale
/// `dh^-0.5`: `out` is `[nseq * n, heads * dh]`. Only where [`available`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention(q: Rows, k: Rows, v: Rows, nseq: usize, n: usize, heads: usize, dh: usize, rel: Option<RelPos>, out: &mut [f32]) {
    let qg = QG;
    assert!(available(), "attention: needs AVX-512 or NEON");
    assert!(dh.is_multiple_of(RB) && out.len() >= nseq * n * heads * dh, "attention: shapes");
    if let Some(r) = rel {
        assert!(r.gh * r.gw == n && r.rel_h.len() >= (2 * r.gh - 1) * dh && r.rel_w.len() >= (2 * r.gw - 1) * dh);
    }
    let _t = crate::sd::ops::timing::start(crate::sd::ops::timing::ATTN);
    let d = heads * dh;
    let scale = 1.0 / (dh as f32).sqrt();
    let nkb = n.div_ceil(KB);
    // Keys and values per (sequence, head), row-major `[key][dh]` (zero past `n`).
    let mut kp = vec![0f32; nseq * heads * nkb * KB * dh];
    for_chunks(&mut kp, nkb * KB * dh, true, |sh, kh| {
        let (s, h) = (sh / heads, sh % heads);
        for j in 0..n {
            kh[j * dh..(j + 1) * dh].copy_from_slice(k.row(s * n + j, h, dh));
        }
    });
    let mut vp = vec![0f32; nseq * heads * nkb * KB * dh];
    for_chunks(&mut vp, nkb * KB * dh, true, |sh, vh| {
        let (s, h) = (sh / heads, sh % heads);
        for j in 0..n {
            vh[j * dh..(j + 1) * dh].copy_from_slice(v.row(s * n + j, h, dh));
        }
    });
    let nqb = n.div_ceil(QB);
    let ngb = nqb.div_ceil(qg);
    let op = SendPtr(out.as_mut_ptr());
    crate::pool::run(nseq * heads * ngb, &|task| {
        let (sh, gb) = (task / ngb, task % ngb);
        let (s, h) = (sh / heads, sh % heads);
        let mut blocks: Vec<QBlock> = (gb * qg..((gb + 1) * qg).min(nqb))
            .map(|qb| QBlock::new(q, rel, s * n, qb * QB, (n - qb * QB).min(QB), h, dh, scale))
            .collect();
        // Scores (then probabilities) of a block of keys, `[KB, QB]`.
        let mut st = vec![0f32; KB * QB];
        let kh = &kp[sh * nkb * KB * dh..(sh + 1) * nkb * KB * dh];
        let vh = &vp[sh * nkb * KB * dh..(sh + 1) * nkb * KB * dh];
        // Each block of keys and values, read from memory once, serves the task's QG blocks of
        // queries from the core's caches.
        for b in 0..nkb {
            let j0 = b * KB;
            let lim = (n - j0).min(KB);
            let rows = lim.next_multiple_of(RB);
            let (kb, vb) = (&kh[b * KB * dh..(b * KB + rows) * dh], &vh[b * KB * dh..(b * KB + rows) * dh]);
            for qb in &mut blocks {
                // SAFETY: AVX-512F was detected or this is aarch64 (`available`); the slices
                // cover what is read and written (`rows` keys of `dh`, `[dh, QB]` queries and
                // sums, `[KB, QB]` scores).
                unsafe {
                    kern::scores(qb.qs.as_ptr(), kb.as_ptr(), rows, dh, st.as_mut_ptr());
                    kern::softmax_block(&mut st, &mut qb.acc, lim, &qb.bh, &qb.bw, j0, &mut qb.m, &mut qb.l);
                    kern::pv_acc(st.as_ptr(), vb.as_ptr(), rows, dh, qb.acc.as_mut_ptr());
                }
            }
        }
        for qb in &blocks {
            for i in 0..qb.nq {
                let inv = 1.0 / qb.l[i];
                // SAFETY: each task writes its own (rows, head) slices of `out`.
                let o = unsafe { std::slice::from_raw_parts_mut(op.get().add((s * n + qb.q0 + i) * d + h * dh), dh) };
                for (c, o) in o.iter_mut().enumerate() {
                    *o = qb.acc[c * QB + i] * inv;
                }
            }
        }
    });
}

/// One block of `QB` queries of a task and its running state.
struct QBlock {
    q0: usize,
    nq: usize,
    /// The queries, scaled and transposed, `[dh, QB]` (zero past `nq`).
    qs: Vec<f32>,
    /// Their relative position terms `q . Rh[qy - ky]` (`[gh, QB]`) and `q . Rw[qx - kx]`
    /// (`[gw, QB]`) of the unscaled query (empty without).
    bh: Vec<f32>,
    bw: Vec<f32>,
    /// The `P V` sums, `[dh, QB]`, the running maxima and sums of the softmax.
    acc: Vec<f32>,
    m: [f32; QB],
    l: [f32; QB],
}

impl QBlock {
    /// Queries `q0..q0 + nq` of the sequence starting at row `base`, head `h`.
    #[allow(clippy::too_many_arguments)]
    fn new(q: Rows, rel: Option<RelPos>, base: usize, q0: usize, nq: usize, h: usize, dh: usize, scale: f32) -> Self {
        let (gh, gw) = rel.map_or((0, 0), |r| (r.gh, r.gw));
        let mut b = Self {
            q0,
            nq,
            qs: vec![0f32; QB * dh],
            bh: vec![0f32; gh * QB],
            bw: vec![0f32; gw * QB],
            acc: vec![0f32; dh * QB],
            m: [f32::NEG_INFINITY; QB],
            l: [0f32; QB],
        };
        for i in 0..nq {
            let src = q.row(base + q0 + i, h, dh);
            for (c, &x) in src.iter().enumerate() {
                b.qs[c * QB + i] = x * scale;
            }
            if let Some(r) = rel {
                let (qy, qx) = ((q0 + i) / gw, (q0 + i) % gw);
                for ky in 0..gh {
                    b.bh[ky * QB + i] = dot(src, &r.rel_h[(qy + gh - 1 - ky) * dh..(qy + gh - ky) * dh]);
                }
                for kx in 0..gw {
                    b.bw[kx * QB + i] = dot(src, &r.rel_w[(qx + gw - 1 - kx) * dh..(qx + gw - kx) * dh]);
                }
            }
        }
        b
    }
}

/// The kernels' exponential, for one value: [`crate::kernels::fast_exp`]'s argument range, range
/// reduction and polynomial, evaluated with fused multiply-adds and the multiple of ln 2 rounded
/// to even (12 vector operations against `fast_exp`'s 27; within an ulp or two of it). The
/// vector forms (`x86::exp16`, `arm::exp4`) give its bits.
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
fn exp_fma(x: f32) -> f32 {
    use crate::kernels::reference_fma as fma;
    let x = x.clamp(-87.0, 88.0);
    let fx = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = fma(-fx, -2.121_944_4e-4, fma(-fx, 0.693_359_4, x));
    let mut p = fma(r, 0.001_388_888_9, 0.008_333_334);
    for c in [0.041_666_668, 0.166_666_67, 0.5, 1.0, 1.0] {
        p = fma(r, p, c);
    }
    f32::from_bits(((fx as i32 + 127) << 23) as u32) * p
}

/// One key block of the online softmax, along the queries: `st` holds the block's scores
/// `[KB, QB]` (the first `lim` keys real, keys `j0..`). The relative position terms `bh[ky] +
/// bw[kx]` (`[gh, QB]`, `[gw, QB]`; none when empty) are added, the running maxima `m` and sums `l`
/// updated, the accumulated `acc` (`[dh, QB]`) rescaled to the new maxima, and the probabilities
/// written over the scores (zero for the keys past `lim` up to the next multiple of [`RB`]).
///
/// The portable form of [`x86::softmax_block`], which gives its bits (`tests`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn softmax_block_body(
    st: &mut [f32],
    acc: &mut [f32],
    lim: usize,
    bh: &[f32],
    bw: &[f32],
    j0: usize,
    m: &mut [f32; QB],
    l: &mut [f32; QB],
) {
    let rows = &mut st.as_chunks_mut::<QB>().0[..lim];
    let mut mx = *m;
    if bw.is_empty() {
        for row in rows.iter() {
            for i in 0..QB {
                mx[i] = mx[i].max(row[i]);
            }
        }
    } else {
        let gw = bw.len() / QB;
        for (jj, row) in rows.iter_mut().enumerate() {
            let (ky, kx) = ((j0 + jj) / gw, (j0 + jj) % gw);
            let (a, w) = (&bh[ky * QB..(ky + 1) * QB], &bw[kx * QB..(kx + 1) * QB]);
            for i in 0..QB {
                row[i] = row[i] + a[i] + w[i];
                mx[i] = mx[i].max(row[i]);
            }
        }
    }
    let mut corr = [0f32; QB];
    for i in 0..QB {
        corr[i] = exp_fma(m[i] - mx[i]);
    }
    let mut sum = [0f32; QB];
    for row in rows.iter_mut() {
        for i in 0..QB {
            row[i] = exp_fma(row[i] - mx[i]);
            sum[i] += row[i];
        }
    }
    for row in &mut st.as_chunks_mut::<QB>().0[lim..lim.next_multiple_of(RB)] {
        row.fill(0.0);
    }
    if corr != [1.0; QB] {
        for a in acc.as_chunks_mut::<QB>().0 {
            for i in 0..QB {
                a[i] *= corr[i];
            }
        }
    }
    for i in 0..QB {
        l[i] = l[i] * corr[i] + sum[i];
        m[i] = mx[i];
    }
}

/// The kernels compiled for AVX-512. The two products keep `RB` rows of [`NV`] 16-query vectors
/// in registers, a broadcast key / value element times a query vector per fused multiply-add; the
/// softmax runs on the same vectors.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{KB, NV, QB, RB};
    use std::arch::x86_64::*;

    /// [`super::exp_fma`] on 16 lanes, the same bits: `2^fx` applied with `vscalefps` (exact, as
    /// the multiplication by the power of two for the `fx` of the clamped range).
    #[inline(always)]
    pub(super) unsafe fn exp16(x: __m512) -> __m512 {
        // SAFETY: AVX-512F is enabled in every caller.
        unsafe {
            let c = |v: f32| _mm512_set1_ps(v);
            let x = _mm512_min_ps(_mm512_max_ps(x, c(-87.0)), c(88.0));
            let fx =
                _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm512_mul_ps(x, c(std::f32::consts::LOG2_E)));
            let r = _mm512_fnmadd_ps(fx, c(-2.121_944_4e-4), _mm512_fnmadd_ps(fx, c(0.693_359_4), x));
            let mut p = _mm512_fmadd_ps(r, c(0.001_388_888_9), c(0.008_333_334));
            for k in [0.041_666_668, 0.166_666_67, 0.5, 1.0, 1.0] {
                p = _mm512_fmadd_ps(r, p, c(k));
            }
            _mm512_scalef_ps(p, fx)
        }
    }

    /// One key block of the online softmax (see `softmax_block_body` in the tests, whose bits
    /// this gives): the position terms added, the running maxima and sums updated, `acc`
    /// rescaled, the probabilities written over the scores. The compiler left the portable form's
    /// loops over `[f32; QB]` arrays at about 8 cycles a query-key pair (1.1 to 1.6 ns against
    /// 0.2 here, one core).
    #[target_feature(enable = "avx512f,avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn softmax_block(
        st: &mut [f32],
        acc: &mut [f32],
        lim: usize,
        bh: &[f32],
        bw: &[f32],
        j0: usize,
        m: &mut [f32; QB],
        l: &mut [f32; QB],
    ) {
        const { assert!(KB.is_multiple_of(RB) && QB == 16 * NV) };
        assert!(st.len() >= lim.next_multiple_of(RB) * QB && acc.len().is_multiple_of(QB));
        // SAFETY: AVX-512F is enabled; every access is within `st`, `acc`, `bh`, `bw`, `m`, `l`
        // (checked above, and `bh` / `bw` hold `[gh, QB]` / `[gw, QB]` with `j0 + lim <= gh gw`,
        // the caller's).
        unsafe {
            let p = st.as_mut_ptr();
            let mut mx: [__m512; NV] = std::array::from_fn(|v| _mm512_loadu_ps(m.as_ptr().add(16 * v)));
            if bw.is_empty() {
                for j in 0..lim {
                    for v in 0..NV {
                        mx[v] = _mm512_max_ps(mx[v], _mm512_loadu_ps(p.add(j * QB + 16 * v)));
                    }
                }
            } else {
                let gw = bw.len() / QB;
                assert!(bh.len() * gw >= (j0 + lim) * QB);
                for j in 0..lim {
                    let (ky, kx) = ((j0 + j) / gw, (j0 + j) % gw);
                    let (a, w) = (bh.as_ptr().add(ky * QB), bw.as_ptr().add(kx * QB));
                    for v in 0..NV {
                        let s = p.add(j * QB + 16 * v);
                        let x = _mm512_add_ps(
                            _mm512_add_ps(_mm512_loadu_ps(s), _mm512_loadu_ps(a.add(16 * v))),
                            _mm512_loadu_ps(w.add(16 * v)),
                        );
                        _mm512_storeu_ps(s, x);
                        mx[v] = _mm512_max_ps(mx[v], x);
                    }
                }
            }
            let one = _mm512_set1_ps(1.0);
            let mut moved = 0;
            let corr: [__m512; NV] = std::array::from_fn(|v| {
                let c = exp16(_mm512_sub_ps(_mm512_loadu_ps(m.as_ptr().add(16 * v)), mx[v]));
                moved |= _mm512_cmp_ps_mask::<_CMP_NEQ_UQ>(c, one);
                c
            });
            let mut sum = [_mm512_setzero_ps(); NV];
            for j in 0..lim {
                for v in 0..NV {
                    let s = p.add(j * QB + 16 * v);
                    let e = exp16(_mm512_sub_ps(_mm512_loadu_ps(s), mx[v]));
                    _mm512_storeu_ps(s, e);
                    sum[v] = _mm512_add_ps(sum[v], e);
                }
            }
            for j in lim..lim.next_multiple_of(RB) {
                for v in 0..NV {
                    _mm512_storeu_ps(p.add(j * QB + 16 * v), _mm512_setzero_ps());
                }
            }
            if moved != 0 {
                let a = acc.as_mut_ptr();
                for c in 0..acc.len() / QB {
                    for v in 0..NV {
                        let s = a.add(c * QB + 16 * v);
                        _mm512_storeu_ps(s, _mm512_mul_ps(_mm512_loadu_ps(s), corr[v]));
                    }
                }
            }
            for v in 0..NV {
                let lv = _mm512_loadu_ps(l.as_ptr().add(16 * v));
                _mm512_storeu_ps(l.as_mut_ptr().add(16 * v), _mm512_add_ps(_mm512_mul_ps(lv, corr[v]), sum[v]));
                _mm512_storeu_ps(m.as_mut_ptr().add(16 * v), mx[v]);
            }
        }
    }

    /// `st[r][..] = sum_c kb[r][c] * qs[c][..]` for `rows` (a multiple of RB) keys.
    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn scores(qs: *const f32, kb: *const f32, rows: usize, dh: usize, st: *mut f32) {
        // SAFETY: the caller's pointers cover `rows` keys / values of `dh` and the `[dh, QB]`
        // queries or sums and `[rows, QB]` scores; AVX-512F is enabled.
        unsafe {
            for r0 in (0..rows).step_by(RB) {
                let mut a = [[_mm512_setzero_ps(); NV]; RB];
                let k = kb.add(r0 * dh);
                for c in 0..dh {
                    let q: [__m512; NV] = std::array::from_fn(|v| _mm512_loadu_ps(qs.add(c * QB + 16 * v)));
                    for r in 0..RB {
                        let w = _mm512_set1_ps(*k.add(r * dh + c));
                        for v in 0..NV {
                            a[r][v] = _mm512_fmadd_ps(w, q[v], a[r][v]);
                        }
                    }
                }
                for r in 0..RB {
                    for v in 0..NV {
                        _mm512_storeu_ps(st.add((r0 + r) * QB + 16 * v), a[r][v]);
                    }
                }
            }
        }
    }

    /// `acc[c][..] += sum_j p[j][..] * vb[j][c]` over `rows` (a multiple of RB) keys.
    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn pv_acc(p: *const f32, vb: *const f32, rows: usize, dh: usize, acc: *mut f32) {
        // SAFETY: the caller's pointers cover `rows` keys / values of `dh` and the `[dh, QB]`
        // queries or sums and `[rows, QB]` scores; AVX-512F is enabled.
        unsafe {
            for c0 in (0..dh).step_by(RB) {
                let mut a: [[__m512; NV]; RB] =
                    std::array::from_fn(|r| std::array::from_fn(|v| _mm512_loadu_ps(acc.add((c0 + r) * QB + 16 * v))));
                for j in 0..rows {
                    let pj: [__m512; NV] = std::array::from_fn(|v| _mm512_loadu_ps(p.add(j * QB + 16 * v)));
                    let w = vb.add(j * dh + c0);
                    for r in 0..RB {
                        let wv = _mm512_set1_ps(*w.add(r));
                        for v in 0..NV {
                            a[r][v] = _mm512_fmadd_ps(wv, pj[v], a[r][v]);
                        }
                    }
                }
                for r in 0..RB {
                    for v in 0..NV {
                        _mm512_storeu_ps(acc.add((c0 + r) * QB + 16 * v), a[r][v]);
                    }
                }
            }
        }
    }
}

/// The kernels on NEON: [`x86`]'s operations in the same order on 4-wide registers, so the same
/// bits (fused multiply-adds in the products and the exponential). The products take
/// register tiles of 4 keys (or channels) x 16 queries, four tiles per block of [`QB`] queries,
/// the 4 key elements (or value channels) of a step loaded as one vector and taken lane by lane.
#[cfg(target_arch = "aarch64")]
mod arm {
    use super::{KB, QB, RB};
    use std::arch::aarch64::*;

    /// 4-wide vectors per row of a block's queries.
    const NV4: usize = QB / 4;
    /// Query vectors the softmax step takes down a block's keys at a time: all 16 at once, as
    /// before, with the exponential's constants are more than NEON's 32 registers (one X925 core,
    /// ns a query-key pair of the step, the exponential still clamped at both ends: 2 vectors
    /// 0.46, 4 0.41, 8 0.39; with the upper clamp dropped, 8 vectors 0.37).
    const G: usize = 8;

    /// [`super::exp_fma`] on 4 lanes, the same bits, for `x <= 88` (the softmax's arguments are
    /// at most 0, so only the lower clamp is applied): the multiple of ln 2 rounded by adding a
    /// constant instead of `FRINTN`, and the power of two added to the exponent bits instead of
    /// built with `FCVTZS` and multiplied (14 operations, against 16 and two conversions).
    #[inline(always)]
    pub(super) unsafe fn exp4(x: float32x4_t) -> float32x4_t {
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            let c = |v: f32| vdupq_n_f32(v);
            let x = vmaxq_f32(x, c(-87.0));
            // Adding 1.5 * 2^23 rounds the multiple of log2 e to an integer, ties to even (as
            // `vrndnq_f32`, for magnitudes below 2^22), and leaves it in the low bits of `t`.
            const MAGIC: f32 = 12_582_912.0;
            let t = vaddq_f32(vmulq_f32(x, c(std::f32::consts::LOG2_E)), c(MAGIC));
            let fx = vsubq_f32(t, c(MAGIC));
            let r = vfmsq_f32(vfmsq_f32(x, fx, c(0.693_359_4)), fx, c(-2.121_944_4e-4));
            let mut p = vfmaq_f32(c(0.008_333_334), r, c(0.001_388_888_9));
            for k in [0.041_666_668, 0.166_666_67, 0.5, 1.0, 1.0] {
                p = vfmaq_f32(c(k), r, p);
            }
            // `p * 2^fx` by adding `fx` to `p`'s exponent (`t`'s low bits shifted there; the bits
            // above them shift out): exact, as the product, since `p` is within [0.7, 1.42] and
            // the results for -87 <= x <= 88 are normal numbers (2^-126 comes with p >= 1.4).
            vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32::<23>(vreinterpretq_s32_f32(t))))
        }
    }

    /// One key block of the online softmax, as `x86::softmax_block` (the same bits), [`G`] query
    /// vectors at a time down the block's keys.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn softmax_block(
        st: &mut [f32],
        acc: &mut [f32],
        lim: usize,
        bh: &[f32],
        bw: &[f32],
        j0: usize,
        m: &mut [f32; QB],
        l: &mut [f32; QB],
    ) {
        const { assert!(KB.is_multiple_of(RB) && QB == 4 * NV4) };
        assert!(st.len() >= lim.next_multiple_of(RB) * QB && acc.len().is_multiple_of(QB));
        // SAFETY: NEON is baseline; every access is within `st`, `acc`, `bh`, `bw`, `m`, `l`
        // (checked above, and `bh` / `bw` hold `[gh, QB]` / `[gw, QB]` with `j0 + lim <= gh gw`,
        // the caller's).
        unsafe {
            let p = st.as_mut_ptr();
            let gw = bw.len() / QB;
            // The position terms' rows of each key, `[lim]` (`bh` / `bw` offsets).
            let mut pos = [(0usize, 0usize); KB];
            if gw > 0 {
                assert!(lim <= KB && bh.len() * gw >= (j0 + lim) * QB);
                for (j, o) in pos[..lim].iter_mut().enumerate() {
                    *o = ((j0 + j) / gw * QB, (j0 + j) % gw * QB);
                }
            }
            let one = vdupq_n_f32(1.0);
            let mut moved = vdupq_n_u32(0);
            let mut corr = [vdupq_n_f32(0.0); NV4];
            // `G` vectors of queries at a time down the block's keys: their maxima and sums stay in
            // registers (all 16 vectors' maxima and sums with the exponential's constants are
            // more than NEON's 32 registers).
            for v0 in (0..NV4).step_by(G) {
                let m0: [float32x4_t; G] = std::array::from_fn(|u| vld1q_f32(m.as_ptr().add(4 * (v0 + u))));
                let mut mx = m0;
                if gw == 0 {
                    for j in 0..lim {
                        for u in 0..G {
                            mx[u] = vmaxq_f32(mx[u], vld1q_f32(p.add(j * QB + 4 * (v0 + u))));
                        }
                    }
                } else {
                    for (j, &(oh, ow)) in pos[..lim].iter().enumerate() {
                        let (a, w) = (bh.as_ptr().add(oh + 4 * v0), bw.as_ptr().add(ow + 4 * v0));
                        for u in 0..G {
                            let s = p.add(j * QB + 4 * (v0 + u));
                            let x = vaddq_f32(vaddq_f32(vld1q_f32(s), vld1q_f32(a.add(4 * u))), vld1q_f32(w.add(4 * u)));
                            vst1q_f32(s, x);
                            mx[u] = vmaxq_f32(mx[u], x);
                        }
                    }
                }
                let mut sum = [vdupq_n_f32(0.0); G];
                for j in 0..lim {
                    for u in 0..G {
                        let s = p.add(j * QB + 4 * (v0 + u));
                        let e = exp4(vsubq_f32(vld1q_f32(s), mx[u]));
                        vst1q_f32(s, e);
                        sum[u] = vaddq_f32(sum[u], e);
                    }
                }
                for u in 0..G {
                    let c = exp4(vsubq_f32(m0[u], mx[u]));
                    moved = vorrq_u32(moved, vmvnq_u32(vceqq_f32(c, one)));
                    corr[v0 + u] = c;
                    let lv = vld1q_f32(l.as_ptr().add(4 * (v0 + u)));
                    vst1q_f32(l.as_mut_ptr().add(4 * (v0 + u)), vaddq_f32(vmulq_f32(lv, c), sum[u]));
                    vst1q_f32(m.as_mut_ptr().add(4 * (v0 + u)), mx[u]);
                }
            }
            for j in lim..lim.next_multiple_of(RB) {
                for v in 0..NV4 {
                    vst1q_f32(p.add(j * QB + 4 * v), vdupq_n_f32(0.0));
                }
            }
            if vmaxvq_u32(moved) != 0 {
                let a = acc.as_mut_ptr();
                for c in 0..acc.len() / QB {
                    for v in 0..NV4 {
                        let s = a.add(c * QB + 4 * v);
                        vst1q_f32(s, vmulq_f32(vld1q_f32(s), corr[v]));
                    }
                }
            }
        }
    }

    /// `acc[r][v] += a[l][v] * b[r][l]` for the lanes `l` in order, one fused multiply-add each.
    #[inline(always)]
    unsafe fn tile(acc: &mut [[float32x4_t; 4]; RB], a: &[[float32x4_t; 4]; 4], b: &[float32x4_t; RB]) {
        // SAFETY: NEON is baseline.
        unsafe {
            macro_rules! lane {
                ($l:literal) => {
                    for r in 0..RB {
                        for v in 0..4 {
                            acc[r][v] = vfmaq_laneq_f32::<$l>(acc[r][v], a[$l][v], b[r]);
                        }
                    }
                };
            }
            lane!(0);
            lane!(1);
            lane!(2);
            lane!(3);
        }
    }

    /// `st[r][..] = sum_c kb[r][c] * qs[c][..]` for `rows` (a multiple of RB) keys, as
    /// `x86::scores` (the same bits): per tile, 4 channels of each of the 4 keys as one vector.
    pub(super) unsafe fn scores(qs: *const f32, kb: *const f32, rows: usize, dh: usize, st: *mut f32) {
        const { assert!(RB == 4) };
        // SAFETY: the caller's pointers cover `rows` keys of `dh` (a multiple of RB), the
        // `[dh, QB]` queries and `[rows, QB]` scores; NEON is baseline.
        unsafe {
            for r0 in (0..rows).step_by(RB) {
                let k = kb.add(r0 * dh);
                for q0 in (0..QB).step_by(16) {
                    let mut a = [[vdupq_n_f32(0.0); 4]; RB];
                    for c in (0..dh).step_by(4) {
                        let kv: [float32x4_t; RB] = std::array::from_fn(|r| vld1q_f32(k.add(r * dh + c)));
                        let q: [[float32x4_t; 4]; 4] =
                            std::array::from_fn(|l| std::array::from_fn(|v| vld1q_f32(qs.add((c + l) * QB + q0 + 4 * v))));
                        tile(&mut a, &q, &kv);
                    }
                    for r in 0..RB {
                        for v in 0..4 {
                            vst1q_f32(st.add((r0 + r) * QB + q0 + 4 * v), a[r][v]);
                        }
                    }
                }
            }
        }
    }

    /// `acc[c][..] += sum_j p[j][..] * vb[j][c]` over `rows` keys (a multiple of RB; `dh` too),
    /// as `x86::pv_acc` (the same bits): per tile, 4 keys' 4 channels transposed to `[channel][key]`.
    pub(super) unsafe fn pv_acc(p: *const f32, vb: *const f32, rows: usize, dh: usize, acc: *mut f32) {
        // SAFETY: as `scores`.
        unsafe {
            for c0 in (0..dh).step_by(RB) {
                for q0 in (0..QB).step_by(16) {
                    let mut a: [[float32x4_t; 4]; RB] =
                        std::array::from_fn(|r| std::array::from_fn(|v| vld1q_f32(acc.add((c0 + r) * QB + q0 + 4 * v))));
                    for j in (0..rows).step_by(4) {
                        let pj: [[float32x4_t; 4]; 4] =
                            std::array::from_fn(|l| std::array::from_fn(|v| vld1q_f32(p.add((j + l) * QB + q0 + 4 * v))));
                        let w: [float32x4_t; 4] = std::array::from_fn(|l| vld1q_f32(vb.add((j + l) * dh + c0)));
                        // Lane l of wt[r] is vb[j + l][c0 + r].
                        let (t0, t1) = (vtrn1q_f32(w[0], w[1]), vtrn2q_f32(w[0], w[1]));
                        let (t2, t3) = (vtrn1q_f32(w[2], w[3]), vtrn2q_f32(w[2], w[3]));
                        let d = |x: float32x4_t| vreinterpretq_f64_f32(x);
                        let f = |x: float64x2_t| vreinterpretq_f32_f64(x);
                        let wt = [
                            f(vtrn1q_f64(d(t0), d(t2))),
                            f(vtrn1q_f64(d(t1), d(t3))),
                            f(vtrn2q_f64(d(t0), d(t2))),
                            f(vtrn2q_f64(d(t1), d(t3))),
                        ];
                        tile(&mut a, &pj, &wt);
                    }
                    for r in 0..RB {
                        for v in 0..4 {
                            vst1q_f32(acc.add((c0 + r) * QB + q0 + 4 * v), a[r][v]);
                        }
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
// SAFETY: the tasks of `attention` write disjoint slices through it.
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    #[inline(always)]
    fn get(self) -> *mut f32 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without positions, against [`crate::sd::ops::attention`] on the CPU: several sequences,
    /// lengths that are not multiples of a block of queries or keys, a query group cut short.
    #[test]
    fn matches_plain_attention() {
        if !available() {
            return;
        }
        let mut s = 9u64;
        let mut unit = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 40) as u32 as f32 / (1u32 << 23) as f32 - 1.0
        };
        for (nseq, n, heads, dh) in [(2, 300, 3, 64), (1, 7, 2, 16), (3, 129, 1, 72)] {
            let d = heads * dh;
            let q: Vec<f32> = (0..nseq * n * d).map(|_| 2.0 * unit()).collect();
            let k: Vec<f32> = (0..nseq * n * d).map(|_| 2.0 * unit()).collect();
            let v: Vec<f32> = (0..nseq * n * d).map(|_| unit()).collect();
            let mut got = vec![0f32; nseq * n * d];
            let rows = |data| Rows { data, stride: d, off: 0 };
            attention(rows(&q), rows(&k), rows(&v), nseq, n, heads, dh, None, &mut got);
            for sq in 0..nseq {
                let r = sq * n * d..(sq + 1) * n * d;
                let want =
                    crate::gpu::on_cpu(|| crate::sd::ops::attention(&q[r.clone()], &k[r.clone()], &v[r.clone()], n, n, heads, dh, false));
                let e = got[r].iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(e < 1e-5, "{nseq} x {n}, {heads} x {dh}: {e}");
            }
        }
    }

    /// The AVX-512 (NEON on aarch64) softmax step gives the portable loop's bits: scores of both signs and sizes
    /// (exponentials clamped at both ends, rounding ties of the exponent), blocks cut short,
    /// with and without position terms, maxima that move and that do not.
    #[test]
    fn softmax_block_matches_portable_bitwise() {
        if !available() {
            return;
        }
        let mut s = 5u64;
        let mut unit = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 40) as u32 as f32 / (1u32 << 23) as f32 - 1.0
        };
        let (gh, gw, dh) = (9, 12, 8);
        for (lim, j0, rel, mag) in [
            (64, 0, false, 4.0),
            (37, 64, false, 60.0),
            (64, 0, true, 2.0),
            (35, 64, true, 30.0),
            (1, 98, true, 0.5),
        ] {
            let bh: Vec<f32> = if rel { (0..gh * QB).map(|_| unit()).collect() } else { Vec::new() };
            let bw: Vec<f32> = if rel { (0..gw * QB).map(|_| unit()).collect() } else { Vec::new() };
            let mut st: Vec<f32> = (0..KB * QB).map(|_| mag * unit()).collect();
            // Exact multiples of ln 2 / 2 around zero: the rounding's ties.
            for (i, x) in st.iter_mut().take(QB).enumerate() {
                *x = (i as f32 - 32.0) * 0.5 * std::f32::consts::LN_2;
            }
            let mut acc: Vec<f32> = (0..dh * QB).map(|_| unit()).collect();
            let mut m: [f32; QB] = std::array::from_fn(|i| if i % 3 == 0 { f32::NEG_INFINITY } else { mag * unit() });
            let mut l: [f32; QB] = std::array::from_fn(|i| if i % 3 == 0 { 0.0 } else { 1.0 + unit().abs() });
            let (mut st2, mut acc2, mut m2, mut l2) = (st.clone(), acc.clone(), m, l);
            softmax_block_body(&mut st, &mut acc, lim, &bh, &bw, j0, &mut m, &mut l);
            // SAFETY: AVX-512F was detected or this is aarch64; the buffers are a whole block.
            unsafe { kern::softmax_block(&mut st2, &mut acc2, lim, &bh, &bw, j0, &mut m2, &mut l2) };
            let rows = lim.next_multiple_of(RB) * QB;
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&st[..rows]), bits(&st2[..rows]), "probabilities, lim {lim} rel {rel}");
            assert_eq!(bits(&acc), bits(&acc2), "sums, lim {lim} rel {rel}");
            assert_eq!(bits(&m), bits(&m2), "maxima, lim {lim} rel {rel}");
            assert_eq!(bits(&l), bits(&l2), "totals, lim {lim} rel {rel}");
        }
        // The exponential alone, over a sweep of arguments (rounding ties of the multiple of
        // ln 2, both clamps, the smallest and largest powers of two), against `exp_fma`, and
        // `exp_fma` within 4e-7 of `fast_exp`.
        let xs: Vec<f32> = (-200_000..200_000)
            .map(|i| i as f32 * 5e-4)
            .chain([f32::MIN, -88.5, 88.5, f32::MAX, 0.0, -0.0])
            .collect();
        for c in xs.chunks(16) {
            let mut a = [0f32; 16];
            a[..c.len()].copy_from_slice(c);
            let mut got = [0f32; 16];
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx512f,avx2,fma")]
            unsafe fn run(a: &[f32; 16], out: &mut [f32; 16]) {
                use std::arch::x86_64::*;
                // SAFETY: AVX-512F is enabled; both arrays are 16 values.
                unsafe { _mm512_storeu_ps(out.as_mut_ptr(), x86::exp16(_mm512_loadu_ps(a.as_ptr()))) }
            }
            #[cfg(target_arch = "aarch64")]
            unsafe fn run(a: &[f32; 16], out: &mut [f32; 16]) {
                use std::arch::aarch64::*;
                for i in (0..16).step_by(4) {
                    // SAFETY: NEON is baseline; both arrays are 16 values.
                    unsafe { vst1q_f32(out.as_mut_ptr().add(i), arm::exp4(vld1q_f32(a.as_ptr().add(i)))) }
                }
            }
            // SAFETY: AVX-512F was detected or this is aarch64.
            unsafe { run(&a, &mut got) };
            for (x, g) in a.iter().zip(&got) {
                // NEON's form clamps below only (its arguments are at most 0).
                if cfg!(target_arch = "x86_64") || *x <= 88.0 {
                    assert_eq!(g.to_bits(), exp_fma(*x).to_bits(), "exp({x})");
                }
                let f = crate::kernels::fast_exp(*x);
                assert!(
                    (exp_fma(*x) - f).abs() <= 4e-7 * f.max(f32::MIN_POSITIVE),
                    "exp({x}): {} against {f}",
                    exp_fma(*x)
                );
            }
        }
    }

    /// The two products of the kernel in use (AVX-512 or NEON) against a scalar loop of fused
    /// multiply-adds in the same order, bit for bit: `dh` of 4, 8 and 72, blocks of 4 to 64 keys.
    #[test]
    fn products_match_scalar_fma_bitwise() {
        if !available() {
            return;
        }
        let mut s = 3u64;
        let mut unit = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 40) as u32 as f32 / (1u32 << 23) as f32 - 1.0
        };
        for (dh, rows) in [(4usize, 4usize), (8, 64), (72, 36), (64, 12)] {
            let qs: Vec<f32> = (0..dh * QB).map(|_| unit()).collect();
            let kb: Vec<f32> = (0..rows * dh).map(|_| unit()).collect();
            let p: Vec<f32> = (0..rows * QB).map(|_| unit().abs()).collect();
            let acc0: Vec<f32> = (0..dh * QB).map(|_| unit()).collect();
            let mut st = vec![f32::NAN; rows * QB];
            let mut acc = acc0.clone();
            // SAFETY: AVX-512F was detected or this is aarch64; the buffers are `[dh, QB]`
            // queries and sums, `rows` keys / values of `dh`, `[rows, QB]` scores.
            unsafe {
                kern::scores(qs.as_ptr(), kb.as_ptr(), rows, dh, st.as_mut_ptr());
                kern::pv_acc(p.as_ptr(), kb.as_ptr(), rows, dh, acc.as_mut_ptr());
            }
            for r in 0..rows {
                for i in 0..QB {
                    let mut want = 0f32;
                    for c in 0..dh {
                        want = crate::kernels::reference_fma(kb[r * dh + c], qs[c * QB + i], want);
                    }
                    assert_eq!(st[r * QB + i].to_bits(), want.to_bits(), "scores dh {dh} [{r}][{i}]");
                }
            }
            for c in 0..dh {
                for i in 0..QB {
                    let mut want = acc0[c * QB + i];
                    for j in 0..rows {
                        want = crate::kernels::reference_fma(kb[j * dh + c], p[j * QB + i], want);
                    }
                    assert_eq!(acc[c * QB + i].to_bits(), want.to_bits(), "sums dh {dh} [{c}][{i}]");
                }
            }
        }
    }

    /// `cargo test --release --lib vision_attn::tests::bench_stages -- --ignored --nocapture`
    /// (VA_N keys, VA_DH): one task's loop on the calling core, the time of each stage (the
    /// scores product, the softmax step, the `P V` product) per query-key pair.
    #[test]
    #[ignore]
    fn bench_stages() {
        if !available() {
            return;
        }
        let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (n, dh) = (env("VA_N", 4096).next_multiple_of(KB), env("VA_DH", 64));
        let mk = |len: usize, s: usize| -> Vec<f32> { (0..len).map(|i| (((i + s) * 7919) % 1000) as f32 * 2e-3 - 1.0).collect() };
        let (kh, vh) = (mk(n * dh, 2), mk(n * dh, 3));
        let q = mk(QG * QB * dh, 1);
        let rows = Rows {
            data: &q,
            stride: dh,
            off: 0,
        };
        let scale = 1.0 / (dh as f32).sqrt();
        for _ in 0..3 {
            let mut blocks: Vec<QBlock> = (0..QG).map(|b| QBlock::new(rows, None, 0, b * QB, QB, 0, dh, scale)).collect();
            let mut st = vec![0f32; KB * QB];
            let mut t = [std::time::Duration::ZERO; 3];
            for b in 0..n / KB {
                let (kb, vb) = (&kh[b * KB * dh..(b + 1) * KB * dh], &vh[b * KB * dh..(b + 1) * KB * dh]);
                for qb in &mut blocks {
                    // SAFETY: AVX-512F was detected or this is aarch64; whole blocks.
                    unsafe {
                        let t0 = std::time::Instant::now();
                        kern::scores(qb.qs.as_ptr(), kb.as_ptr(), KB, dh, st.as_mut_ptr());
                        let t1 = std::time::Instant::now();
                        kern::softmax_block(&mut st, &mut qb.acc, KB, &qb.bh, &qb.bw, b * KB, &mut qb.m, &mut qb.l);
                        let t2 = std::time::Instant::now();
                        kern::pv_acc(st.as_ptr(), vb.as_ptr(), KB, dh, qb.acc.as_mut_ptr());
                        let t3 = std::time::Instant::now();
                        t[0] += t1 - t0;
                        t[1] += t2 - t1;
                        t[2] += t3 - t2;
                    }
                }
            }
            let pairs = (QG * QB * n) as f64;
            let ns = |d: std::time::Duration| d.as_secs_f64() * 1e9 / pairs;
            println!(
                "n {n} dh {dh}: scores {:.3}, softmax {:.3}, P V {:.3}, total {:.3} ns a pair; checksum {:.6}",
                ns(t[0]),
                ns(t[1]),
                ns(t[2]),
                ns(t[0] + t[1] + t[2]),
                blocks.iter().map(|b| b.acc.iter().map(|&x| x as f64).sum::<f64>()).sum::<f64>()
            );
        }
    }

    /// `cargo test --release --lib vision_attn::tests::bench -- --ignored --nocapture` (VA_N
    /// tokens, VA_HEADS, VA_DH, VA_REPS): the kernel alone on one sequence.
    #[test]
    #[ignore]
    fn bench() {
        if !available() {
            return;
        }
        let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (n, heads, dh, reps) = (env("VA_N", 12000), env("VA_HEADS", 12), env("VA_DH", 64), env("VA_REPS", 3));
        let d = heads * dh;
        let mk = |s: usize| -> Vec<f32> { (0..n * d).map(|i| (((i + s) * 7919) % 1000) as f32 * 2e-3 - 1.0).collect() };
        let (q, k, v) = (mk(1), mk(2), mk(3));
        let rows = |data| Rows { data, stride: d, off: 0 };
        let mut out = vec![0f32; n * d];
        for _ in 0..reps {
            let t0 = std::time::Instant::now();
            attention(rows(&q), rows(&k), rows(&v), 1, n, heads, dh, None, &mut out);
            let dt = t0.elapsed().as_secs_f64();
            let pairs = (n * n * heads) as f64;
            println!(
                "n {n} heads {heads} dh {dh}: {:.3} s, {:.4} ns a pair, {:.2} TFLOP/s; checksum {:.6}",
                dt,
                dt / pairs * 1e9,
                pairs * 4.0 * dh as f64 / dt / 1e12,
                out.iter().map(|&x| x as f64).sum::<f64>()
            );
        }
    }
}
