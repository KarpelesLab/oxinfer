//! Bidirectional attention of the image towers on the CPU, for long inputs: one task per
//! (sequence, head, 2 blocks of 64 queries) streaming blocks of 64 keys with an online softmax
//! ("flash" attention), as [`crate::sd::ops::attention_fast`] does, but with everything laid out
//! along the queries: the scores of a block are `[key, query]`, the `P V` sums `[channel,
//! query]`, so that both products, the softmax (running maxima, exponentials, sums) and the
//! rescaling of the sums run on vectors of 16 queries (AVX-512), every product a broadcast key
//! or value element times such a vector, and nothing is transposed or stored one value at a time
//! (the f32 GEMM's micro-kernel, which `sd::ops` uses, stores its `[token, row]` outputs one by
//! one: 256 stores for 1024 multiply-adds at these 64-deep products). x86-64 with AVX-512 only;
//! on SAM's 16384-token grid, 12 heads, it took 0.24 to 0.27 s with the position terms where
//! `attention_fast` took 0.44 to 0.50 s and `attention` 0.60 to 0.67 s without them. The softmax
//! is written with intrinsics too (`x86::softmax_block`): left to the compiler it took more time
//! than both products.
//!
//! Optionally with SAM's decomposed relative positions (`q . Rh[qy - ky] + q . Rw[qx - kx]`
//! added to the scaled scores, `crate::unlimited_ocr`). Equal to the plain softmax attention up
//! to rounding: the queries are scaled before the product, the maxima are running ones, and the
//! exponentials are [`crate::kernels::fast_exp`] (relative error about 1e-7).

use crate::kernels::{dot, for_chunks};

/// Query rows per block (a multiple of 16: [`NV`] AVX-512 vectors).
const QB: usize = 64;
/// AVX-512 vectors per row of a block's queries.
const NV: usize = QB / 16;
/// Query blocks per task: the keys and values each block of keys brings into the core's caches
/// serve them all (at 47000 tokens a head's keys and values are 24 MB, past the L3 cache).
const QG: usize = 2;
/// Keys per block (a multiple of [`RB`]).
const KB: usize = 64;
/// Keys (score products) or channels (`P V`) per register block: `RB x QB` sums, 16 AVX-512
/// registers. (One core, 64-channel heads: 64 x 4 tiles took 0.43 + 0.47 ns a query-key pair
/// for the two products, 32 x 8 tiles 0.51 + 0.54.)
const RB: usize = 4;

/// Whether [`attention`] runs here: on x86-64 with AVX-512 (the products are written for its
/// 16-wide registers; elsewhere the callers keep their own paths).
pub(crate) fn available() -> bool {
    crate::kernels::simd::avx512()
}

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
    assert!(available(), "attention: needs AVX-512");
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
                // SAFETY: AVX-512F was detected (`available`); the slices cover what is read and
                // written (`rows` keys of `dh`, `[dh, QB]` queries and sums, `[KB, QB]` scores).
                unsafe {
                    x86::scores(qb.qs.as_ptr(), kb.as_ptr(), rows, dh, st.as_mut_ptr());
                    x86::softmax_block(&mut st, &mut qb.acc, lim, &qb.bh, &qb.bw, j0, &mut qb.m, &mut qb.l);
                    x86::pv_acc(st.as_ptr(), vb.as_ptr(), rows, dh, qb.acc.as_mut_ptr());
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
        corr[i] = crate::kernels::fast_exp(m[i] - mx[i]);
    }
    let mut sum = [0f32; QB];
    for row in rows.iter_mut() {
        for i in 0..QB {
            row[i] = crate::kernels::fast_exp(row[i] - mx[i]);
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
mod x86 {
    use super::{KB, NV, QB, RB};
    use std::arch::x86_64::*;

    /// [`crate::kernels::fast_exp`] on 16 lanes: the same operations in the same order (no fused
    /// multiply-add), so the same bits. `f32::round` (half away from zero) is `trunc(t +
    /// copysign(0.49999997, t))`, exact for every f32.
    #[inline(always)]
    pub(super) unsafe fn exp16(x: __m512) -> __m512 {
        // SAFETY: AVX-512F is enabled in every caller.
        unsafe {
            let c = |v: f32| _mm512_set1_ps(v);
            let x = _mm512_min_ps(_mm512_max_ps(x, c(-87.0)), c(88.0));
            let t = _mm512_mul_ps(x, c(std::f32::consts::LOG2_E));
            let half = _mm512_castsi512_ps(_mm512_or_si512(
                _mm512_and_si512(_mm512_castps_si512(t), _mm512_set1_epi32(i32::MIN)),
                _mm512_castps_si512(c(0.499_999_97)),
            ));
            let fx = _mm512_roundscale_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(_mm512_add_ps(t, half));
            let r = _mm512_sub_ps(
                _mm512_sub_ps(x, _mm512_mul_ps(fx, c(0.693_359_4))),
                _mm512_mul_ps(fx, c(-2.121_944_4e-4)),
            );
            let mut p = _mm512_add_ps(c(0.008_333_334), _mm512_mul_ps(r, c(0.001_388_888_9)));
            p = _mm512_add_ps(c(0.041_666_668), _mm512_mul_ps(r, p));
            p = _mm512_add_ps(c(0.166_666_67), _mm512_mul_ps(r, p));
            p = _mm512_add_ps(c(0.5), _mm512_mul_ps(r, p));
            p = _mm512_add_ps(c(1.0), _mm512_mul_ps(r, p));
            p = _mm512_add_ps(c(1.0), _mm512_mul_ps(r, p));
            let e = _mm512_slli_epi32::<23>(_mm512_add_epi32(_mm512_cvttps_epi32(fx), _mm512_set1_epi32(127)));
            _mm512_mul_ps(_mm512_castsi512_ps(e), p)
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

    /// The AVX-512 softmax step gives the portable loop's bits: scores of both signs and sizes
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
            // SAFETY: AVX-512F was detected; the buffers are a whole block.
            unsafe { x86::softmax_block(&mut st2, &mut acc2, lim, &bh, &bw, j0, &mut m2, &mut l2) };
            let rows = lim.next_multiple_of(RB) * QB;
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&st[..rows]), bits(&st2[..rows]), "probabilities, lim {lim} rel {rel}");
            assert_eq!(bits(&acc), bits(&acc2), "sums, lim {lim} rel {rel}");
            assert_eq!(bits(&m), bits(&m2), "maxima, lim {lim} rel {rel}");
            assert_eq!(bits(&l), bits(&l2), "totals, lim {lim} rel {rel}");
        }
        // The exponential alone, over a sweep of arguments, against `fast_exp`.
        let xs: Vec<f32> = (-200_000..200_000)
            .map(|i| i as f32 * 5e-4)
            .chain([f32::MIN, -88.5, 88.5, f32::MAX, 0.0, -0.0])
            .collect();
        for c in xs.chunks(16) {
            let mut a = [0f32; 16];
            a[..c.len()].copy_from_slice(c);
            let mut got = [0f32; 16];
            #[target_feature(enable = "avx512f,avx2,fma")]
            unsafe fn run(a: &[f32; 16], out: &mut [f32; 16]) {
                use std::arch::x86_64::*;
                // SAFETY: AVX-512F is enabled; both arrays are 16 values.
                unsafe { _mm512_storeu_ps(out.as_mut_ptr(), x86::exp16(_mm512_loadu_ps(a.as_ptr()))) }
            }
            // SAFETY: AVX-512F was detected.
            unsafe { run(&a, &mut got) };
            for (x, g) in a.iter().zip(&got) {
                assert_eq!(g.to_bits(), crate::kernels::fast_exp(*x).to_bits(), "exp({x})");
            }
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
