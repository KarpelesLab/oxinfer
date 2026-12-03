//! Bidirectional attention of the image towers on the CPU, for long inputs: one task per
//! (sequence, head, 4 blocks of 32 queries) streaming blocks of 64 keys with an online softmax
//! ("flash" attention), as [`crate::sd::ops::attention_fast`] does, but with everything laid out
//! along the queries: the scores of a block are `[key, query]`, the `P V` sums `[channel,
//! query]`, so that both products, the softmax (running maxima, exponentials, sums) and the
//! rescaling of the sums run on vectors of 16 queries (AVX-512), every product a broadcast key
//! or value element times such a vector, and nothing is transposed or stored one value at a time
//! (the f32 GEMM's micro-kernel, which `sd::ops` uses, stores its `[token, row]` outputs one by
//! one: 256 stores for 1024 multiply-adds at these 64-deep products). x86-64 with AVX-512 only;
//! on SAM's 16384-token grid, 12 heads, it took 0.24 to 0.27 s with the position terms where
//! `attention_fast` took 0.44 to 0.50 s and `attention` 0.60 to 0.67 s without them.
//!
//! Optionally with SAM's decomposed relative positions (`q . Rh[qy - ky] + q . Rw[qx - kx]`
//! added to the scaled scores, `crate::unlimited_ocr`). Equal to the plain softmax attention up
//! to rounding: the queries are scaled before the product, the maxima are running ones, and the
//! exponentials are [`crate::kernels::fast_exp`] (relative error about 1e-7).

use crate::kernels::{dot, for_chunks};

/// Query rows per task (a multiple of 16: two AVX-512 vectors).
const QB: usize = 32;
/// Query blocks per task: the keys and values each block of keys brings into the core's caches
/// serve them all (at 47000 tokens a head's keys and values are 24 MB, past the L3 cache).
const QG: usize = 4;
/// Keys per block (a multiple of [`RB`]).
const KB: usize = 64;
/// Keys (score products) or channels (`P V`) per register block: `RB x QB` sums, 16 AVX-512
/// registers.
const RB: usize = 8;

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
    let ngb = nqb.div_ceil(QG);
    let op = SendPtr(out.as_mut_ptr());
    crate::pool::run(nseq * heads * ngb, &|task| {
        let (sh, gb) = (task / ngb, task % ngb);
        let (s, h) = (sh / heads, sh % heads);
        let mut blocks: Vec<QBlock> = (gb * QG..((gb + 1) * QG).min(nqb))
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
#[inline(always)]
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

/// The kernels compiled for AVX-512. The two products keep `RB` rows of two 16-query vectors in
/// registers, a broadcast key / value element times a query vector per fused multiply-add.
mod x86 {
    use super::{KB, QB, RB};
    use std::arch::x86_64::*;

    /// [`super::softmax_block_body`] compiled for AVX-512.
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
        const { assert!(KB.is_multiple_of(RB)) };
        super::softmax_block_body(st, acc, lim, bh, bw, j0, m, l)
    }

    /// `st[r][..] = sum_c kb[r][c] * qs[c][..]` for `rows` (a multiple of RB) keys.
    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn scores(qs: *const f32, kb: *const f32, rows: usize, dh: usize, st: *mut f32) {
        // SAFETY: the caller's pointers cover `rows` keys / values of `dh` and the `[dh, QB]`
        // queries or sums and `[rows, QB]` scores; AVX-512F is enabled.
        unsafe {
            const { assert!(QB == 32) };
            for r0 in (0..rows).step_by(RB) {
                let mut a = [_mm512_setzero_ps(); 2 * RB];
                let k = kb.add(r0 * dh);
                for c in 0..dh {
                    let q0 = _mm512_loadu_ps(qs.add(c * QB));
                    let q1 = _mm512_loadu_ps(qs.add(c * QB + 16));
                    for r in 0..RB {
                        let w = _mm512_set1_ps(*k.add(r * dh + c));
                        a[2 * r] = _mm512_fmadd_ps(w, q0, a[2 * r]);
                        a[2 * r + 1] = _mm512_fmadd_ps(w, q1, a[2 * r + 1]);
                    }
                }
                for r in 0..RB {
                    _mm512_storeu_ps(st.add((r0 + r) * QB), a[2 * r]);
                    _mm512_storeu_ps(st.add((r0 + r) * QB + 16), a[2 * r + 1]);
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
                let mut a = [_mm512_setzero_ps(); 2 * RB];
                for r in 0..RB {
                    a[2 * r] = _mm512_loadu_ps(acc.add((c0 + r) * QB));
                    a[2 * r + 1] = _mm512_loadu_ps(acc.add((c0 + r) * QB + 16));
                }
                for j in 0..rows {
                    let p0 = _mm512_loadu_ps(p.add(j * QB));
                    let p1 = _mm512_loadu_ps(p.add(j * QB + 16));
                    let w = vb.add(j * dh + c0);
                    for r in 0..RB {
                        let wv = _mm512_set1_ps(*w.add(r));
                        a[2 * r] = _mm512_fmadd_ps(wv, p0, a[2 * r]);
                        a[2 * r + 1] = _mm512_fmadd_ps(wv, p1, a[2 * r + 1]);
                    }
                }
                for r in 0..RB {
                    _mm512_storeu_ps(acc.add((c0 + r) * QB), a[2 * r]);
                    _mm512_storeu_ps(acc.add((c0 + r) * QB + 16), a[2 * r + 1]);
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
}
