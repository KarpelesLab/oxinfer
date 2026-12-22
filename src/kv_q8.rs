//! 8-bit KV caches (`kv_cache=q8`, `gpu_kv=q8`): every head row of keys or values (a position's
//! `hd` values of one KV head) as int8 codes with a half-precision scale per block of 32 values,
//! as ggml's `Q8_0` (1.0625 bytes a value against half's 2).
//!
//! **Layout.** A head row is [`row_bytes`] bytes: its `hd` codes, then its `hd / 32` scales
//! (little-endian half bits), then zeros up to a multiple of 8 bytes; a position holds its KV
//! heads' rows one after the other. The host's caches ([`crate::model::LayerCache`]) and the
//! CUDA copies (`cuda_decode.cu`'s `kv_q8_put` and readers) share it, so rows go between them as
//! they are.
//!
//! **Rounding.** A block's scale is `amax / 127` (IEEE division) rounded to the nearest half
//! (clamped to half's finite range); each code is `x / d` (`d` the half scale widened; IEEE
//! division) rounded to nearest even, clamped to +-127; a scale that is not positive (all
//! zeros, a NaN block) gives zero codes. The CUDA kernels round alike (`__fdiv_rn`, `rintf`),
//! so a row quantized by the host from a step's f32 rows holds the device's bits: whichever
//! path writes a row, it is the same. A value reads back as `code * d`, exact in f32 (an 8-bit
//! integer times a half).
//!
//! **CPU attention** ([`attend`]): every score is the dot product of the query with the key
//! widened (`code * d`), 16 lanes summed in a fixed tree, and every output the weighted sum of
//! the widened values in key order (a multiply then an add per key and column). The work is
//! split over groups of rows, key blocks and column blocks without changing any of those sums,
//! so a row's bits do not depend on the batch it came in: a verification pass, batched rows and
//! a prompt's tokens give the one-token steps' bits.

use crate::pool;

/// Values a scale covers.
pub(crate) const BLOCK: usize = 32;

/// Bytes of a head row of `hd` values: the codes, a half scale per [`BLOCK`], up to a multiple
/// of 8 (64: 72, 128: 136, 256: 272, 512: 544).
pub(crate) const fn row_bytes(hd: usize) -> usize {
    (hd + hd / 16).next_multiple_of(8)
}

/// Whether head rows of `hd` values can be held as q8 (whole blocks of 32).
pub(crate) fn fits(hd: usize) -> bool {
    hd > 0 && hd.is_multiple_of(BLOCK)
}

/// One block's scale (half bits) and codes into `q` (see the module docs).
#[inline(always)]
fn quant_block(x: &[f32], q: &mut [u8]) -> u16 {
    let mut a = x[0].abs();
    for &v in &x[1..] {
        // (`max` ignores a NaN, as the device's `fmaxf`.)
        a = a.max(v.abs());
    }
    // (Not `clamp`, which keeps a NaN: the device's `fminf(fmaxf(..))` takes it to -65504.)
    #[allow(clippy::manual_clamp)]
    let d = half::f16::from_f32((a / 127.0).max(-65504.0).min(65504.0));
    let df = d.to_f32();
    if df > 0.0 {
        for (o, &v) in q.iter_mut().zip(x) {
            #[allow(clippy::manual_clamp)]
            let c = (v / df).round_ties_even().max(-127.0).min(127.0);
            *o = c as i8 as u8;
        }
    } else {
        q.fill(0);
    }
    d.to_bits()
}

/// Head rows of `hd` f32 values (`src`, whole rows) into q8 rows (`dst`, [`row_bytes`] each).
pub(crate) fn quant_rows(dst: &mut [u8], src: &[f32], hd: usize) {
    let rb = row_bytes(hd);
    debug_assert!(fits(hd) && src.len().is_multiple_of(hd) && dst.len() == src.len() / hd * rb);
    for (o, s) in dst.chunks_exact_mut(rb).zip(src.chunks_exact(hd)) {
        let (codes, rest) = o.split_at_mut(hd);
        for (b, (q, x)) in codes
            .as_chunks_mut::<BLOCK>()
            .0
            .iter_mut()
            .zip(s.as_chunks::<BLOCK>().0)
            .enumerate()
        {
            let d = quant_block(x, q);
            rest[2 * b..2 * b + 2].copy_from_slice(&d.to_le_bytes());
        }
        rest[hd / 16..].fill(0);
    }
}

/// A q8 head row's scale of block `b`.
#[inline(always)]
fn scale(row: &[u8], hd: usize, b: usize) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([row[hd + 2 * b], row[hd + 2 * b + 1]])).to_f32()
}

/// A q8 head row widened into `out` (`hd` values, exact).
#[inline(always)]
pub(crate) fn dequant_row(row: &[u8], hd: usize, out: &mut [f32]) {
    for (b, (o, q)) in out[..hd]
        .as_chunks_mut::<BLOCK>()
        .0
        .iter_mut()
        .zip(row[..hd].as_chunks::<BLOCK>().0)
        .enumerate()
    {
        let d = scale(row, hd, b);
        for (o, &q) in o.iter_mut().zip(q) {
            *o = (q as i8 as f32) * d;
        }
    }
}

/// Q8 rows widened to f32 (whole head rows of `hd`).
pub(crate) fn dequant_rows(src: &[u8], hd: usize) -> Vec<f32> {
    let rb = row_bytes(hd);
    let mut o = vec![0f32; src.len() / rb * hd];
    for (o, r) in o.chunks_exact_mut(hd).zip(src.chunks_exact(rb)) {
        dequant_row(r, hd, o);
    }
    o
}

/// Head rows of f32 `src` appended to `dst` as q8 rows ([`quant_rows`]), by all threads when
/// there are many.
pub(crate) fn extend(dst: &mut Vec<u8>, src: &[f32], hd: usize) {
    let rb = row_bytes(hd);
    // Head rows a job.
    let chunk = ((1usize << 15) / hd).max(1);
    let rows = src.len() / hd;
    dst.reserve(rows * rb);
    let old = dst.len();
    let d = dst.spare_capacity_mut().as_mut_ptr() as usize;
    let job = |i: usize| {
        let a = i * chunk;
        let n = chunk.min(rows - a);
        // SAFETY: rows `a .. a + n` of the reserved spare capacity, written by this job only.
        let out = unsafe { std::slice::from_raw_parts_mut((d as *mut u8).add(a * rb), n * rb) };
        quant_rows(out, &src[a * hd..(a + n) * hd], hd);
    };
    if rows <= chunk {
        if rows > 0 {
            job(0);
        }
    } else {
        pool::run(rows.div_ceil(chunk), &job);
    }
    // SAFETY: every byte of the extension was written above.
    unsafe { dst.set_len(old + rows * rb) };
}

/// The keys and values of a q8 cache, `[len, n_kv]` head rows of [`row_bytes`] each.
#[derive(Clone, Copy)]
pub(crate) struct View<'a> {
    pub(crate) k: &'a [u8],
    pub(crate) v: &'a [u8],
    pub(crate) n_kv: usize,
    pub(crate) hd: usize,
}

impl<'a> View<'a> {
    #[inline(always)]
    fn at(&self, pos: usize, kvh: usize) -> usize {
        (pos * self.n_kv + kvh) * row_bytes(self.hd)
    }
    #[inline(always)]
    pub(crate) fn k_row(&self, pos: usize, kvh: usize) -> &'a [u8] {
        let o = self.at(pos, kvh);
        &self.k[o..o + row_bytes(self.hd)]
    }
    #[inline(always)]
    pub(crate) fn v_row(&self, pos: usize, kvh: usize) -> &'a [u8] {
        let o = self.at(pos, kvh);
        &self.v[o..o + row_bytes(self.hd)]
    }
}

/// A query row of [`attend`]: its query at `q` (`hd` floats of the queries), its keys `lo ..
/// hi`, its output at `o` (`hd` floats of the outputs).
#[derive(Clone, Copy, Debug)]
pub(crate) struct QRow {
    pub(crate) q: usize,
    pub(crate) o: usize,
    pub(crate) lo: usize,
    pub(crate) hi: usize,
}

/// Rows of [`attend`] (`rows`, a range of its list) over KV head `kvh` of the cache `kv`.
#[derive(Clone)]
pub(crate) struct Group<'a> {
    pub(crate) kv: View<'a>,
    pub(crate) kvh: usize,
    pub(crate) rows: std::ops::Range<usize>,
}

/// `q . k` with 16 lanes (lane `l` the products of dimensions `l mod 16` in order, a multiply
/// then an add), the lanes summed in a fixed tree: the same bits whatever the vector width.
#[inline(always)]
fn dot16(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    for (x, y) in a.as_chunks::<16>().0.iter().zip(b.as_chunks::<16>().0) {
        for l in 0..16 {
            acc[l] += x[l] * y[l];
        }
    }
    for w in [8, 4, 2, 1] {
        for l in 0..w {
            acc[l] += acc[l + w];
        }
    }
    acc[0]
}

/// Most head dimensions the stack buffers take.
const MAX_HD: usize = 1024;

#[derive(Clone, Copy)]
struct Ptr(*mut f32);
// SAFETY: tasks write disjoint parts (see each use).
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}
impl Ptr {
    #[inline(always)]
    fn get(self) -> *mut f32 {
        self.0
    }
}

/// Scores of the rows `rows` (whose score rows start at `soff[i]` of `sc`) for keys `j0 .. j1`
/// of the group: each key widened once, then dotted with every row that sees it.
///
/// # Safety
/// `sc` holds every row's `hi - lo` scores; no other task writes these (row, key) entries.
#[inline(always)]
unsafe fn scores_body(q: &[f32], g: &Group, rows: &[QRow], soff: &[usize], j0: usize, j1: usize, sc: Ptr) {
    let hd = g.kv.hd;
    let mut kb = [0f32; MAX_HD];
    let kb = &mut kb[..hd];
    for j in j0..j1 {
        dequant_row(g.kv.k_row(j, g.kvh), hd, kb);
        for (r, s) in rows.iter().zip(soff) {
            if r.lo <= j && j < r.hi {
                let d = dot16(&q[r.q..r.q + hd], kb);
                // SAFETY: per the contract.
                unsafe { *sc.get().add(s + j - r.lo) = d };
            }
        }
    }
}

/// The outputs of up to `R` rows over column block `cb` (32 columns): `sum_j w_j v_j` from
/// zero in key order, a multiply then an add per key and column.
///
/// # Safety
/// `sc` holds the rows' weights; `out` the rows' outputs, of which no other task writes these
/// columns.
#[inline(always)]
unsafe fn values_body<const R: usize>(g: &Group, rows: &[QRow], soff: &[usize], cb: usize, sc: Ptr, out: Ptr) {
    let hd = g.kv.hd;
    let c0 = cb * BLOCK;
    let lo = rows.iter().map(|r| r.lo).min().unwrap_or(0);
    let hi = rows.iter().map(|r| r.hi).max().unwrap_or(0);
    let mut acc = [[0f32; BLOCK]; R];
    let mut v = [0f32; BLOCK];
    for j in lo..hi {
        let row = g.kv.v_row(j, g.kvh);
        let d = scale(row, hd, cb);
        for (o, &c) in v.iter_mut().zip(&row[c0..c0 + BLOCK]) {
            *o = (c as i8 as f32) * d;
        }
        for i in 0..R {
            let r = rows[i];
            if r.lo <= j && j < r.hi {
                // SAFETY: the row's weights (per the contract).
                let w = unsafe { *sc.get().add(soff[i] + j - r.lo) };
                for (a, &x) in acc[i].iter_mut().zip(&v) {
                    *a += w * x;
                }
            }
        }
    }
    for i in 0..R {
        // SAFETY: per the contract.
        unsafe { std::ptr::copy_nonoverlapping(acc[i].as_ptr(), out.get().add(rows[i].o + c0), BLOCK) };
    }
}

/// [`values_body`] for any number of rows (in chunks of 4).
///
/// # Safety
/// As [`values_body`].
#[inline(always)]
unsafe fn values_rows(g: &Group, rows: &[QRow], soff: &[usize], cb: usize, sc: Ptr, out: Ptr) {
    let mut i = 0;
    while i < rows.len() {
        let n = (rows.len() - i).min(4);
        let (r, s) = (&rows[i..i + n], &soff[i..i + n]);
        // SAFETY: per the contract.
        unsafe {
            match n {
                4 => values_body::<4>(g, r, s, cb, sc, out),
                3 => values_body::<3>(g, r, s, cb, sc, out),
                2 => values_body::<2>(g, r, s, cb, sc, out),
                _ => values_body::<1>(g, r, s, cb, sc, out),
            }
        }
        i += n;
    }
}

/// The phases of [`attend`] compiled for each instruction set (the same Rust, so the same bits:
/// no contraction into fused multiply-adds, no reordering).
macro_rules! phases {
    ($score:ident, $values:ident $(, $feat:literal)?) => {
        $(#[target_feature(enable = $feat)])?
        unsafe fn $score(q: &[f32], g: &Group, rows: &[QRow], soff: &[usize], j0: usize, j1: usize, sc: Ptr) {
            // SAFETY: per `scores_body`.
            unsafe { scores_body(q, g, rows, soff, j0, j1, sc) }
        }
        $(#[target_feature(enable = $feat)])?
        unsafe fn $values(g: &Group, rows: &[QRow], soff: &[usize], cb: usize, sc: Ptr, out: Ptr) {
            // SAFETY: per `values_body`.
            unsafe { values_rows(g, rows, soff, cb, sc, out) }
        }
    };
}
phases!(scores_plain, values_plain);
#[cfg(target_arch = "x86_64")]
phases!(scores_avx512, values_avx512, "avx512f,avx2,fma");
#[cfg(target_arch = "x86_64")]
phases!(scores_avx2, values_avx2, "avx2,fma");

/// See [`scores_body`].
///
/// # Safety
/// As [`scores_body`].
unsafe fn scores(q: &[f32], g: &Group, rows: &[QRow], soff: &[usize], j0: usize, j1: usize, sc: Ptr) {
    // SAFETY: the instruction sets were detected; per the contract.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if crate::kernels::simd::avx512() {
            return scores_avx512(q, g, rows, soff, j0, j1, sc);
        } else if crate::kernels::simd::avx2() {
            return scores_avx2(q, g, rows, soff, j0, j1, sc);
        }
        scores_plain(q, g, rows, soff, j0, j1, sc)
    }
}

/// See [`values_body`].
///
/// # Safety
/// As [`values_body`].
unsafe fn values(g: &Group, rows: &[QRow], soff: &[usize], cb: usize, sc: Ptr, out: Ptr) {
    // SAFETY: the instruction sets were detected; per the contract.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if crate::kernels::simd::avx512() {
            return values_avx512(g, rows, soff, cb, sc, out);
        } else if crate::kernels::simd::avx2() {
            return values_avx2(g, rows, soff, cb, sc, out);
        }
        values_plain(g, rows, soff, cb, sc, out)
    }
}

/// Keys from which a group's rows take the three phases over all threads (key blocks, rows,
/// column blocks) rather than a task per group: the same bits either way.
const SPLIT_MIN_KEYS: usize = 1024;
/// Keys a task of the score phase.
const KEY_BLOCK: usize = 256;

thread_local! {
    /// The scores of the last call, kept (megabytes at long contexts, mapped and unmapped at
    /// every layer otherwise).
    static SCORES: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Attention of the query rows `rows` (of `q`) over their groups' q8 caches into `out`: per row
/// the softmax of its scores over keys `lo .. hi` (`crate::kernels::softmax_inplace`) times the
/// values, an empty range giving zeros. Queries are scaled already. Every row's bits are its
/// own, whatever the other rows and groups (see the module docs).
pub(crate) fn attend(q: &[f32], groups: &[Group], rows: &[QRow], out: &mut [f32]) {
    let Some(hd) = groups.first().map(|g| g.kv.hd) else { return };
    assert!(fits(hd) && hd <= MAX_HD, "q8 attention over head rows of {hd}");
    debug_assert!(groups.iter().all(|g| g.kv.hd == hd));
    for r in rows {
        assert!(r.q + hd <= q.len() && r.o + hd <= out.len() && r.lo <= r.hi);
    }
    let mut soff = Vec::with_capacity(rows.len() + 1);
    soff.push(0usize);
    for r in rows {
        soff.push(soff.last().unwrap() + (r.hi - r.lo));
    }
    let total = soff[rows.len()];
    let mut sc = SCORES.with(|s| std::mem::take(&mut *s.borrow_mut()));
    if sc.len() < total {
        sc.resize(total, 0.0);
    }
    let sp = Ptr(sc.as_mut_ptr());
    let op = Ptr(out.as_mut_ptr());
    let span = |g: &Group| {
        let rs = &rows[g.rows.clone()];
        let lo = rs.iter().map(|r| r.lo).min().unwrap_or(0);
        (lo, rs.iter().map(|r| r.hi).max().unwrap_or(0).max(lo))
    };
    let cbs = hd / BLOCK;
    let threads = pool::threads();
    let widest = groups.iter().map(|g| span(g).1 - span(g).0).max().unwrap_or(0);
    // Every row's weights after its scores.
    let softmax = |i: usize| {
        let n = rows[i].hi - rows[i].lo;
        // SAFETY: row i's own scores.
        let row = unsafe { std::slice::from_raw_parts_mut(sp.get().add(soff[i]), n) };
        crate::kernels::softmax_inplace(row);
    };
    if groups.len() >= threads || widest < SPLIT_MIN_KEYS {
        // A task per group: its scores, weights and values in turn.
        pool::run(groups.len(), &|gi| {
            let g = &groups[gi];
            let (lo, hi) = span(g);
            let (rs, so) = (&rows[g.rows.clone()], &soff[g.rows.clone()]);
            // SAFETY: the group's rows' scores and outputs are its own.
            unsafe { scores(q, g, rs, so, lo, hi, sp) };
            g.rows.clone().for_each(softmax);
            for cb in 0..cbs {
                // SAFETY: as above.
                unsafe { values(g, rs, so, cb, sp, op) };
            }
        });
    } else {
        // Scores over blocks of keys, weights per row, values per column block and 4 rows.
        let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
        for (gi, g) in groups.iter().enumerate() {
            let (lo, hi) = span(g);
            for j0 in (lo..hi).step_by(KEY_BLOCK) {
                tasks.push((gi, j0, (j0 + KEY_BLOCK).min(hi)));
            }
        }
        pool::run(tasks.len(), &|i| {
            let (gi, j0, j1) = tasks[i];
            let g = &groups[gi];
            // SAFETY: (row, key) entries of keys j0 .. j1 are this task's.
            unsafe { scores(q, g, &rows[g.rows.clone()], &soff[g.rows.clone()], j0, j1, sp) };
        });
        pool::run(rows.len(), &softmax);
        let mut vt: Vec<(usize, usize, usize)> = Vec::new();
        for (gi, g) in groups.iter().enumerate() {
            for cb in 0..cbs {
                for r0 in g.rows.clone().step_by(4) {
                    vt.push((gi, cb, r0));
                }
            }
        }
        pool::run(vt.len(), &|i| {
            let (gi, cb, r0) = vt[i];
            let r1 = (r0 + 4).min(groups[gi].rows.end);
            // SAFETY: the rows' columns of block cb are this task's.
            unsafe { values(&groups[gi], &rows[r0..r1], &soff[r0..r1], cb, sp, op) };
        });
    }
    SCORES.with(|s| *s.borrow_mut() = sc);
}

/// Tokens a group of a prompt's rows (with the query heads of one KV head): the keys widened
/// once for all of them.
pub(crate) const PROMPT_TOKENS: usize = 8;

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) % 20001) as f32 / 1000.0 - 10.0
    }

    /// Rows round to the nearest code of the half scale of their block's largest magnitude,
    /// and widen back within half a step; zeros, NaNs and huge values give the device's codes.
    #[test]
    fn rounding() {
        let hd = 64;
        let mut seed = 3u64;
        let mut x: Vec<f32> = (0..hd * 3).map(|_| rnd(&mut seed)).collect();
        x[64..96].fill(0.0);
        x[96] = f32::NAN;
        x[128] = 1e30;
        x[129] = -3.0;
        let mut q = vec![0u8; 3 * row_bytes(hd)];
        quant_rows(&mut q, &x, hd);
        assert_eq!(row_bytes(hd), 72);
        let back = dequant_rows(&q, hd);
        for b in 0..2 {
            let blk = &x[32 * b..32 * b + 32];
            let a = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = half::f16::from_f32(a / 127.0).to_f32();
            for i in 0..32 {
                assert!((back[32 * b + i] - blk[i]).abs() <= d * 0.5 + 1e-6);
            }
        }
        assert!(back[64..96].iter().all(|&v| v == 0.0));
        // The NaN's block: the others' largest sets the scale, the NaN takes -127.
        assert_eq!(q[72 + 32] as i8, -127);
        // 1e30's scale is half's largest; -3 is a code of 0 at that scale.
        assert_eq!(
            half::f16::from_bits(u16::from_le_bytes([q[144 + 64], q[144 + 65]])).to_f32(),
            65504.0
        );
        assert_eq!(q[144] as i8, 127);
        assert_eq!(q[145], 0);
        // Padding is zero.
        assert!(q[64 + 4..72].iter().all(|&b| b == 0));
    }

    /// A reference in f64 over the widened rows.
    fn reference(q: &[f32], kv: &View, kvh: usize, lo: usize, hi: usize) -> Vec<f64> {
        let hd = kv.hd;
        let mut k = vec![0f32; hd];
        let mut s: Vec<f64> = (lo..hi)
            .map(|j| {
                dequant_row(kv.k_row(j, kvh), hd, &mut k);
                q.iter().zip(&k).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>()
            })
            .collect();
        let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = s
            .iter_mut()
            .map(|x| {
                *x = (*x - m).exp();
                *x
            })
            .sum();
        let mut o = vec![0f64; hd];
        let mut v = vec![0f32; hd];
        for (jj, j) in (lo..hi).enumerate() {
            dequant_row(kv.v_row(j, kvh), hd, &mut v);
            for c in 0..hd {
                o[c] += s[jj] / z * v[c] as f64;
            }
        }
        o
    }

    /// Every row's output is its reference's, and the same bits whether it runs alone, with
    /// other rows in its group, in a task per group or over the three phases.
    #[test]
    fn rows_alone_or_together() {
        for (hd, n_kv, rep, len) in [(64, 2, 4, 300), (128, 8, 4, 2100), (256, 1, 2, 1500), (512, 2, 1, 40)] {
            let mut seed = hd as u64 * 7 + len as u64;
            let rb = row_bytes(hd);
            let kf: Vec<f32> = (0..len * n_kv * hd).map(|_| rnd(&mut seed) * 0.2).collect();
            let vf: Vec<f32> = (0..len * n_kv * hd).map(|_| rnd(&mut seed)).collect();
            let (mut k, mut v) = (vec![0u8; len * n_kv * rb], vec![0u8; len * n_kv * rb]);
            quant_rows(&mut k, &kf, hd);
            quant_rows(&mut v, &vf, hd);
            let kv = View { k: &k, v: &v, n_kv, hd };
            let nh = n_kv * rep;
            let t = 5;
            let qs: Vec<f32> = (0..t * nh * hd).map(|_| rnd(&mut seed) * 0.05).collect();
            // All tokens together: token ti sees len - t + ti + 1 keys.
            let mut rows = Vec::new();
            let mut groups = Vec::new();
            for kvh in 0..n_kv {
                let r0 = rows.len();
                for ti in 0..t {
                    for r in 0..rep {
                        let o = (ti * nh + kvh * rep + r) * hd;
                        rows.push(QRow {
                            q: o,
                            o,
                            lo: if hd == 64 { ti * 7 } else { 0 },
                            hi: len - t + ti + 1,
                        });
                    }
                }
                groups.push(Group {
                    kv,
                    kvh,
                    rows: r0..rows.len(),
                });
            }
            let mut all = vec![f32::NAN; t * nh * hd];
            attend(&qs, &groups, &rows, &mut all);
            // Each row alone.
            for (gi, g) in groups.iter().enumerate() {
                for ri in g.rows.clone() {
                    let r = rows[ri];
                    let mut one = vec![0f32; t * nh * hd];
                    attend(&qs, &[Group { kv, kvh: gi, rows: 0..1 }], &[r], &mut one);
                    let (a, b) = (&all[r.o..r.o + hd], &one[r.o..r.o + hd]);
                    assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "hd {hd} row {ri}");
                    let want = reference(&qs[r.q..r.q + hd], &kv, gi, r.lo, r.hi);
                    for c in 0..hd {
                        assert!(
                            (a[c] as f64 - want[c]).abs() < 2e-5 * (1.0 + want[c].abs()),
                            "{} vs {}",
                            a[c],
                            want[c]
                        );
                    }
                }
            }
        }
    }
}
