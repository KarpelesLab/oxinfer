//! Decode attention for query heads that share their key / value rows (grouped-query attention's
//! groups, the single key-value head of multi-query attention, an MLA latent cache).
//!
//! The per-head kernels this replaces gave each (query, head) its own task, so a key / value row
//! shared by `g` heads was read `g` times, and a decode step with few key-value heads had few
//! tasks. Here one step runs in three parallel phases, each reading every shared row once:
//!
//! 1. scores: tasks over blocks of key positions (every unit's keys there, a contiguous stretch
//!    of a cache), each scoring its keys against every head that shares them ([`dots`]: one load
//!    of a key serves up to 8 heads);
//! 2. weights: per (unit, head) the caller's softmax over the whole score row;
//! 3. values: tasks over column slices of the value width (and blocks of heads), each
//!    accumulating its heads' output slices over all keys in order ([`weighted_rows`]: a value
//!    slice loaded once serves 4 heads).
//!
//! The arithmetic of every (query, head) is unchanged from the per-head kernels: the same dot
//! products (8 lanes, summed in the same order), the same softmax, and outputs accumulated `o +=
//! w_j v_j` element by element in key order (a column slice does not reorder a sum). So results
//! are bit-identical to them, for any number of queries in the pass: a speculative verification
//! pass gives each token the bits of a one-token step. (A single-pass online softmax, as in
//! flash-decoding kernels, would rescale partial sums and change the bits.)

#[cfg(test)]
use crate::kernels::axpy;
use crate::kernels::{KvElem, dot_kv};
use crate::pool;
use std::ops::Range;

#[cfg(target_arch = "aarch64")]
#[path = "attn_index_neon.rs"]
pub(crate) mod index;
#[cfg(target_arch = "x86_64")]
#[path = "attn_index_x86.rs"]
pub(crate) mod index;
#[path = "attn_top.rs"]
pub(crate) mod top;

/// `out[g] = dot(q[g], k)` for every row of `q`, bit for bit [`dot`], with `k` loaded once per 8
/// rows.
#[inline]
pub(crate) fn dots<T: KvElem>(q: &[&[f32]], k: &[T], out: &mut [f32]) {
    debug_assert_eq!(q.len(), out.len());
    let mut g = 0;
    while g + 8 <= q.len() {
        out[g..g + 8].copy_from_slice(&dot_n::<T, 8>(q[g..g + 8].try_into().unwrap(), k));
        g += 8;
    }
    if g + 4 <= q.len() {
        out[g..g + 4].copy_from_slice(&dot_n::<T, 4>(q[g..g + 4].try_into().unwrap(), k));
        g += 4;
    }
    if g + 2 <= q.len() {
        out[g..g + 2].copy_from_slice(&dot_n::<T, 2>(q[g..g + 2].try_into().unwrap(), k));
        g += 2;
    }
    if g < q.len() {
        out[g] = dot_kv(q[g], k);
    }
}

/// `G` dot products against one `k`, each with [`dot`]'s 8 lanes and summation order.
#[inline(always)]
fn dot_n<T: KvElem, const G: usize>(q: &[&[f32]; G], k: &[T]) -> [f32; G] {
    let n = k.len();
    let (kc, _) = k.as_chunks::<8>();
    let qp: [*const [f32; 8]; G] = std::array::from_fn(|g| {
        assert_eq!(q[g].len(), n);
        q[g].as_ptr() as *const [f32; 8]
    });
    let acc = lanes::<T, G>(&qp, kc);
    std::array::from_fn(|g| {
        let mut s = acc[g].iter().sum::<f32>();
        for i in kc.len() * 8..n {
            s += q[g][i] * k[i].f32();
        }
        s
    })
}

/// Whether the NEON kernels take `T` (f32, or f16 widened by FCVTL); other value types keep
/// the portable loops.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn neon_kv<T: KvElem>() -> bool {
    T::F32 || std::any::TypeId::of::<T>() == std::any::TypeId::of::<half::f16>()
}

/// 4 values from `p`, widened (exactly).
///
/// # Safety
/// [`neon_kv`] holds for `T`; `p` covers 4 values.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn ld4<T: KvElem>(p: *const T) -> std::arch::aarch64::float32x4_t {
    // SAFETY: per the contract (T is f32 when `T::F32`, else f16).
    unsafe {
        if T::F32 {
            std::arch::aarch64::vld1q_f32(p as *const f32)
        } else {
            crate::kernels::simd::f16x4_to_f32(p as *const u16)
        }
    }
}

/// The 8 lane sums `acc[g][j] = sum_i q[g][8 i + j] k[8 i + j]` (in order of `i`, a multiply
/// then an add, as [`dot`]); every `qp[g]` points to `kc.len()` chunks.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn lanes<T: KvElem, const G: usize>(qp: &[*const [f32; 8]; G], kc: &[[T; 8]]) -> [[f32; 8]; G] {
    use std::arch::aarch64::*;
    if !neon_kv::<T>() {
        return lanes_portable(qp, kc);
    }
    // SAFETY: NEON is baseline on aarch64; T is f32 or f16 (checked); the pointers cover
    // `kc.len()` chunks (caller).
    unsafe {
        let z = vdupq_n_f32(0.0);
        let mut lo = [z; G];
        let mut hi = [z; G];
        for (i, k8) in kc.iter().enumerate() {
            let k0 = ld4(k8.as_ptr());
            let k1 = ld4(k8.as_ptr().add(4));
            for g in 0..G {
                let qg = qp[g].add(i) as *const f32;
                lo[g] = vaddq_f32(lo[g], vmulq_f32(vld1q_f32(qg), k0));
                hi[g] = vaddq_f32(hi[g], vmulq_f32(vld1q_f32(qg.add(4)), k1));
            }
        }
        std::array::from_fn(|g| {
            let mut a = [0f32; 8];
            vst1q_f32(a.as_mut_ptr(), lo[g]);
            vst1q_f32(a.as_mut_ptr().add(4), hi[g]);
            a
        })
    }
}

/// [`lanes`] with AVX2: one register per head, a multiply then an add (no FMA), so the lane sums
/// are the scalar ones bit for bit.
///
/// # Safety
/// The CPU has AVX2; every `qp[g]` covers `kc.len()` chunks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn lanes_avx2<T: KvElem, const G: usize>(qp: &[*const [f32; 8]; G], kc: &[[T; 8]]) -> [[f32; 8]; G] {
    use std::arch::x86_64::*;
    // SAFETY: per the contract.
    unsafe {
        let mut acc = [_mm256_setzero_ps(); G];
        for (i, k8) in kc.iter().enumerate() {
            let k = T::ld8(k8.as_ptr());
            for g in 0..G {
                acc[g] = _mm256_add_ps(acc[g], _mm256_mul_ps(_mm256_loadu_ps(qp[g].add(i) as *const f32), k));
            }
        }
        std::array::from_fn(|g| {
            let mut a = [0f32; 8];
            _mm256_storeu_ps(a.as_mut_ptr(), acc[g]);
            a
        })
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn lanes<T: KvElem, const G: usize>(qp: &[*const [f32; 8]; G], kc: &[[T; 8]]) -> [[f32; 8]; G] {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::simd::avx2() {
        // SAFETY: AVX2 was detected; every `qp[g]` covers `kc.len()` chunks (caller).
        return unsafe { lanes_avx2(qp, kc) };
    }
    lanes_portable(qp, kc)
}

#[inline(always)]
fn lanes_portable<T: KvElem, const G: usize>(qp: &[*const [f32; 8]; G], kc: &[[T; 8]]) -> [[f32; 8]; G] {
    let mut acc = [[0f32; 8]; G];
    for (i, k8) in kc.iter().enumerate() {
        for g in 0..G {
            // SAFETY: every `qp[g]` covers `kc.len()` chunks (caller).
            let q8 = unsafe { &*qp[g].add(i) };
            for j in 0..8 {
                acc[g][j] += q8[j] * k8[j].f32();
            }
        }
    }
    acc
}

/// Scores of the query rows `q` against `key(j)` for `j` in `keys`, into `out` (`[q.len()][
/// keys.len()]`), each times `scale` when given: per block of 8 heads the block's keys are
/// walked, so both stay in the nearest cache.
pub(crate) fn score_rows<'k, T: KvElem>(
    q: &[&[f32]],
    keys: Range<usize>,
    key: &dyn Fn(usize) -> &'k [T],
    scale: Option<f32>,
    out: &mut [f32],
) {
    let len = keys.len();
    #[cfg(target_arch = "x86_64")]
    let done = if crate::kernels::simd::avx512() {
        // SAFETY: AVX-512F (and so AVX2 and F16C) was detected.
        unsafe { score_rows_avx512(q, keys.clone(), key, scale, out) }
    } else {
        0
    };
    // SAFETY: NEON is baseline on aarch64.
    #[cfg(target_arch = "aarch64")]
    let done = unsafe { score_rows_neon(q, keys.clone(), key, scale, out) };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let done = 0;
    let mut s = [0f32; 8];
    for (b, qb) in q.chunks(8).enumerate() {
        for (jj, j) in keys.clone().enumerate().skip(done) {
            let k = key(j);
            dots(qb, k, &mut s[..qb.len()]);
            for (h, &v) in s[..qb.len()].iter().enumerate() {
                out[(b * 8 + h) * len + jj] = match scale {
                    Some(f) => v * f,
                    None => v,
                };
            }
        }
    }
}

/// Keys of one tile of [`score_key_tile`] (a register of f32 lanes).
#[cfg(target_arch = "x86_64")]
pub(crate) const TILE_KEYS: usize = 16;
/// Keys of one tile of [`score_key_tile`] (a register of f32 lanes).
#[cfg(target_arch = "aarch64")]
pub(crate) const TILE_KEYS: usize = 4;

/// Whether [`transpose_key_tile`] and [`score_key_tile`] take keys of `T` on this CPU (x86-64:
/// AVX-512F; aarch64: f32 and f16 keys).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[cfg_attr(target_arch = "x86_64", allow(clippy::extra_unused_type_parameters))]
pub(crate) fn key_tiles<T: KvElem>() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        crate::kernels::simd::avx512()
    }
    #[cfg(target_arch = "aarch64")]
    {
        neon_kv::<T>()
    }
}

/// `[key][lane]` to `[lane][key]` (4 x 4).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn transpose4x4(a: [std::arch::aarch64::float32x4_t; 4]) -> [std::arch::aarch64::float32x4_t; 4] {
    use std::arch::aarch64::*;
    // SAFETY: NEON is baseline.
    unsafe {
        let (t0, t1) = (vtrn1q_f32(a[0], a[1]), vtrn2q_f32(a[0], a[1]));
        let (t2, t3) = (vtrn1q_f32(a[2], a[3]), vtrn2q_f32(a[2], a[3]));
        let d = |x: float32x4_t| vreinterpretq_f64_f32(x);
        let f = |x: float64x2_t| vreinterpretq_f32_f64(x);
        [
            f(vtrn1q_f64(d(t0), d(t2))),
            f(vtrn1q_f64(d(t1), d(t3))),
            f(vtrn2q_f64(d(t0), d(t2))),
            f(vtrn2q_f64(d(t1), d(t3))),
        ]
    }
}

/// The `nk` (up to 4) key rows `key(0..nk)` of `hd` values (a multiple of 8) transposed for
/// [`score_key_tile`]: `kt[e * 4 + k]` is element `e` of key `k`, widened (exactly), and zero for
/// the keys past `nk`.
///
/// # Safety
/// [`key_tiles`] holds for `T`; every key row is `hd` long and `kt` holds `4 * hd` values.
#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn transpose_key_tile<'k, T: KvElem>(key: &dyn Fn(usize) -> &'k [T], nk: usize, hd: usize, kt: *mut f32) {
    use std::arch::aarch64::*;
    debug_assert!(nk <= TILE_KEYS && hd.is_multiple_of(8));
    let rows: [*const T; TILE_KEYS] = std::array::from_fn(|k| if k < nk { key(k).as_ptr() } else { std::ptr::null() });
    // SAFETY: per the contract; rows past `nk` are zeros.
    unsafe {
        for e0 in (0..hd).step_by(4) {
            let a: [float32x4_t; 4] = std::array::from_fn(|k| if k < nk { ld4(rows[k].add(e0)) } else { vdupq_n_f32(0.0) });
            for (m, v) in transpose4x4(a).into_iter().enumerate() {
                vst1q_f32(kt.add((e0 + m) * TILE_KEYS), v);
            }
        }
    }
}

/// `out[r][k] = dot(q[r], key k)` for the `nk` keys of a tile transposed by
/// [`transpose_key_tile`], every row of `q` (`hd` values each), bit for bit [`dot`]: lane `j` of
/// `dot`'s eight partial sums is a register of the 4 keys' (a multiply by the query's element,
/// then an add, for every element `8 i + j` in order of `i`), and the eight are added in lane
/// order. Two rows at a time share each load of the tile.
///
/// # Safety
/// `kt` is a tile of `hd` (a multiple of 8) elements, every `q[r]` covers `hd` values and every
/// `out[r]` `nk` scores.
#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn score_key_tile(q: &[*const f32], hd: usize, kt: *const f32, nk: usize, out: &[*mut f32]) {
    use std::arch::aarch64::*;
    debug_assert!(q.len() == out.len() && hd.is_multiple_of(8) && nk <= TILE_KEYS);
    #[inline(always)]
    unsafe fn rows<const R: usize>(q: &[*const f32], hd: usize, kt: *const f32, nk: usize, out: &[*mut f32]) {
        // SAFETY: per [`score_key_tile`]'s contract.
        unsafe {
            let mut acc = [[vdupq_n_f32(0.0); 8]; R];
            for i in 0..hd / 8 {
                let qv: [[float32x4_t; 2]; R] = std::array::from_fn(|r| [vld1q_f32(q[r].add(8 * i)), vld1q_f32(q[r].add(8 * i + 4))]);
                let k = kt.add(8 * i * TILE_KEYS);
                macro_rules! lane {
                    ($j:literal, $h:literal, $l:literal) => {
                        let kv = vld1q_f32(k.add($j * TILE_KEYS));
                        for r in 0..R {
                            acc[r][$j] = vaddq_f32(acc[r][$j], vmulq_laneq_f32::<$l>(kv, qv[r][$h]));
                        }
                    };
                }
                lane!(0, 0, 0);
                lane!(1, 0, 1);
                lane!(2, 0, 2);
                lane!(3, 0, 3);
                lane!(4, 1, 0);
                lane!(5, 1, 1);
                lane!(6, 1, 2);
                lane!(7, 1, 3);
            }
            for r in 0..R {
                let mut s = acc[r][0];
                for a in &acc[r][1..] {
                    s = vaddq_f32(s, *a);
                }
                if nk >= TILE_KEYS {
                    vst1q_f32(out[r], s);
                } else {
                    let mut v = [0f32; TILE_KEYS];
                    vst1q_f32(v.as_mut_ptr(), s);
                    std::ptr::copy_nonoverlapping(v.as_ptr(), out[r], nk);
                }
            }
        }
    }
    let mut r = 0;
    // SAFETY: per the contract.
    unsafe {
        // (Two rows: three take 24 of the 32 registers for their sums and spill; 256 tokens
        // after 4096 on a DGX Spark, 8 threads: 47 ms with three, 41 with two.)
        while r + 2 <= q.len() {
            rows::<2>(&q[r..], hd, kt, nk, &out[r..]);
            r += 2;
        }
        if r < q.len() {
            rows::<1>(&q[r..], hd, kt, nk, &out[r..]);
        }
    }
}

/// The `nk` (up to 16) key rows `key(0..nk)` of `hd` values (a multiple of 8) transposed for
/// [`score_key_tile`]: `kt[e * 16 + k]` is element `e` of key `k`, widened (exactly), and zero for
/// the keys past `nk`.
///
/// # Safety
/// The CPU has AVX-512F (and so AVX2 and F16C); every key row is `hd` long and `kt` holds
/// `16 * hd` values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,f16c")]
pub(crate) unsafe fn transpose_key_tile<'k, T: KvElem>(key: &dyn Fn(usize) -> &'k [T], nk: usize, hd: usize, kt: *mut f32) {
    use std::arch::x86_64::*;
    debug_assert!(nk <= TILE_KEYS && hd.is_multiple_of(8));
    // SAFETY: per the contract; rows past `nk` are zeros.
    unsafe {
        let z = _mm256_setzero_ps();
        let rows: [*const T; TILE_KEYS] = std::array::from_fn(|k| if k < nk { key(k).as_ptr() } else { std::ptr::null() });
        // Lane permutations of the three rounds below (`idx < 16` the first register's lane).
        const fn idx(round: usize, out: usize) -> [i32; 16] {
            let mut v = [0i32; 16];
            let mut l = 0;
            while l < 16 {
                v[l] = match round {
                    // Keys 4m..4m+3, elements 4h..4h+3 (lane = key * 4 + element) from the
                    // registers of keys 4m, 4m+1 and 4m+2, 4m+3 (lane = key % 2 * 8 + element).
                    0 => ((l / 4) / 2 * 16 + (l / 4) % 2 * 8 + 4 * out + l % 4) as i32,
                    // Keys 8n..8n+7, elements 2g, 2g+1 (lane = key * 2 + element).
                    1 => ((l / 2) / 4 * 16 + (l / 2) % 4 * 4 + 2 * out + l % 2) as i32,
                    // Keys 0..15 of element `e` (lane = key).
                    _ => (l / 8 * 16 + l % 8 * 2 + out) as i32,
                };
                l += 1;
            }
            v
        }
        let ld = |i: [i32; 16]| _mm512_loadu_si512(i.as_ptr() as *const __m512i);
        let (a0, a1, b0, b1, c0, c1) = (
            ld(idx(0, 0)),
            ld(idx(0, 1)),
            ld(idx(1, 0)),
            ld(idx(1, 1)),
            ld(idx(2, 0)),
            ld(idx(2, 1)),
        );
        for e0 in (0..hd).step_by(8) {
            // 8 elements of every key (two keys a register), then a 16 x 8 -> 8 x 16
            // transposition in three rounds of two-register permutes.
            let row = |k: usize| if k < nk { T::ld8(rows[k].add(e0)) } else { z };
            let zk: [__m512; 8] = std::array::from_fn(|k| {
                let lo = _mm512_castps256_ps512(row(2 * k));
                _mm512_castpd_ps(_mm512_insertf64x4::<1>(_mm512_castps_pd(lo), _mm256_castps_pd(row(2 * k + 1))))
            });
            let y: [[__m512; 2]; 4] = std::array::from_fn(|m| {
                [
                    _mm512_permutex2var_ps(zk[2 * m], a0, zk[2 * m + 1]),
                    _mm512_permutex2var_ps(zk[2 * m], a1, zk[2 * m + 1]),
                ]
            });
            for h in 0..2 {
                for g in 0..2 {
                    let (bi, x) = if g == 0 { (b0, 0) } else { (b1, 1) };
                    let x0 = _mm512_permutex2var_ps(y[0][h], bi, y[1][h]);
                    let x1 = _mm512_permutex2var_ps(y[2][h], bi, y[3][h]);
                    let e = e0 + 4 * h + 2 * x;
                    _mm512_storeu_ps(kt.add(e * TILE_KEYS), _mm512_permutex2var_ps(x0, c0, x1));
                    _mm512_storeu_ps(kt.add((e + 1) * TILE_KEYS), _mm512_permutex2var_ps(x0, c1, x1));
                }
            }
        }
    }
}

/// `out[r][k] = dot(q[r], key k)` for the `nk` keys of a tile transposed by
/// [`transpose_key_tile`], every row of `q` (`hd` values each), bit for bit [`dot`]: lane `j` of
/// `dot`'s eight partial sums is a register of the 16 keys' (a multiply then an add for every
/// element `8 i + j`, in order of `i`), and the eight are added in lane order. Three rows at a
/// time share each load of the tile.
///
/// # Safety
/// The CPU has AVX-512F; `kt` is a tile of `hd` (a multiple of 8) elements, every `q[r]` covers
/// `hd` values and every `out[r]` `nk` scores.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,f16c")]
pub(crate) unsafe fn score_key_tile(q: &[*const f32], hd: usize, kt: *const f32, nk: usize, out: &[*mut f32]) {
    use std::arch::x86_64::*;
    debug_assert!(q.len() == out.len() && hd.is_multiple_of(8) && nk <= TILE_KEYS);
    #[inline(always)]
    unsafe fn rows<const R: usize>(q: &[*const f32], hd: usize, kt: *const f32, nk: usize, out: &[*mut f32]) {
        // SAFETY: per [`score_key_tile`]'s contract.
        unsafe {
            let mut acc = [[_mm512_setzero_ps(); 8]; R];
            for i in 0..hd / 8 {
                for j in 0..8 {
                    let e = 8 * i + j;
                    let kv = _mm512_loadu_ps(kt.add(e * TILE_KEYS));
                    for r in 0..R {
                        acc[r][j] = _mm512_add_ps(acc[r][j], _mm512_mul_ps(_mm512_set1_ps(*q[r].add(e)), kv));
                    }
                }
            }
            let mask: __mmask16 = if nk >= TILE_KEYS { 0xFFFF } else { (1u16 << nk) - 1 };
            for r in 0..R {
                let mut s = acc[r][0];
                for a in &acc[r][1..] {
                    s = _mm512_add_ps(s, *a);
                }
                _mm512_mask_storeu_ps(out[r], mask, s);
            }
        }
    }
    let mut r = 0;
    // SAFETY: per the contract.
    unsafe {
        while r + 3 <= q.len() {
            rows::<3>(&q[r..], hd, kt, nk, &out[r..]);
            r += 3;
        }
        match q.len() - r {
            2 => rows::<2>(&q[r..], hd, kt, nk, &out[r..]),
            1 => rows::<1>(&q[r..], hd, kt, nk, &out[r..]),
            _ => {}
        }
    }
}

/// The whole groups of 16 keys of [`score_rows`] with AVX-512, in the same bits; returns the
/// keys done (the rest is the caller's). Two keys share a register (8 lanes each, every lane the
/// multiply then add of [`dot`] in the same order), two heads at a time; the 8 lane sums of 16
/// keys are then transposed so that adding the lanes in order (`dot`'s `iter().sum()`) runs on
/// 16 keys at once and the scores are stored whole, where the 8-lane kernel ([`dots`]) sums each
/// key's lanes one by one. Heads of a multiple of 8 only (0 otherwise).
///
/// # Safety
/// The CPU has AVX-512F.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,f16c")]
unsafe fn score_rows_avx512<'k, T: KvElem>(
    q: &[&[f32]],
    keys: Range<usize>,
    key: &dyn Fn(usize) -> &'k [T],
    scale: Option<f32>,
    out: &mut [f32],
) -> usize {
    use std::arch::x86_64::*;
    let (len, hd) = (keys.len(), q.first().map_or(0, |r| r.len()));
    if hd == 0 || !hd.is_multiple_of(8) || len < 16 {
        return 0;
    }
    assert!(q.iter().all(|r| r.len() == hd) && out.len() >= q.len() * len);
    let chunks = hd / 8;
    // SAFETY: AVX-512F is enabled; the key rows are checked to be `hd` long, the query rows and
    // `out` above.
    unsafe {
        // Lane permutations of the transposition (see below).
        let i1 = _mm512_setr_epi32(0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27);
        let i2 = _mm512_setr_epi32(0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29);
        let i3 = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        let (i1b, i2b, i3b) = (
            _mm512_add_epi32(i1, _mm512_set1_epi32(4)),
            _mm512_add_epi32(i2, _mm512_set1_epi32(2)),
            _mm512_add_epi32(i3, _mm512_set1_epi32(1)),
        );
        let mut jj = 0;
        while jj + 16 <= len {
            let kp: [*const T; 16] = std::array::from_fn(|i| {
                let k = key(keys.start + jj + i);
                assert_eq!(k.len(), hd);
                k.as_ptr()
            });
            let mut h = 0;
            while h < q.len() {
                let r = (q.len() - h).min(2);
                // acc[g][p]: lanes of keys 2p (low half) and 2p + 1 (high half), head h + g.
                let mut acc = [[_mm512_setzero_ps(); 8]; 2];
                for i in 0..chunks {
                    let kk: [__m512; 8] = std::array::from_fn(|p| {
                        let (a, b) = (T::ld8(kp[2 * p].add(8 * i)), T::ld8(kp[2 * p + 1].add(8 * i)));
                        _mm512_castpd_ps(_mm512_insertf64x4::<1>(
                            _mm512_castpd256_pd512(_mm256_castps_pd(a)),
                            _mm256_castps_pd(b),
                        ))
                    });
                    for g in 0..r {
                        let q8 = _mm512_castps256_ps512(_mm256_loadu_ps(q[h + g].as_ptr().add(8 * i)));
                        let qv = _mm512_shuffle_f32x4::<0b01_00_01_00>(q8, q8);
                        for p in 0..8 {
                            acc[g][p] = _mm512_add_ps(acc[g][p], _mm512_mul_ps(qv, kk[p]));
                        }
                    }
                }
                for (g, a) in acc.iter().enumerate().take(r) {
                    // [key][lane] (16 x 8, two keys a register) to [lane][key] in three rounds of
                    // two-register permutations: lanes 0-3 / 4-7 of 4 keys, then 0-1 / 2-3 / ...
                    // of 8 keys, then single lanes of all 16.
                    let mut b = [_mm512_setzero_ps(); 8];
                    for m in 0..4 {
                        b[2 * m] = _mm512_permutex2var_ps(a[2 * m], i1, a[2 * m + 1]);
                        b[2 * m + 1] = _mm512_permutex2var_ps(a[2 * m], i1b, a[2 * m + 1]);
                    }
                    let c = [
                        _mm512_permutex2var_ps(b[0], i2, b[2]),
                        _mm512_permutex2var_ps(b[0], i2b, b[2]),
                        _mm512_permutex2var_ps(b[1], i2, b[3]),
                        _mm512_permutex2var_ps(b[1], i2b, b[3]),
                        _mm512_permutex2var_ps(b[4], i2, b[6]),
                        _mm512_permutex2var_ps(b[4], i2b, b[6]),
                        _mm512_permutex2var_ps(b[5], i2, b[7]),
                        _mm512_permutex2var_ps(b[5], i2b, b[7]),
                    ];
                    // Lane l of the 16 keys is c[l / 2] (low keys) and c[4 + l / 2] (high), the
                    // even or odd lanes; the sum in lane order, as `dot`.
                    let lane = |l: usize| {
                        let idx = if l.is_multiple_of(2) { i3 } else { i3b };
                        _mm512_permutex2var_ps(c[l / 2], idx, c[4 + l / 2])
                    };
                    let mut s = lane(0);
                    for l in 1..8 {
                        s = _mm512_add_ps(s, lane(l));
                    }
                    if let Some(f) = scale {
                        s = _mm512_mul_ps(s, _mm512_set1_ps(f));
                    }
                    _mm512_storeu_ps(out.as_mut_ptr().add((h + g) * len + jj), s);
                }
                h += r;
            }
            jj += 16;
        }
        jj
    }
}

/// The whole groups of 4 keys of [`score_rows`] with NEON, in the same bits; returns the keys
/// done (the rest is the caller's). Each key keeps [`dot`]'s 8 lanes (two registers, a multiply
/// then an add, in order), two heads at a time; the lane sums of 4 keys are transposed so that
/// adding the lanes in order runs on the 4 keys at once. Widths of a multiple of 8, f32 or f16
/// keys only (0 otherwise).
///
/// # Safety
/// None beyond NEON (baseline on aarch64).
#[cfg(target_arch = "aarch64")]
unsafe fn score_rows_neon<'k, T: KvElem>(
    q: &[&[f32]],
    keys: Range<usize>,
    key: &dyn Fn(usize) -> &'k [T],
    scale: Option<f32>,
    out: &mut [f32],
) -> usize {
    use std::arch::aarch64::*;
    let (len, hd) = (keys.len(), q.first().map_or(0, |r| r.len()));
    if !neon_kv::<T>() || hd == 0 || !hd.is_multiple_of(8) || len < 4 {
        return 0;
    }
    assert!(q.iter().all(|r| r.len() == hd) && out.len() >= q.len() * len);
    let chunks = hd / 8;
    // SAFETY: NEON is baseline; T is f32 or f16 (checked); the key rows are checked to be `hd`
    // long, the query rows and `out` above.
    unsafe {
        let mut jj = 0;
        while jj + 4 <= len {
            let kp: [*const T; 4] = std::array::from_fn(|i| {
                let k = key(keys.start + jj + i);
                assert_eq!(k.len(), hd);
                k.as_ptr()
            });
            let mut h = 0;
            while h < q.len() {
                let r = (q.len() - h).min(2);
                let z = vdupq_n_f32(0.0);
                // lo / hi[g][p]: lanes 0-3 / 4-7 of key p, head h + g.
                let (mut lo, mut hi) = ([[z; 4]; 2], [[z; 4]; 2]);
                for i in 0..chunks {
                    let k: [(float32x4_t, float32x4_t); 4] = std::array::from_fn(|p| (ld4(kp[p].add(8 * i)), ld4(kp[p].add(8 * i + 4))));
                    for g in 0..r {
                        let qq = q[h + g].as_ptr().add(8 * i);
                        let (q0, q1) = (vld1q_f32(qq), vld1q_f32(qq.add(4)));
                        for p in 0..4 {
                            lo[g][p] = vaddq_f32(lo[g][p], vmulq_f32(q0, k[p].0));
                            hi[g][p] = vaddq_f32(hi[g][p], vmulq_f32(q1, k[p].1));
                        }
                    }
                }
                for g in 0..r {
                    let (a, b) = (transpose4x4(lo[g]), transpose4x4(hi[g]));
                    let mut s = a[0];
                    for x in [a[1], a[2], a[3], b[0], b[1], b[2], b[3]] {
                        s = vaddq_f32(s, x);
                    }
                    if let Some(f) = scale {
                        s = vmulq_f32(s, vdupq_n_f32(f));
                    }
                    vst1q_f32(out.as_mut_ptr().add((h + g) * len + jj), s);
                }
                h += r;
            }
            jj += 4;
        }
        jj
    }
}

#[derive(Clone, Copy)]
struct Ptr(*mut f32);
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}
impl Ptr {
    #[inline(always)]
    fn get(self) -> *mut f32 {
        self.0
    }
}

/// A value row's address (of f32 or half values, as the call's `T`).
#[derive(Clone, Copy)]
struct Row(*const ());
unsafe impl Send for Row {}
unsafe impl Sync for Row {}

#[derive(Clone, Copy)]
struct RowPtr(*mut Row);
unsafe impl Send for RowPtr {}
unsafe impl Sync for RowPtr {}
impl RowPtr {
    #[inline(always)]
    fn get(self) -> *mut Row {
        self.0
    }
}

/// The score rows and value-row addresses of [`attend_shared`], kept by the thread that calls it
/// between calls (given back when dropped).
struct Kept {
    sc: Vec<f32>,
    rows: Vec<Row>,
}

/// The most a thread keeps (scores and addresses together, in bytes): beyond it they are
/// allocated per call, as before.
const KEPT_MAX: usize = 64 << 20;

thread_local! {
    // Already const; clippy (1.100) still flags it on Android's thread-local implementation.
    #[allow(clippy::missing_const_for_thread_local)]
    static KEPT: std::cell::RefCell<(Vec<f32>, Vec<Row>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

impl Kept {
    /// At least `scores` floats and `rows` addresses, of unspecified contents.
    fn take(scores: usize, rows: usize) -> Self {
        let (mut sc, mut r) = KEPT
            .try_with(|k| k.try_borrow_mut().map(|mut k| std::mem::take(&mut *k)).unwrap_or_default())
            .unwrap_or_default();
        if sc.len() < scores {
            sc.resize(scores, 0.0);
        }
        if r.len() < rows {
            r.resize(rows, Row(std::ptr::null()));
        }
        Self { sc, rows: r }
    }
}

impl Drop for Kept {
    fn drop(&mut self) {
        if self.sc.len() * 4 + self.rows.len() * std::mem::size_of::<Row>() > KEPT_MAX {
            return;
        }
        let (sc, rows) = (std::mem::take(&mut self.sc), std::mem::take(&mut self.rows));
        let _ = KEPT.try_with(|k| {
            if let Ok(mut k) = k.try_borrow_mut() {
                *k = (sc, rows);
            }
        });
    }
}

/// Keys of one unit scored at a time in the first phase of [`attend_shared`] (the units of a
/// block of positions take turns).
const SCORE_CHUNK: usize = 16;

/// `scores(unit, keys, out)` of [`attend_shared`].
pub(crate) type ScoreFn<'a> = dyn Fn(usize, Range<usize>, &mut [f32]) + Sync + 'a;

/// One shared-row attention step (see the module docs) over `units` (a query and the group of
/// `heads` query heads that share one key / value sequence), unit `u` attending to its `n_of(u)`
/// keys:
///
/// - `scores(u, keys, out)` writes the raw scores of keys `keys` (`[heads][keys.len()]`);
/// - `weights(u, h, row)` turns head `h`'s whole score row into the attention weights in place;
/// - `value(u, j)` is the value row (at least `vw` wide) of key `j`;
/// - `out_row(u, h)` is where head `h`'s output row (`vw`) starts in `out`, which is written as
///   `sum_j w_j value(u, j)`, accumulated from zero in key order, element by element.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_shared<'v, T: KvElem>(
    units: usize,
    heads: usize,
    vw: usize,
    n_of: &(dyn Fn(usize) -> usize + Sync),
    scores: &ScoreFn,
    weights: &(dyn Fn(usize, usize, &mut [f32]) + Sync),
    value: &(dyn Fn(usize, usize) -> &'v [T] + Sync),
    out_row: &(dyn Fn(usize, usize) -> usize + Sync),
    out: &mut [f32],
) {
    let threads = pool::threads();
    let ns: Vec<usize> = (0..units).map(n_of).collect();
    // Per unit: where its keys start in `vrows` (times `heads`: its score rows in `sc`).
    let mut koffs = Vec::with_capacity(units + 1);
    koffs.push(0);
    for &n in &ns {
        koffs.push(koffs.last().unwrap() + n);
    }
    let total = koffs[units];
    // Both are written whole by the first phase. Kept from one call to the next: megabytes at
    // a few thousand keys, which the allocator would map and unmap, a page fault per 4 KiB of
    // them, at every layer of every token (Llama-3.2-1B at 3500 keys: 176 us of a layer's 514).
    let mut kept = Kept::take(heads * total, total);
    let (sc, vrows) = (&mut kept.sc[..heads * total], &mut kept.rows[..total]);
    let sp = Ptr(sc.as_mut_ptr());
    let vp = RowPtr(vrows.as_mut_ptr());

    #[cfg(test)]
    let mut tp = std::time::Instant::now();
    #[cfg(test)]
    let mut lap = |i: usize| {
        let t = std::time::Instant::now();
        PHASE_NS[i].fetch_add((t - tp).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        tp = t;
    };
    // 1. Scores (and the value rows' addresses), over blocks of key positions, each task taking
    // every unit's keys at its positions: the units of one query are usually interleaved in memory
    // (KV heads), so a task reads one contiguous stretch of the cache. Within a block, the units
    // take turns by [`SCORE_CHUNK`] keys, so the rows a turn reads are neighbours. (A task per
    // (unit, block of keys), as before, read a few hundred bytes of every row at a stride of a
    // kilobyte or more.)
    let nmax = ns.iter().copied().max().unwrap_or(0);
    let kc = nmax.div_ceil(3 * threads).max(SCORE_CHUNK);
    pool::run(nmax.div_ceil(kc), &|ti| {
        let (b0, b1) = (ti * kc, ((ti + 1) * kc).min(nmax));
        let mut buf = [0f32; 64 * SCORE_CHUNK];
        let mut heap = Vec::new();
        let buf: &mut [f32] = if heads <= 64 {
            &mut buf[..heads * SCORE_CHUNK]
        } else {
            heap.resize(heads * SCORE_CHUNK, 0.0);
            &mut heap
        };
        for j0 in (b0..b1).step_by(SCORE_CHUNK) {
            for u in 0..units {
                let (n, j1) = (ns[u], (j0 + SCORE_CHUNK).min(b1).min(ns[u]));
                if j0 >= j1 {
                    continue;
                }
                let len = j1 - j0;
                scores(u, j0..j1, &mut buf[..heads * len]);
                let base = heads * koffs[u];
                for h in 0..heads {
                    // SAFETY: tasks write disjoint (unit, head, key) entries of `sc` and disjoint
                    // (unit, key) entries of `vrows`, both outliving the call.
                    let dst = unsafe { std::slice::from_raw_parts_mut(sp.get().add(base + h * n + j0), len) };
                    dst.copy_from_slice(&buf[h * len..(h + 1) * len]);
                }
                for j in j0..j1 {
                    let v = value(u, j);
                    assert!(v.len() >= vw);
                    // SAFETY: as above.
                    unsafe { *vp.get().add(koffs[u] + j) = Row(v.as_ptr() as *const ()) };
                }
            }
        }
    });

    #[cfg(test)]
    lap(0);
    // 2. Weights, per (unit, head).
    pool::run(units * heads, &|ti| {
        let (u, h) = (ti / heads, ti % heads);
        let n = ns[u];
        // SAFETY: each task owns one row of `sc`.
        let row = unsafe { std::slice::from_raw_parts_mut(sp.get().add(heads * koffs[u] + h * n), n) };
        weights(u, h, row);
    });

    #[cfg(test)]
    lap(1);
    // 3. Values, over column slices of the output rows and blocks of heads (a value row's slice
    // is read once per 4 heads, from a near cache).
    let (mut cw, mut hb) = (vw.min(64), heads);
    while units * vw.div_ceil(cw) * heads.div_ceil(hb) < 2 * threads {
        if cw > min_value_slice::<T>() {
            cw /= 2;
        } else if hb > 4 {
            hb = hb.div_ceil(2).next_multiple_of(4);
        } else {
            break;
        }
    }
    let (slices, hblocks) = (vw.div_ceil(cw), heads.div_ceil(hb));
    let op = Ptr(out.as_mut_ptr());
    let out_len = out.len();
    let (sc, vrows) = (&*sc, &*vrows);
    pool::run(units * hblocks * slices, &|ti| {
        let (u, rest) = (ti / (hblocks * slices), ti % (hblocks * slices));
        let (h0, s) = ((rest / slices) * hb, rest % slices);
        let h1 = (h0 + hb).min(heads);
        let (c0, c1) = (s * cw, ((s + 1) * cw).min(vw));
        let n = ns[u];
        let w = &sc[heads * koffs[u]..heads * koffs[u + 1]];
        let rows = &vrows[koffs[u]..koffs[u + 1]];
        let dst = |h: usize| -> *mut f32 {
            let o = out_row(u, h) + c0;
            assert!(o + (c1 - c0) <= out_len);
            // SAFETY: in bounds (checked); (unit, head, column slice) ranges of `out` are
            // disjoint across tasks.
            unsafe { op.get().add(o) }
        };
        let mut h = h0;
        while h < h1 {
            let r = (h1 - h).min(4);
            let ws: Vec<&[f32]> = (h..h + r).map(|hh| &w[hh * n..(hh + 1) * n]).collect();
            let ds: Vec<*mut f32> = (h..h + r).map(dst).collect();
            // SAFETY: `rows` hold value rows at least `vw >= c1` wide; `ds` point to `c1 - c0`
            // writable floats each.
            unsafe {
                match r {
                    4 => weighted_rows::<T, 4>(&[ws[0], ws[1], ws[2], ws[3]], rows, c0, c1, &[ds[0], ds[1], ds[2], ds[3]]),
                    3 => weighted_rows::<T, 3>(&[ws[0], ws[1], ws[2]], rows, c0, c1, &[ds[0], ds[1], ds[2]]),
                    2 => weighted_rows::<T, 2>(&[ws[0], ws[1]], rows, c0, c1, &[ds[0], ds[1]]),
                    _ => weighted_rows::<T, 1>(&[ws[0]], rows, c0, c1, &[ds[0]]),
                }
            }
            h += r;
        }
    });
    #[cfg(test)]
    lap(2);
}

/// The narrowest column slice of the value phase of [`attend_shared`]: 16 columns, but 32 for
/// `f32` values on Apple's cores, whose cache lines are 128 bytes: a 16-column slice there is half
/// a line, which two tasks fetch (M3 Ultra, Llama-3.2-1B shapes at 4096 keys: the f32 value
/// phase 1.96-2.05 -> 1.70-1.87 ms; half values, whose 32 or 64 columns took the same time as
/// 16, keep 16). Each column's sum keeps its order: the same bits.
fn min_value_slice<T: KvElem>() -> usize {
    if cfg!(all(target_arch = "aarch64", target_vendor = "apple")) && std::mem::size_of::<T>() == 4 {
        32
    } else {
        16
    }
}

/// Nanoseconds spent in each phase of [`attend_shared`] (tests' benches).
#[cfg(test)]
static PHASE_NS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `out[r][c - c0] = sum_j w[r][j] rows[j][c]` for `c` in `c0..c1`, from zero in order of `j`
/// (a multiply then an add, as an `axpy` into a zeroed row).
///
/// # Safety
/// Every `rows[j]` points to at least `c1` floats, every `out[r]` to `c1 - c0` writable ones,
/// every `w[r]` has `rows.len()` entries.
#[inline(always)]
unsafe fn weighted_rows<T: KvElem, const R: usize>(w: &[&[f32]; R], rows: &[Row], c0: usize, c1: usize, out: &[*mut f32; R]) {
    let mut c = c0;
    #[cfg(target_arch = "aarch64")]
    while neon_kv::<T>() && c + 16 <= c1 {
        use std::arch::aarch64::*;
        // SAFETY: NEON is baseline on aarch64; T is f32 or f16; bounds per the contract.
        unsafe {
            let z = vdupq_n_f32(0.0);
            let mut acc = [[z; 4]; R];
            for (j, p) in rows.iter().enumerate() {
                let p = (p.0 as *const T).add(c);
                let v = [ld4(p), ld4(p.add(4)), ld4(p.add(8)), ld4(p.add(12))];
                for r in 0..R {
                    let x = *w[r].get_unchecked(j);
                    for q in 0..4 {
                        acc[r][q] = vaddq_f32(acc[r][q], vmulq_n_f32(v[q], x));
                    }
                }
            }
            for r in 0..R {
                for q in 0..4 {
                    vst1q_f32(out[r].add(c - c0 + 4 * q), acc[r][q]);
                }
            }
        }
        c += 16;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::simd::avx512() {
        // SAFETY: AVX-512F was detected; bounds per the contract.
        c = unsafe { weighted_rows_avx512::<T, R>(w, rows, c, c1, out, c0) };
    }
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::simd::avx2() {
        // SAFETY: AVX2 was detected; bounds per the contract.
        c = unsafe { weighted_rows_avx2::<T, R>(w, rows, c, c1, out, c0) };
    }
    while c < c1 {
        let cn = (c + 8).min(c1);
        let mut acc = [[0f32; 8]; R];
        for (j, p) in rows.iter().enumerate() {
            let p = p.0 as *const T;
            for r in 0..R {
                let x = w[r][j];
                for (i, a) in acc[r][..cn - c].iter_mut().enumerate() {
                    // SAFETY: per the contract.
                    *a += x * unsafe { *p.add(c + i) }.f32();
                }
            }
        }
        for r in 0..R {
            // SAFETY: per the contract.
            unsafe { std::ptr::copy_nonoverlapping(acc[r].as_ptr(), out[r].add(c - c0), cn - c) };
        }
        c = cn;
    }
}

/// The whole 16-column steps of [`weighted_rows`] from column `c` with AVX-512: a register of 16
/// columns per head, half values widened as they load, a multiply then an add per key as the
/// scalar loop (bit-identical); returns the first column not done.
///
/// # Safety
/// The CPU has AVX-512F; otherwise as [`weighted_rows`], with `out[r]` starting at column `c0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,f16c")]
unsafe fn weighted_rows_avx512<T: KvElem, const R: usize>(
    w: &[&[f32]; R],
    rows: &[Row],
    mut c: usize,
    c1: usize,
    out: &[*mut f32; R],
    c0: usize,
) -> usize {
    // SAFETY: per the contract.
    unsafe {
        while c + 64 <= c1 {
            weighted_cols_avx512::<T, R, 4>(w, rows, c, out, c0);
            c += 64;
        }
        if c + 32 <= c1 {
            weighted_cols_avx512::<T, R, 2>(w, rows, c, out, c0);
            c += 32;
        }
        if c + 16 <= c1 {
            weighted_cols_avx512::<T, R, 1>(w, rows, c, out, c0);
            c += 16;
        }
    }
    c
}

/// Columns `c..c + 16 V` of [`weighted_rows_avx512`] in one pass over the rows.
///
/// # Safety
/// As [`weighted_rows_avx512`], with `c + 16 V <= c1`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,f16c")]
#[inline]
unsafe fn weighted_cols_avx512<T: KvElem, const R: usize, const V: usize>(
    w: &[&[f32]; R],
    rows: &[Row],
    c: usize,
    out: &[*mut f32; R],
    c0: usize,
) {
    use std::arch::x86_64::*;
    // SAFETY: per the contract.
    unsafe {
        let mut acc = [[_mm512_setzero_ps(); V]; R];
        for (j, p) in rows.iter().enumerate() {
            let p = (p.0 as *const T).add(c);
            let v: [__m512; V] = std::array::from_fn(|i| T::ld16(p.add(16 * i)));
            for r in 0..R {
                let x = _mm512_set1_ps(*w[r].get_unchecked(j));
                for i in 0..V {
                    acc[r][i] = _mm512_add_ps(acc[r][i], _mm512_mul_ps(x, v[i]));
                }
            }
        }
        for r in 0..R {
            for i in 0..V {
                _mm512_storeu_ps(out[r].add(c - c0 + 16 * i), acc[r][i]);
            }
        }
    }
}

/// The whole 16-column steps of [`weighted_rows`] from column `c` with AVX2 (a multiply then an
/// add per key, as the scalar loop: bit-identical); returns the first column not done.
///
/// # Safety
/// The CPU has AVX2; otherwise as [`weighted_rows`], with `out[r]` starting at column `c0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn weighted_rows_avx2<T: KvElem, const R: usize>(
    w: &[&[f32]; R],
    rows: &[Row],
    mut c: usize,
    c1: usize,
    out: &[*mut f32; R],
    c0: usize,
) -> usize {
    use std::arch::x86_64::*;
    // SAFETY: per the contract.
    unsafe {
        while c + 16 <= c1 {
            let z = _mm256_setzero_ps();
            let mut acc = [[z; 2]; R];
            for (j, p) in rows.iter().enumerate() {
                let p = (p.0 as *const T).add(c);
                let v = [T::ld8(p), T::ld8(p.add(8))];
                for r in 0..R {
                    let x = _mm256_set1_ps(*w[r].get_unchecked(j));
                    for q in 0..2 {
                        acc[r][q] = _mm256_add_ps(acc[r][q], _mm256_mul_ps(x, v[q]));
                    }
                }
            }
            for r in 0..R {
                for q in 0..2 {
                    _mm256_storeu_ps(out[r].add(c - c0 + 8 * q), acc[r][q]);
                }
            }
            c += 16;
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::dot;
    use crate::kernels::softmax_inplace;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn index_scores_match_independent_dot_products() {
        let mut seed = 0x1234_5678u64;
        let mut values = |n: usize| -> Vec<_> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (seed >> 40) as f32 / 8_388_608.0 - 1.0
                })
                .collect()
        };
        // Offsets exercise unaligned weights, keys and queries. Leave
        // no padding after the final strided key.
        for heads in [4, 8, 12] {
            let q = &values(heads * 128 + 1)[1..];
            let w = &values(heads + 1)[1..];
            for stride in [128, 512] {
                for n in 1..=17 {
                    let keys = &values((n - 1) * stride + 129)[1..];
                    let mut got = values(n);
                    let mut want = got.clone();
                    let done = index::add(&mut got, keys, stride, q, w);
                    #[cfg(target_arch = "aarch64")]
                    assert_eq!(done, n / 4 * 4);
                    #[cfg(target_arch = "x86_64")]
                    {
                        let width = if n >= 4 && crate::kernels::simd::avx512() { 4 } else { 2 };
                        assert_eq!(done, if crate::kernels::simd::avx2() { n / width * width } else { 0 });
                    }
                    for (i, o) in want[..done].iter_mut().enumerate() {
                        for (query, weight) in q.as_chunks::<128>().0.iter().zip(w) {
                            *o += weight * crate::kernels::dot(query, &keys[i * stride..][..128]).max(0.0);
                        }
                    }
                    assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }
    }

    #[test]
    fn dots_match_dot_bitwise() {
        let mut seed = 7;
        for &d in &[1usize, 7, 8, 64, 100, 128, 256, 512, 513] {
            for g in 1..=19 {
                let q: Vec<Vec<f32>> = (0..g).map(|_| (0..d).map(|_| lcg(&mut seed)).collect()).collect();
                let k: Vec<f32> = (0..d).map(|_| lcg(&mut seed)).collect();
                let qr: Vec<&[f32]> = q.iter().map(|v| &v[..]).collect();
                let mut out = vec![0f32; g];
                dots(&qr, &k, &mut out);
                for (o, qv) in out.iter().zip(&q) {
                    assert_eq!(o.to_bits(), dot(qv, &k).to_bits(), "d {d} g {g}");
                }
            }
        }
    }

    /// [`dots`] with half keys against `dot_kv` (on aarch64, the NEON lanes widen them with FCVTL).
    #[test]
    fn dots_match_dot_kv_half_bitwise() {
        let mut seed = 17;
        for &d in &[1usize, 8, 64, 100, 128, 513] {
            for g in 1..=11 {
                let q: Vec<Vec<f32>> = (0..g).map(|_| (0..d).map(|_| lcg(&mut seed)).collect()).collect();
                let k: Vec<half::f16> = (0..d).map(|_| half::f16::from_f32(lcg(&mut seed))).collect();
                let qr: Vec<&[f32]> = q.iter().map(|v| &v[..]).collect();
                let mut out = vec![0f32; g];
                dots(&qr, &k, &mut out);
                for (o, qv) in out.iter().zip(&q) {
                    assert_eq!(o.to_bits(), dot_kv(qv, &k).to_bits(), "d {d} g {g}");
                }
            }
        }
    }

    /// `weighted_rows` (whichever kernel the CPU dispatches to: AVX-512, AVX2, NEON, portable)
    /// against `axpy` into zeroed rows, bit for bit, f32 and half values: 1 to 4 heads, column
    /// ranges with and without a tail below 16, values of every magnitude of the f16 range.
    #[test]
    fn weighted_rows_match_axpy_bitwise() {
        fn case<T: KvElem>(cv: fn(f32) -> T, seed: &mut u64) {
            let (n, vw) = (53usize, 96usize);
            let vals: Vec<Vec<T>> = (0..n)
                .map(|j| (0..vw).map(|i| cv(lcg(seed) * [1.0, 3e-5, 7e2, 6e4][(i + j) % 4])).collect())
                .collect();
            let rows: Vec<Row> = vals.iter().map(|v| Row(v.as_ptr() as *const ())).collect();
            let ws: Vec<Vec<f32>> = (0..4).map(|_| (0..n).map(|_| lcg(seed)).collect()).collect();
            for (c0, c1) in [(0usize, vw), (3, 19), (8, 47), (5, 12), (64, 96), (16, 80)] {
                for r in 1..=4usize {
                    let mut want = vec![vec![0f32; c1 - c0]; r];
                    for (h, o) in want.iter_mut().enumerate() {
                        for (j, v) in vals.iter().enumerate() {
                            let v: Vec<f32> = v[c0..c1].iter().map(|x| x.f32()).collect();
                            axpy(o, ws[h][j], &v);
                        }
                    }
                    let mut got = vec![vec![f32::NAN; c1 - c0]; r];
                    let ds: Vec<*mut f32> = got.iter_mut().map(|v| v.as_mut_ptr()).collect();
                    // SAFETY: rows are `vw >= c1` wide, outputs `c1 - c0`, weights `n`.
                    unsafe {
                        match r {
                            4 => weighted_rows::<T, 4>(&[&ws[0], &ws[1], &ws[2], &ws[3]], &rows, c0, c1, &[ds[0], ds[1], ds[2], ds[3]]),
                            3 => weighted_rows::<T, 3>(&[&ws[0], &ws[1], &ws[2]], &rows, c0, c1, &[ds[0], ds[1], ds[2]]),
                            2 => weighted_rows::<T, 2>(&[&ws[0], &ws[1]], &rows, c0, c1, &[ds[0], ds[1]]),
                            _ => weighted_rows::<T, 1>(&[&ws[0]], &rows, c0, c1, &[ds[0]]),
                        }
                    }
                    for h in 0..r {
                        for c in 0..c1 - c0 {
                            assert_eq!(
                                got[h][c].to_bits(),
                                want[h][c].to_bits(),
                                "{} cols {c0}..{c1} heads {r} [{h}][{c}]",
                                std::any::type_name::<T>()
                            );
                        }
                    }
                }
            }
        }
        let mut seed = 41;
        case::<f32>(|x| x, &mut seed);
        case::<half::f16>(half::f16::from_f32, &mut seed);
    }

    /// The AVX-512 and AVX2 value kernels each against the portable loop (the dispatch above
    /// takes only the widest), f32 and half values, bit for bit.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_value_kernels_match_portable_bitwise() {
        fn case<T: KvElem>(cv: fn(f32) -> T, seed: &mut u64) {
            let (n, vw) = (41usize, 80usize);
            let vals: Vec<Vec<T>> = (0..n).map(|_| (0..vw).map(|_| cv(lcg(seed))).collect()).collect();
            let rows: Vec<Row> = vals.iter().map(|v| Row(v.as_ptr() as *const ())).collect();
            let ws: Vec<Vec<f32>> = (0..3).map(|_| (0..n).map(|_| lcg(seed)).collect()).collect();
            let w = [&ws[0][..], &ws[1][..], &ws[2][..]];
            for (c0, c1) in [(0usize, vw), (5, 37), (64, 80)] {
                let mut want = vec![vec![0f32; c1 - c0]; 3];
                for (h, o) in want.iter_mut().enumerate() {
                    for (j, v) in vals.iter().enumerate() {
                        for (c, o) in o.iter_mut().enumerate() {
                            *o += ws[h][j] * v[c0 + c].f32();
                        }
                    }
                }
                let whole = c0 + (c1 - c0) / 16 * 16;
                for avx512 in [false, true] {
                    if if avx512 {
                        !crate::kernels::simd::avx512()
                    } else {
                        !crate::kernels::simd::avx2()
                    } {
                        continue;
                    }
                    let mut got = vec![vec![f32::NAN; c1 - c0]; 3];
                    let ds: [*mut f32; 3] = [got[0].as_mut_ptr(), got[1].as_mut_ptr(), got[2].as_mut_ptr()];
                    // SAFETY: the ISA was detected; rows are `vw >= c1` wide, outputs `c1 - c0`.
                    let done = unsafe {
                        if avx512 {
                            weighted_rows_avx512::<T, 3>(&w, &rows, c0, c1, &ds, c0)
                        } else {
                            weighted_rows_avx2::<T, 3>(&w, &rows, c0, c1, &ds, c0)
                        }
                    };
                    assert_eq!(done, whole);
                    for h in 0..3 {
                        for c in 0..c1 - c0 {
                            if c < whole - c0 {
                                assert_eq!(
                                    got[h][c].to_bits(),
                                    want[h][c].to_bits(),
                                    "avx512 {avx512} cols {c0}..{c1} [{h}][{c}]"
                                );
                            } else {
                                assert!(got[h][c].is_nan(), "column {c} written past the whole steps");
                            }
                        }
                    }
                }
            }
        }
        let mut seed = 5;
        case::<f32>(|x| x, &mut seed);
        case::<half::f16>(half::f16::from_f32, &mut seed);
    }

    /// `score_rows` (on x86-64 with AVX-512, its 16-key kernel for whole groups; on aarch64, the
    /// 4-key NEON kernel) against `dot` of
    /// each (head, key), f32 and half keys, bit for bit: head counts odd and even, widths with
    /// and without a remainder of 8, key ranges with and without a remainder of 16, a scale.
    #[test]
    fn score_rows_match_dot_bitwise() {
        fn case<T: KvElem>(cv: fn(f32) -> T, seed: &mut u64) {
            for &hd in &[8usize, 12, 64, 72, 128, 256] {
                for heads in [1usize, 2, 3, 4, 9] {
                    for (j0, j1) in [(0usize, 0usize), (3, 8), (0, 16), (5, 38), (100, 164)] {
                        for scale in [None, Some(0.125f32)] {
                            let keys: Vec<Vec<T>> = (0..j1).map(|_| (0..hd).map(|_| cv(lcg(seed))).collect()).collect();
                            let q: Vec<Vec<f32>> = (0..heads).map(|_| (0..hd).map(|_| lcg(seed)).collect()).collect();
                            let qr: Vec<&[f32]> = q.iter().map(|v| &v[..]).collect();
                            let len = j1 - j0;
                            let mut out = vec![f32::NAN; heads * len];
                            score_rows(&qr, j0..j1, &|j| &keys[j][..], scale, &mut out);
                            for h in 0..heads {
                                for jj in 0..len {
                                    let k: Vec<f32> = keys[j0 + jj].iter().map(|x| x.f32()).collect();
                                    let d = dot(&q[h], &k);
                                    let want = scale.map_or(d, |f| d * f);
                                    assert_eq!(
                                        out[h * len + jj].to_bits(),
                                        want.to_bits(),
                                        "hd {hd} heads {heads} keys {j0}..{j1} [{h}][{jj}]"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut seed = 33;
        case::<f32>(|x| x, &mut seed);
        case::<half::f16>(half::f16::from_f32, &mut seed);
    }

    /// The transposed-tile scores (`score_key_tile`) against `dot`, f32 and half keys, bit for
    /// bit: row counts that leave every remainder of three, whole and partial tiles.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn tile_scores_match_dot_bitwise() {
        fn case<T: KvElem>(cv: fn(f32) -> T, seed: &mut u64) {
            if !key_tiles::<T>() {
                eprintln!("skipped: no key tiles here");
                return;
            }
            for &hd in &[8usize, 64, 72, 128, 256] {
                for rows in [1usize, 2, 3, 4, 5, 32] {
                    for nk in [1, TILE_KEYS / 2 - 1, TILE_KEYS - 1, TILE_KEYS] {
                        let keys: Vec<Vec<T>> = (0..nk).map(|_| (0..hd).map(|_| cv(lcg(seed))).collect()).collect();
                        let q: Vec<Vec<f32>> = (0..rows).map(|_| (0..hd).map(|_| lcg(seed)).collect()).collect();
                        let mut kt = vec![f32::NAN; TILE_KEYS * hd];
                        let mut out = vec![vec![f32::NAN; TILE_KEYS]; rows];
                        let qp: Vec<*const f32> = q.iter().map(|v| v.as_ptr()).collect();
                        let op: Vec<*mut f32> = out.iter_mut().map(|v| v.as_mut_ptr()).collect();
                        unsafe {
                            transpose_key_tile(&|k| &keys[k][..], nk, hd, kt.as_mut_ptr());
                            score_key_tile(&qp, hd, kt.as_ptr(), nk, &op);
                        }
                        for r in 0..rows {
                            for k in 0..TILE_KEYS {
                                if k >= nk {
                                    assert!(out[r][k].is_nan(), "hd {hd} rows {rows} nk {nk}: wrote past the keys");
                                    continue;
                                }
                                let kf: Vec<f32> = keys[k].iter().map(|x| x.f32()).collect();
                                assert_eq!(
                                    out[r][k].to_bits(),
                                    dot(&q[r], &kf).to_bits(),
                                    "hd {hd} rows {rows} nk {nk} [{r}][{k}]"
                                );
                            }
                        }
                    }
                }
            }
        }
        let mut seed = 77;
        case::<f32>(|x| x, &mut seed);
        case::<half::f16>(half::f16::from_f32, &mut seed);
    }

    /// The AVX2 lane sums and value accumulation against the portable loops, bit for bit (the two
    /// tests around this one check whichever the dispatch picked against `dot` and `axpy`).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_kernels_match_portable_bitwise() {
        if !crate::kernels::simd::cpu_has_avx2() {
            eprintln!("skipped: this CPU has no AVX2 + FMA");
            return;
        }
        let mut seed = 21;
        for chunks in [0usize, 1, 5, 64] {
            let k: Vec<[f32; 8]> = (0..chunks).map(|_| std::array::from_fn(|_| lcg(&mut seed))).collect();
            let q: Vec<Vec<[f32; 8]>> = (0..8)
                .map(|_| (0..chunks).map(|_| std::array::from_fn(|_| lcg(&mut seed))).collect())
                .collect();
            macro_rules! go {
                ($($G:literal),*) => {$(
                    let qp: [*const [f32; 8]; $G] = std::array::from_fn(|g| q[g].as_ptr());
                    // SAFETY: AVX2 was detected; every row has `chunks` chunks.
                    let a = unsafe { lanes_avx2::<f32, $G>(&qp, &k) };
                    let b = lanes_portable::<f32, $G>(&qp, &k);
                    assert_eq!(a.map(|r| r.map(f32::to_bits)), b.map(|r| r.map(f32::to_bits)), "G={} chunks={chunks}", $G);
                )*};
            }
            go!(1, 2, 4, 8);
        }
        // Value accumulation: 1..=4 heads, column ranges with and without a tail below 16.
        let (n, vw) = (37usize, 80usize);
        let vals: Vec<Vec<f32>> = (0..n).map(|_| (0..vw).map(|_| lcg(&mut seed)).collect()).collect();
        let rows: Vec<Row> = vals.iter().map(|v| Row(v.as_ptr() as *const ())).collect();
        let ws: Vec<Vec<f32>> = (0..4).map(|_| (0..n).map(|_| lcg(&mut seed)).collect()).collect();
        for (c0, c1) in [(0usize, vw), (3, 19), (8, 47), (5, 12), (64, 80)] {
            for r in 1..=4usize {
                let mut want = vec![vec![0f32; c1 - c0]; r];
                for (h, o) in want.iter_mut().enumerate() {
                    for (j, v) in vals.iter().enumerate() {
                        axpy(o, ws[h][j], &v[c0..c1]);
                    }
                }
                let mut got = vec![vec![f32::NAN; c1 - c0]; r];
                let ds: Vec<*mut f32> = got.iter_mut().map(|v| v.as_mut_ptr()).collect();
                // SAFETY: AVX2 was detected; rows are `vw >= c1` wide, outputs `c1 - c0`.
                let done = unsafe {
                    match r {
                        4 => weighted_rows_avx2::<f32, 4>(
                            &[&ws[0], &ws[1], &ws[2], &ws[3]],
                            &rows,
                            c0,
                            c1,
                            &[ds[0], ds[1], ds[2], ds[3]],
                            c0,
                        ),
                        3 => weighted_rows_avx2::<f32, 3>(&[&ws[0], &ws[1], &ws[2]], &rows, c0, c1, &[ds[0], ds[1], ds[2]], c0),
                        2 => weighted_rows_avx2::<f32, 2>(&[&ws[0], &ws[1]], &rows, c0, c1, &[ds[0], ds[1]], c0),
                        _ => weighted_rows_avx2::<f32, 1>(&[&ws[0]], &rows, c0, c1, &[ds[0]], c0),
                    }
                };
                assert_eq!(done, c0 + (c1 - c0) / 16 * 16);
                for h in 0..r {
                    for c in 0..c1 - c0 {
                        if c < done - c0 {
                            assert_eq!(got[h][c].to_bits(), want[h][c].to_bits(), "cols {c0}..{c1} heads {r} [{h}][{c}]");
                        } else {
                            assert!(got[h][c].is_nan(), "column {c} written past the whole steps");
                        }
                    }
                }
            }
        }
    }

    /// The shared-row kernel against the per-head loop it replaces (GQA, causal), bit for bit.
    #[test]
    fn shared_matches_per_head() {
        // (KV heads, heads per KV head, head width, queries, cached positions before them):
        // GQA with a column remainder, MQA as DeepSeek V4's, Qwen3-like, a short one.
        for cfg in [
            (2, 6, 72, 3, 200),
            (1, 64, 512, 1, 300),
            (8, 4, 128, 2, 1000),
            (1, 5, 40, 1, 17),
            (2, 12, 256, 1, 700),
            (1, 72, 64, 2, 150),
            (8, 4, 64, 3, 4093),
        ] {
            shared_case(cfg);
        }
    }

    fn shared_case(cfg: (usize, usize, usize, usize, usize)) {
        shared_case_as::<f32>(cfg, |x| x);
        shared_case_as::<half::f16>(cfg, half::f16::from_f32);
    }

    /// [`shared_case`] with the keys and values stored as `T` (the per-head loop on their f32
    /// values).
    fn shared_case_as<T: KvElem>((nkv, rep, hd, t, start): (usize, usize, usize, usize, usize), cv: fn(f32) -> T) {
        let mut seed = 11 + hd as u64;
        let nh = nkv * rep;
        let len = start + t;
        let ks: Vec<T> = (0..len * nkv * hd).map(|_| cv(lcg(&mut seed))).collect();
        let vs: Vec<T> = (0..len * nkv * hd).map(|_| cv(lcg(&mut seed))).collect();
        let k: Vec<f32> = ks.iter().map(|x| x.f32()).collect();
        let v: Vec<f32> = vs.iter().map(|x| x.f32()).collect();
        let q: Vec<f32> = (0..t * nh * hd).map(|_| lcg(&mut seed) * 0.5).collect();
        let kat = |p: usize, g: usize| &k[(p * nkv + g) * hd..(p * nkv + g + 1) * hd];
        let vat = |p: usize, g: usize| &v[(p * nkv + g) * hd..(p * nkv + g + 1) * hd];
        let mut want = vec![0f32; t * nh * hd];
        for ti in 0..t {
            for h in 0..nh {
                let g = h / rep;
                let n = start + ti + 1;
                let qh = &q[(ti * nh + h) * hd..(ti * nh + h + 1) * hd];
                let mut s: Vec<f32> = (0..n).map(|j| dot(qh, kat(j, g))).collect();
                softmax_inplace(&mut s);
                let o = &mut want[(ti * nh + h) * hd..(ti * nh + h + 1) * hd];
                for (j, &p) in s.iter().enumerate() {
                    axpy(o, p, vat(j, g));
                }
            }
        }
        let mut got = vec![0f32; t * nh * hd];
        attend_shared(
            t * nkv,
            rep,
            hd,
            &|u| start + u / nkv + 1,
            &|u, keys, out| {
                let (ti, g) = (u / nkv, u % nkv);
                let qs: Vec<&[f32]> = (0..rep)
                    .map(|r| &q[(ti * nh + g * rep + r) * hd..(ti * nh + g * rep + r + 1) * hd])
                    .collect();
                score_rows(&qs, keys, &|j| &ks[(j * nkv + g) * hd..(j * nkv + g + 1) * hd], None, out);
            },
            &|_, _, row| softmax_inplace(row),
            &|u, j| &vs[(j * nkv + u % nkv) * hd..(j * nkv + u % nkv + 1) * hd],
            &|u, r| ((u / nkv) * nh + (u % nkv) * rep + r) * hd,
            &mut got,
        );
        for (a, b) in got.iter().zip(&want) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{} {nkv} x {rep} x {hd}, {t} after {start}",
                std::any::type_name::<T>()
            );
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    use crate::kernels::dot;
    use crate::kernels::softmax_inplace;

    /// `cargo test --release --lib attn::bench::decode_layers -- --ignored --nocapture`
    /// (ATTN_N, ATTN_KV, ATTN_REP, ATTN_HD, ATTN_LAYERS, ATTN_HALF=1): a one-token step's
    /// attention over `ATTN_LAYERS` layers' caches laid out as `model::LayerCache` (`[pos][kv][hd]`)
    /// on the path `model::attention_kv` takes, a 512 MB buffer read between steps (the weights).
    #[test]
    #[ignore]
    fn decode_layers() {
        let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let half = env("ATTN_HALF", 0) == 1;
        if half {
            go::<half::f16>(&env, half::f16::from_f32);
        } else {
            go::<f32>(&env, |x| x);
        }
        fn go<T: KvElem>(env: &dyn Fn(&str, usize) -> usize, cv: fn(f32) -> T) {
            let (n, nkv, rep, hd, layers) = (
                env("ATTN_N", 4096),
                env("ATTN_KV", 8),
                env("ATTN_REP", 4),
                env("ATTN_HD", 64),
                env("ATTN_LAYERS", 16),
            );
            let nh = nkv * rep;
            let mk = |s: usize| -> Vec<T> {
                (0..n * nkv * hd)
                    .map(|i| (((i + s) * 7919) % 1000) as f32 * 1e-3 - 0.5)
                    .map(cv)
                    .collect()
            };
            let ks: Vec<Vec<T>> = (0..layers).map(&mk).collect();
            let vs: Vec<Vec<T>> = (0..layers).map(|l| mk(l + 99)).collect();
            let q: Vec<f32> = (0..nh * hd).map(|i| ((i * 31) % 100) as f32 * 1e-2 - 0.5).collect();
            let mut out = vec![0f32; nh * hd];
            let flush: Vec<u64> = vec![1; 64 << 20];
            let fl = |f: &[u64]| {
                let s = std::sync::atomic::AtomicU64::new(0);
                pool::run(64, &|i| {
                    let c = &f[i * f.len() / 64..(i + 1) * f.len() / 64];
                    s.fetch_add(c.iter().sum::<u64>(), std::sync::atomic::Ordering::Relaxed);
                });
                s.into_inner()
            };
            let mut ts = Vec::new();
            let mut bw = Vec::new();
            for p in &PHASE_NS {
                p.store(0, std::sync::atomic::Ordering::Relaxed);
            }
            for _ in 0..40 {
                let tf = std::time::Instant::now();
                std::hint::black_box(fl(&flush));
                bw.push(flush.len() as f64 * 8.0 / tf.elapsed().as_secs_f64() / 1e9);
                let t0 = std::time::Instant::now();
                for l in 0..layers {
                    let (k, v) = (&ks[l], &vs[l]);
                    let kat = |p: usize, g: usize| &k[(p * nkv + g) * hd..(p * nkv + g + 1) * hd];
                    let vat = |p: usize, g: usize| &v[(p * nkv + g) * hd..(p * nkv + g + 1) * hd];
                    attend_shared(
                        nkv,
                        rep,
                        hd,
                        &|_| n,
                        &|g, keys, sc| {
                            let qs: Vec<&[f32]> = (0..rep).map(|r| &q[(g * rep + r) * hd..(g * rep + r + 1) * hd]).collect();
                            score_rows(&qs, keys, &|j| kat(j, g), None, sc);
                        },
                        &|_, _, row| softmax_inplace(row),
                        &|g, j| vat(j, g),
                        &|g, r| (g * rep + r) * hd,
                        &mut out,
                    );
                }
                ts.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            ts.sort_by(f64::total_cmp);
            let mb = (2 * n * nkv * hd * std::mem::size_of::<T>() * layers) as f64 / 1e6;
            println!(
                "{} n={n} kv={nkv} rep={rep} hd={hd} x{layers}: median {:.3} ms, best {:.3} ms ({mb:.0} MB: {:.0} GB/s at the median); checksum {}",
                std::any::type_name::<T>(),
                ts[ts.len() / 2],
                ts[0],
                mb / ts[ts.len() / 2],
                out.iter().map(|x| x.to_bits() as u64).sum::<u64>()
            );
            let ph: Vec<f64> = PHASE_NS
                .iter()
                .map(|p| p.load(std::sync::atomic::Ordering::Relaxed) as f64 / 40e6)
                .collect();
            println!(
                "  phases (mean ms a step): scores {:.3}, softmax {:.3}, values {:.3}",
                ph[0], ph[1], ph[2]
            );
            bw.sort_by(f64::total_cmp);
            println!(
                "  plain parallel reads between steps: median {:.0} GB/s, best {:.0}",
                bw[bw.len() / 2],
                bw[bw.len() - 1]
            );
        }
    }

    /// `cargo test --release --lib attn::bench -- --ignored --nocapture` (ATTN_N, ATTN_KV,
    /// ATTN_REP, ATTN_HD): one decode step, per-head tasks against the shared-row kernel.
    #[test]
    #[ignore]
    fn shared_vs_per_head() {
        let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (n, nkv, rep, hd) = (env("ATTN_N", 16384), env("ATTN_KV", 8), env("ATTN_REP", 4), env("ATTN_HD", 128));
        let nh = nkv * rep;
        let k: Vec<f32> = (0..n * nkv * hd).map(|i| ((i * 7919) % 1000) as f32 * 1e-4).collect();
        let v = k.clone();
        let q: Vec<f32> = (0..nh * hd).map(|i| ((i * 31) % 100) as f32 * 1e-3).collect();
        let kat = |p: usize, g: usize| &k[(p * nkv + g) * hd..(p * nkv + g + 1) * hd];
        let vat = |p: usize, g: usize| &v[(p * nkv + g) * hd..(p * nkv + g + 1) * hd];
        let mut out = vec![0f32; nh * hd];
        let mut out2 = vec![0f32; nh * hd];
        let op = Ptr(out.as_mut_ptr());
        for round in 0..6 {
            let t0 = std::time::Instant::now();
            for _ in 0..10 {
                pool::run(nh, &|h| {
                    let g = h / rep;
                    let qh = &q[h * hd..(h + 1) * hd];
                    let mut s: Vec<f32> = (0..n).map(|j| dot(qh, kat(j, g))).collect();
                    softmax_inplace(&mut s);
                    // SAFETY: one row per task.
                    let o = unsafe { std::slice::from_raw_parts_mut(op.get().add(h * hd), hd) };
                    o.fill(0.0);
                    for (j, &p) in s.iter().enumerate() {
                        axpy(o, p, vat(j, g));
                    }
                });
            }
            let a = t0.elapsed().as_secs_f64() / 10.0;
            let t0 = std::time::Instant::now();
            for _ in 0..10 {
                attend_shared(
                    nkv,
                    rep,
                    hd,
                    &|_| n,
                    &|g, keys, sc| {
                        let qs: Vec<&[f32]> = (0..rep).map(|r| &q[(g * rep + r) * hd..(g * rep + r + 1) * hd]).collect();
                        score_rows(&qs, keys, &|j| kat(j, g), None, sc);
                    },
                    &|_, _, row| softmax_inplace(row),
                    &|g, j| vat(j, g),
                    &|g, r| (g * rep + r) * hd,
                    &mut out2,
                );
            }
            let b = t0.elapsed().as_secs_f64() / 10.0;
            assert!(out.iter().zip(&out2).all(|(x, y)| x.to_bits() == y.to_bits()));
            let mb = (2 * n * nkv * hd * 4) as f64 / 1e6;
            println!(
                "round {round}: per-head {:.3} ms, shared {:.3} ms ({mb:.0} MB of K+V: {:.0} / {:.0} GB/s)",
                a * 1e3,
                b * 1e3,
                mb / a / 1e3,
                mb / b / 1e3
            );
        }
    }
}
