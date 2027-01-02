//! x86-64 kernels: AVX2 + FMA (and F16C for the f16 scales), chosen at run time
//! (`is_x86_feature_detected!`), with scalar fallbacks in the same shapes so the call sites in
//! `kernels.rs` are shared with the NEON module. `OXINFER_SIMD=scalar` selects the fallbacks on
//! any CPU. bf16 weights widen with a 16-bit shift; Q8 uses the `maddubs` sign trick (|w| <= 127
//! so the int16 pair sums cannot saturate); Q4 nibbles go in unsigned with the +8 offset folded
//! through the activation block sums, like the NEON path.

use crate::quant::f16_to_f32;
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicU8, Ordering};

static LEVEL: AtomicU8 = AtomicU8::new(0);

/// True when the CPU has AVX2, FMA and F16C (every AVX2 CPU has the last), whatever
/// `OXINFER_SIMD` says.
pub fn cpu_has_avx2() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")
}

/// An f16 as f32 with F16C: exact, as `f16_to_f32`, without its call (the `half` crate picks
/// its conversion at run time, out of line: per block of 32 weights that costs more than the
/// dot product).
///
/// # Safety
/// Inlined into `#[target_feature(enable = "f16c")]` functions only.
#[inline(always)]
pub unsafe fn f16c_to_f32(h: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
}

/// True when the CPU has AVX-512F next to AVX2, FMA and F16C, whatever `OXINFER_SIMD` says.
pub fn cpu_has_avx512() -> bool {
    cpu_has_avx2() && is_x86_feature_detected!("avx512f")
}

/// The kernel level in use (cached): 1 scalar, 2 AVX2 + FMA, 3 the same with AVX-512F.
/// `OXINFER_SIMD=scalar` selects the scalar fallbacks and `OXINFER_SIMD=avx2` keeps the
/// 256-bit kernels on a CPU with AVX-512 (to compare the paths).
#[inline]
fn level() -> u8 {
    match LEVEL.load(Ordering::Relaxed) {
        0 => {
            let env = std::env::var("OXINFER_SIMD");
            let l = match env.as_deref() {
                Ok("scalar" | "off" | "0") => 1,
                _ if !cpu_has_avx2() => 1,
                Ok("avx2") => 2,
                _ if cpu_has_avx512() => 3,
                _ => 2,
            };
            LEVEL.store(l, Ordering::Relaxed);
            l
        }
        l => l,
    }
}

/// True when the AVX2 + FMA kernels are in use: the CPU has both and `OXINFER_SIMD=scalar` does
/// not ask for the scalar fallbacks (to compare the two paths).
#[inline]
pub fn avx2() -> bool {
    level() >= 2
}

/// True when the AVX-512F kernels are in use.
#[inline]
pub fn avx512() -> bool {
    level() == 3
}

/// The kernel set in use, for reports: `avx2+fma+avx512f`, `avx2+fma` or `scalar`.
pub fn level_name() -> &'static str {
    match level() {
        3 => "avx2+fma+avx512f",
        2 => "avx2+fma",
        _ => "scalar",
    }
}

pub trait Load8: Copy {
    /// 8 consecutive weights as f32 lanes.
    unsafe fn load8(p: *const Self) -> __m256;
    /// 16 consecutive weights as f32 lanes. Requires AVX-512F.
    unsafe fn load16(p: *const Self) -> __m512 {
        let lo = _mm256_castps_si256(Self::load8(p));
        let hi = _mm256_castps_si256(Self::load8(p.add(8)));
        _mm512_castsi512_ps(_mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi))
    }
    fn to_f32(self) -> f32;
}
impl Load8 for u16 {
    #[inline(always)]
    unsafe fn load8(p: *const u16) -> __m256 {
        let h = _mm_loadu_si128(p as *const __m128i);
        _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(h)))
    }
    #[inline(always)]
    unsafe fn load16(p: *const u16) -> __m512 {
        let h = _mm256_loadu_si256(p.cast());
        _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(h)))
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f32::from_bits((self as u32) << 16)
    }
}
impl Load8 for f32 {
    #[inline(always)]
    unsafe fn load8(p: *const f32) -> __m256 {
        _mm256_loadu_ps(p)
    }
    #[inline(always)]
    unsafe fn load16(p: *const f32) -> __m512 {
        _mm512_loadu_ps(p)
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
}

/// Loads one weight broadcast to all lanes (prefill GEMM).
pub trait LoadW4: Copy + Load8 {
    unsafe fn bcast(p: *const Self) -> __m256;
    /// The same over 16 lanes. Inlined into `#[target_feature(enable = "avx512f")]` functions only.
    unsafe fn bcast16(p: *const Self) -> __m512;
    /// For BF16, transpose a tile of sixteen rows by sixteen columns
    /// with adjacent weights still packed into words.
    ///
    /// # Safety
    /// AVX-512F and AVX2. Each row has `remaining` readable weights,
    /// at least sixteen, and rows start `stride` weights apart.
    #[inline(always)]
    unsafe fn packed_columns(_w: *const Self, _stride: usize, _remaining: usize) -> Option<[__m512i; 8]> {
        None
    }
    /// Two consecutive columns. Only the bf16 kernel uses this.
    #[inline(always)]
    unsafe fn pair16(p: *const Self) -> [__m512; 2] {
        [Self::bcast16(p), Self::bcast16(p.add(1))]
    }
}
impl LoadW4 for u16 {
    #[inline(always)]
    unsafe fn bcast(p: *const u16) -> __m256 {
        _mm256_set1_ps(f32::from_bits((*p as u32) << 16))
    }
    #[inline(always)]
    unsafe fn bcast16(p: *const u16) -> __m512 {
        _mm512_set1_ps(f32::from_bits((*p as u32) << 16))
    }
    #[inline(always)]
    unsafe fn packed_columns(w: *const u16, stride: usize, remaining: usize) -> Option<[__m512i; 8]> {
        // Six cache lines ahead on each of the sixteen streams. Keep
        // even the last hint within the weight row being read.
        const AHEAD: usize = 192;
        if remaining > AHEAD {
            for r in 0..16 {
                _mm_prefetch::<_MM_HINT_T0>(w.add(r * stride + AHEAD).cast());
            }
        }
        let mut rows = [_mm512_setzero_si512(); 8];
        for (i, pair) in rows.iter_mut().enumerate() {
            let lo = _mm256_loadu_si256(w.add(2 * i * stride).cast());
            let hi = _mm256_loadu_si256(w.add((2 * i + 1) * stride).cast());
            *pair = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
        }
        Some(transpose16x8(rows))
    }
    #[inline(always)]
    unsafe fn pair16(p: *const u16) -> [__m512; 2] {
        // Broadcast the packed pair once. Each bf16 widens exactly by
        // putting its bits in the upper half of a float.
        bf16_pair(_mm512_set1_epi32(p.cast::<i32>().read_unaligned()))
    }
}

#[inline(always)]
unsafe fn bf16_pair(v: __m512i) -> [__m512; 2] {
    [
        _mm512_castsi512_ps(_mm512_slli_epi32::<16>(v)),
        _mm512_castsi512_ps(_mm512_and_si512(v, _mm512_set1_epi32(-65536))),
    ]
}

impl LoadW4 for f32 {
    #[inline(always)]
    unsafe fn bcast(p: *const f32) -> __m256 {
        _mm256_broadcast_ss(&*p)
    }
    #[inline(always)]
    unsafe fn bcast16(p: *const f32) -> __m512 {
        _mm512_set1_ps(*p)
    }
}

/// Add with the sign of x, then truncate to round ties away. This is
/// the f32 just below 0.5. At a half-integer the sum rounds to the
/// next integer in magnitude, even at 0.5 (a tie to even). The f32
/// just below the half-integer still rounds below that integer. Using
/// 0.5 itself would incorrectly round 0.49999997 to 1.
pub(crate) const ROUND_BIAS: f32 = f32::from_bits(0x3eff_ffff);

/// Apply the signed bias for rounding byte values by truncation.
/// Use integer bit operations so this needs no AVX-512DQ.
///
/// # Safety
/// The CPU has AVX-512F.
#[inline(always)]
pub(crate) unsafe fn bias_for_rounding(x: __m512) -> __m512 {
    let sign = _mm512_and_si512(_mm512_set1_epi32(i32::MIN), _mm512_castps_si512(x));
    let adj = _mm512_or_si512(_mm512_set1_epi32(ROUND_BIAS.to_bits() as i32), sign);
    _mm512_add_ps(x, _mm512_castsi512_ps(adj))
}

/// Reduce four 16-lane vectors with the same pairings as the
/// AVX-512 horizontal sum or maximum. Combine the halves, then
/// the quarters, then reduce within each 128-bit lane.
///
/// # Safety
/// The CPU has AVX-512F.
#[inline(always)]
pub(crate) unsafe fn reduce4<const MAX: bool>(x: [__m512; 4]) -> __m128 {
    #[inline(always)]
    unsafe fn op<const MAX: bool>(a: __m512, b: __m512) -> __m512 {
        if MAX { _mm512_max_ps(a, b) } else { _mm512_add_ps(a, b) }
    }
    let ab = op::<MAX>(_mm512_shuffle_f32x4::<0x44>(x[0], x[1]), _mm512_shuffle_f32x4::<0xee>(x[0], x[1]));
    let cd = op::<MAX>(_mm512_shuffle_f32x4::<0x44>(x[2], x[3]), _mm512_shuffle_f32x4::<0xee>(x[2], x[3]));
    let t = op::<MAX>(_mm512_shuffle_f32x4::<0x88>(ab, cd), _mm512_shuffle_f32x4::<0xdd>(ab, cd));
    let t = op::<MAX>(t, _mm512_permute_ps::<0xee>(t));
    let t = op::<MAX>(t, _mm512_permute_ps::<0xb1>(t));
    _mm512_castps512_ps128(_mm512_permutexvar_ps(
        _mm512_setr_epi32(0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        t,
    ))
}

#[inline(always)]
unsafe fn hsum(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
    _mm_cvtss_f32(s)
}

// ---- f32/bf16 dot-product tiles ------------------------------------------------------------------

/// Dot products of R weight rows against TC activation rows; each step consumes 8*G elements per
/// row with A independent accumulators per output. `n` must be a multiple of 8*G.
#[inline(always)]
pub unsafe fn kernel<W: Load8, const R: usize, const TC: usize, const G: usize, const A: usize>(
    w: *const W,
    ws: usize,
    x: *const f32,
    xs: usize,
    n: usize,
) -> [[f32; TC]; R] {
    if avx2() {
        kernel_avx2::<W, R, TC, G, A>(w, ws, x, xs, n)
    } else {
        kernel_scalar::<W, R, TC>(w, ws, x, xs, n)
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_avx2<W: Load8, const R: usize, const TC: usize, const G: usize, const A: usize>(
    w: *const W,
    ws: usize,
    x: *const f32,
    xs: usize,
    n: usize,
) -> [[f32; TC]; R] {
    let zero = _mm256_setzero_ps();
    let mut acc = [[[zero; A]; TC]; R];
    let mut i = 0;
    while i < n {
        let mut wv = [[zero; G]; R];
        for r in 0..R {
            for g in 0..G {
                wv[r][g] = W::load8(w.add(r * ws + i + 8 * g));
            }
        }
        for c in 0..TC {
            for g in 0..G {
                let xv = _mm256_loadu_ps(x.add(c * xs + i + 8 * g));
                for r in 0..R {
                    acc[r][c][g % A] = _mm256_fmadd_ps(wv[r][g], xv, acc[r][c][g % A]);
                }
            }
        }
        i += 8 * G;
    }
    let mut out = [[0f32; TC]; R];
    for r in 0..R {
        for c in 0..TC {
            let mut s = acc[r][c][0];
            for a in 1..A {
                s = _mm256_add_ps(s, acc[r][c][a]);
            }
            out[r][c] = hsum(s);
        }
    }
    out
}

/// Scalar fallback of [`kernel`]: 8 lanes per output, a multiply then an add.
unsafe fn kernel_scalar<W: Load8, const R: usize, const TC: usize>(
    w: *const W,
    ws: usize,
    x: *const f32,
    xs: usize,
    n: usize,
) -> [[f32; TC]; R] {
    let mut out = [[0f32; TC]; R];
    for r in 0..R {
        for c in 0..TC {
            let mut acc = [0f32; 8];
            for i in 0..n {
                acc[i % 8] += (*w.add(r * ws + i)).to_f32() * *x.add(c * xs + i);
            }
            out[r][c] = acc.iter().sum();
        }
    }
    out
}

/// Transpose sixteen rows of eight words. Each input vector
/// holds adjacent rows in its low and high halves.
///
/// # Safety
/// The CPU has AVX-512F.
#[inline(always)]
pub(crate) unsafe fn transpose16x8(v: [__m512i; 8]) -> [__m512i; 8] {
    // SAFETY: AVX-512F enabled by the caller. Interleave within
    // each 128-bit lane, then merge the even and odd rows.
    unsafe {
        let mut halves = [_mm512_setzero_si512(); 8];
        for k in [0, 4] {
            let x0 = _mm512_unpacklo_epi32(v[k], v[k + 1]);
            let x1 = _mm512_unpacklo_epi32(v[k + 2], v[k + 3]);
            let x2 = _mm512_unpackhi_epi32(v[k], v[k + 1]);
            let x3 = _mm512_unpackhi_epi32(v[k + 2], v[k + 3]);
            halves[k] = _mm512_unpacklo_epi64(x0, x1);
            halves[k + 1] = _mm512_unpackhi_epi64(x0, x1);
            halves[k + 2] = _mm512_unpacklo_epi64(x2, x3);
            halves[k + 3] = _mm512_unpackhi_epi64(x2, x3);
        }
        let lo = _mm512_setr_epi32(0, 8, 1, 9, 2, 10, 3, 11, 16, 24, 17, 25, 18, 26, 19, 27);
        let hi = _mm512_add_epi32(lo, _mm512_set1_epi32(4));
        let mut columns = [_mm512_setzero_si512(); 8];
        for j in 0..4 {
            let a = _mm512_permutex2var_epi32(halves[j], lo, halves[j + 4]);
            let b = _mm512_permutex2var_epi32(halves[j], hi, halves[j + 4]);
            columns[j] = a;
            columns[j + 4] = b;
        }
        columns
    }
}

/// The eight columns of an 8 x 8 tile of f32 vectors.
///
/// # Safety
/// The caller must have AVX2.
#[inline(always)]
pub(crate) unsafe fn transpose8(v: [__m256; 8]) -> [__m256; 8] {
    let mut a = [_mm256_setzero_ps(); 8];
    let mut b = a;
    for i in (0..8).step_by(2) {
        let x = v[i];
        let y = v[i + 1];
        a[i] = _mm256_unpacklo_ps(x, y);
        a[i + 1] = _mm256_unpackhi_ps(x, y);
    }
    for i in [0, 4] {
        b[i] = _mm256_shuffle_ps::<0x44>(a[i], a[i + 2]);
        b[i + 1] = _mm256_shuffle_ps::<0xee>(a[i], a[i + 2]);
        b[i + 2] = _mm256_shuffle_ps::<0x44>(a[i + 1], a[i + 3]);
        b[i + 3] = _mm256_shuffle_ps::<0xee>(a[i + 1], a[i + 3]);
    }
    for i in 0..4 {
        a[i] = _mm256_permute2f128_ps::<0x20>(b[i], b[i + 4]);
        a[i + 4] = _mm256_permute2f128_ps::<0x31>(b[i], b[i + 4]);
    }
    a
}

/// Pack up to eight input rows, transposing one 8x8 square per step.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn pack_panel(src: &[f32], dst: &mut [f32], n_in: usize) {
    debug_assert!(n_in.is_multiple_of(8) && src.len() <= 8 * n_in && dst.len() == 8 * n_in);
    for k in (0..n_in).step_by(8) {
        let rows = std::array::from_fn(|c| {
            if c * n_in < src.len() {
                _mm256_loadu_ps(src.as_ptr().add(c * n_in + k))
            } else {
                _mm256_setzero_ps()
            }
        });
        for (j, v) in transpose8(rows).into_iter().enumerate() {
            _mm256_storeu_ps(dst.as_mut_ptr().add(8 * (k + j)), v);
        }
    }
}

/// Eight affine rows whose BF16 dot product uses fused multiply-adds.
/// Two registers per row hold four groups of eight sums. Combine them
/// in kernel_avx2's order, including the final addition of zero, then
/// transpose to do all eight horizontal sums at once.
///
/// # Safety
/// AVX-512F, AVX2 and FMA. Each of the y.len() rows of w holds
/// x.len() elements, a multiple of 32. A nonzero WIDTH equals x.len().
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn offset_blocks<const WIDTH: usize>(w: &[u16], x: &[f32], y: &mut [f32]) {
    let width = if WIDTH == 0 { x.len() } else { WIDTH };
    debug_assert!(width == x.len() && width.is_multiple_of(32));
    for (r, out) in y.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let mut acc = [[_mm512_setzero_ps(); 2]; 8];
        for i in (0..width).step_by(32) {
            for g in 0..2 {
                let v = _mm512_loadu_ps(x.as_ptr().add(i + g * 16));
                for j in 0..8 {
                    let q = u16::load16(w.as_ptr().add((r * 8 + j) * width + i + g * 16));
                    acc[j][g] = _mm512_fmadd_ps(q, v, acc[j][g]);
                }
            }
        }
        let lo = |v| _mm512_castps512_ps256(v);
        let hi = |v| _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(v)));
        let mut sums = [_mm256_setzero_ps(); 8];
        for (s, [a, b]) in sums.iter_mut().zip(acc) {
            let v = _mm256_add_ps(lo(a), hi(a));
            let v = _mm256_add_ps(v, lo(b));
            *s = _mm256_add_ps(_mm256_add_ps(v, hi(b)), _mm256_setzero_ps());
        }
        let t = transpose8(sums);
        let half = |i: usize| _mm256_add_ps(t[i], t[i + 4]);
        let even = _mm256_add_ps(half(0), half(2));
        let odd = _mm256_add_ps(half(1), half(3));
        let v = _mm256_add_ps(_mm256_loadu_ps(out.as_ptr()), _mm256_add_ps(even, odd));
        _mm256_storeu_ps(out.as_mut_ptr(), v);
    }
}

/// For other multiples of eight, dot_bf16 uses separate multiply and
/// add followed by a left-to-right sum. Each register holds a pair of
/// rows. The final permutations put the 16 rows in output order.
///
/// # Safety
/// AVX-512F and AVX2. Each of the y.len() rows of w holds x.len()
/// elements, a multiple of eight. A nonzero WIDTH equals x.len().
#[target_feature(enable = "avx2,avx512f")]
unsafe fn offset_pairs<const WIDTH: usize>(w: &[u16], x: &[f32], y: &mut [f32]) {
    let width = if WIDTH == 0 { x.len() } else { WIDTH };
    debug_assert!(width == x.len() && width.is_multiple_of(8));
    for (r, out) in y.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let mut a = [_mm512_setzero_ps(); 8];
        for i in (0..width).step_by(8) {
            let v = _mm512_castsi512_ps(_mm512_broadcast_i64x4(_mm256_loadu_si256(x.as_ptr().add(i).cast())));
            for j in 0..8 {
                let p = w.as_ptr().add((r * 16 + 2 * j) * width + i);
                let q = if WIDTH == 8 {
                    u16::load16(p)
                } else {
                    let h = _mm256_set_m128i(_mm_loadu_si128(p.add(width).cast()), _mm_loadu_si128(p.cast()));
                    _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(h)))
                };
                a[j] = _mm512_add_ps(a[j], _mm512_mul_ps(q, v));
            }
        }
        // As transpose8, with the lanes of two rows in each register.
        let mut b = [_mm512_setzero_ps(); 8];
        for i in (0..8).step_by(2) {
            b[i] = _mm512_unpacklo_ps(a[i], a[i + 1]);
            b[i + 1] = _mm512_unpackhi_ps(a[i], a[i + 1]);
        }
        for i in [0, 4] {
            a[i] = _mm512_shuffle_ps::<0x44>(b[i], b[i + 2]);
            a[i + 1] = _mm512_shuffle_ps::<0xee>(b[i], b[i + 2]);
            a[i + 2] = _mm512_shuffle_ps::<0x44>(b[i + 1], b[i + 3]);
            a[i + 3] = _mm512_shuffle_ps::<0xee>(b[i + 1], b[i + 3]);
        }
        let lo = _mm512_setr_epi32(0, 8, 1, 9, 2, 10, 3, 11, 16, 24, 17, 25, 18, 26, 19, 27);
        let hi = _mm512_add_epi32(lo, _mm512_set1_epi32(4));
        for i in 0..4 {
            b[i] = _mm512_permutex2var_ps(a[i], lo, a[i + 4]);
            b[i + 4] = _mm512_permutex2var_ps(a[i], hi, a[i + 4]);
        }
        let mut sum = _mm512_set1_ps(-0.0);
        for v in b {
            sum = _mm512_add_ps(sum, v);
        }
        let v = _mm512_add_ps(_mm512_loadu_ps(out.as_ptr()), sum);
        _mm512_storeu_ps(out.as_mut_ptr(), v);
    }
}

/// Add the BF16 zero point correction for whole rows, keeping
/// dot_bf16's order of operations for both its reduction paths.
///
/// # Safety
/// AVX2 + FMA.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn add_offsets(w: &[u16], x: &[f32], y: &mut [f32]) {
    let width = x.len();
    assert_eq!(w.len(), y.len() * width);
    let mut r = 0;
    if width.is_multiple_of(32) {
        if y.len() >= 8 && avx512() {
            match width {
                32 => offset_blocks::<32>(w, x, y),
                64 => offset_blocks::<64>(w, x, y),
                _ => offset_blocks::<0>(w, x, y),
            }
            r = y.len() / 8 * 8;
        }
        for (j, out) in y.iter_mut().enumerate().skip(r) {
            let p = w.as_ptr().add(j * width);
            *out += kernel_avx2::<u16, 1, 1, 4, 8>(p, 0, x.as_ptr(), 0, width)[0][0];
        }
        return;
    }
    if width.is_multiple_of(8) {
        if y.len() >= 16 && avx512() {
            match width {
                8 => offset_pairs::<8>(w, x, y),
                16 => offset_pairs::<16>(w, x, y),
                24 => offset_pairs::<24>(w, x, y),
                _ => offset_pairs::<0>(w, x, y),
            }
            r = y.len() / 16 * 16;
        }
        // Eight independent rows. Transpose for a left-to-right
        // sum of their eight lanes, as in the portable dot product.
        while r + 8 <= y.len() {
            let mut a = [_mm256_setzero_ps(); 8];
            for i in (0..width).step_by(8) {
                let v = _mm256_loadu_ps(x.as_ptr().add(i));
                for j in 0..8 {
                    let q = u16::load8(w.as_ptr().add((r + j) * width + i));
                    a[j] = _mm256_add_ps(a[j], _mm256_mul_ps(q, v));
                }
            }
            let mut s = _mm256_set1_ps(-0.0);
            for row in transpose8(a) {
                s = _mm256_add_ps(s, row);
            }
            let out = y.as_mut_ptr().add(r);
            _mm256_storeu_ps(out, _mm256_add_ps(_mm256_loadu_ps(out), s));
            r += 8;
        }
    }
    for j in r..y.len() {
        y[j] += super::dot_bf16(&w[j * width..][..width], x);
    }
}

/// Runs the kernel over every R-row group in `r0..r1` for tokens `c0..c0+TC`, storing to
/// `y[(c0+c)*n_out + r]`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_tiles<W: Load8, const R: usize, const TC: usize, const G: usize, const A: usize>(
    w: *const W,
    n_in: usize,
    x: *const f32,
    y: *mut f32,
    n_out: usize,
    r0: usize,
    r1: usize,
    c0: usize,
) {
    let mut r = r0;
    while r + R <= r1 {
        let o = kernel::<W, R, TC, G, A>(w.add(r * n_in), n_in, x.add(c0 * n_in), n_in, n_in);
        for rr in 0..R {
            for c in 0..TC {
                *y.add((c0 + c) * n_out + r + rr) = o[rr][c];
            }
        }
        r += R;
    }
}

/// Multiply four weight rows by TC activation rows at a time. The low
/// and high halves of each ZMM hold the two sums of `kernel_avx2`
/// (A = 2). Reducing those halves first gives the same float bits.
///
/// # Safety
/// As `block_tc`, on a CPU with AVX-512F, AVX2, and FMA.
#[target_feature(enable = "avx512f,avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_wide<W: Load8, const TC: usize, const STREAM: bool>(
    w: *const W,
    n_in: usize,
    x: *const f32,
    y: *mut f32,
    n_out: usize,
    r0: usize,
    r1: usize,
    c0: usize,
) {
    const R: usize = 4;
    // BF16 weights stream four rows together. Read ahead at least
    // 8 KiB, or a full tile if larger, in consecutive cache lines.
    let ahead = (8 * 1024 / 2).max(R * n_in);
    let mut r = r0;
    while r + R <= r1 {
        let lead = if (r1 - r - R) * n_in >= ahead { r * n_in + ahead } else { r * n_in };
        let mut acc = [[_mm512_setzero_ps(); TC]; R];
        let mut i = 0;
        while i < n_in {
            if STREAM {
                // Both lines are inside this task, even on its last
                // tile. Four rows of 16 BF16 values cover 128 bytes.
                let p = w.add(lead + R * i);
                _mm_prefetch::<_MM_HINT_T0>(p.cast());
                _mm_prefetch::<_MM_HINT_T0>(p.add(32).cast());
            }
            let mut xv = [_mm512_setzero_ps(); TC];
            for (c, v) in xv.iter_mut().enumerate() {
                *v = _mm512_loadu_ps(x.add((c0 + c) * n_in + i));
            }
            for (j, row) in acc.iter_mut().enumerate() {
                let a = W::load16(w.add((r + j) * n_in + i));
                for (v, b) in row.iter_mut().zip(xv) {
                    *v = _mm512_fmadd_ps(a, b, *v);
                }
            }
            i += 16;
        }
        // Each reduction combines the halves of a row before
        // following hsum's 4, 2, 1 pairings, just as in kernel_avx2.
        for c in 0..TC {
            let v = reduce4::<false>([acc[0][c], acc[1][c], acc[2][c], acc[3][c]]);
            _mm_storeu_ps(y.add((c0 + c) * n_out + r), v);
        }
        r += R;
    }
}

/// Rows `r0..r1` (any count) for `tc` tokens (1..=4) starting at `c0`. Requires `n_in % 32 == 0`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn block_tc<W: Load8>(
    w: *const W,
    n_in: usize,
    x: *const f32,
    y: *mut f32,
    n_out: usize,
    r0: usize,
    r1: usize,
    c0: usize,
    tc: usize,
) {
    let mut r = r0;
    if avx512() && r + 4 <= r1 {
        let end = r0 + (r1 - r0) / 4 * 4;
        macro_rules! wide {
            ($tc:literal) => {
                // Avoid prefetch overhead on small cache-resident
                // matrices and short tasks. Keep the old FP32 path.
                if std::mem::size_of::<W>() == 2 && n_out * n_in >= 4 * 1024 * 1024 && end - r >= 8 {
                    run_wide::<W, $tc, true>(w, n_in, x, y, n_out, r, end, c0)
                } else {
                    run_wide::<W, $tc, false>(w, n_in, x, y, n_out, r, end, c0)
                }
            };
        }
        match tc {
            1 => wide!(1),
            2 => wide!(2),
            3 => wide!(3),
            4 => wide!(4),
            _ => unreachable!("bad tc {tc}"),
        }
        r = end;
    }
    if r < r1 {
        block_tc_narrow(w, n_in, x, y, n_out, r, r1, c0, tc);
    }
}

/// AVX2 and scalar variants of [`block_tc`], also used for the last 1-3 rows.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn block_tc_narrow<W: Load8>(
    w: *const W,
    n_in: usize,
    x: *const f32,
    y: *mut f32,
    n_out: usize,
    r0: usize,
    r1: usize,
    c0: usize,
    tc: usize,
) {
    // 16 ymm registers: keep accumulators + weight vectors under that.
    macro_rules! go {
        ($TC:expr, $G:expr, $A:expr, $c:expr) => {{
            let m = r0 + (r1 - r0) / 2 * 2;
            run_tiles::<W, 2, $TC, $G, $A>(w, n_in, x, y, n_out, r0, m, $c);
            run_tiles::<W, 1, $TC, $G, $A>(w, n_in, x, y, n_out, m, r1, $c);
        }};
    }
    // One and two tokens share an accumulator layout (A = 2) and three or four tokens run as
    // those, so each output is bit-identical whatever the token count: speculative verification
    // over a few tokens then reproduces plain decoding exactly.
    match tc {
        1 => go!(1, 4, 2, c0),
        2 => go!(2, 2, 2, c0),
        3 => {
            go!(2, 2, 2, c0);
            go!(1, 4, 2, c0 + 2)
        }
        4 => {
            go!(2, 2, 2, c0);
            go!(2, 2, 2, c0 + 2)
        }
        _ => unreachable!("bad tc {tc}"),
    }
}

/// Prefill GEMM micro-kernel: 8 weight rows times 8 tokens from a packed panel `xt` (`[n_in][8]`);
/// weights are broadcast, accumulators are vectors over tokens.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_8x8<W: LoadW4>(
    w: *const W,
    n_in: usize,
    xt: *const f32,
    y: *mut f32,
    n_out: usize,
    rb: usize,
    c0: usize,
    c_valid: usize,
) {
    if avx2() {
        gemm_8x8_avx2(w, n_in, xt, y, n_out, rb, c0, c_valid)
    } else {
        gemm_8x8_scalar(w, n_in, xt, y, n_out, rb, c0, c_valid)
    }
}

/// Scalar fallback of [`gemm_8x8`].
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_8x8_scalar<W: LoadW4>(
    w: *const W,
    n_in: usize,
    xt: *const f32,
    y: *mut f32,
    n_out: usize,
    rb: usize,
    c0: usize,
    c_valid: usize,
) {
    for r in 0..8 {
        for c in 0..c_valid {
            let mut acc = 0f32;
            for k in 0..n_in {
                acc += (*w.add(r * n_in + k)).to_f32() * *xt.add(k * 8 + c);
            }
            *y.add((c0 + c) * n_out + rb + r) = acc;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_8x8_avx2<W: LoadW4>(
    w: *const W,
    n_in: usize,
    xt: *const f32,
    y: *mut f32,
    n_out: usize,
    rb: usize,
    c0: usize,
    c_valid: usize,
) {
    // Broadcast a few activations along eight output rows. For
    // BF16 this also widens eight adjacent weights in one load, so
    // the transposed product pays off even for a full panel.
    let transposed = std::mem::size_of::<W>() == 2 || c_valid <= 3;
    if transposed && (1..=8).contains(&c_valid) && n_in.is_multiple_of(8) {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn short<W: LoadW4, const T: usize>(w: *const W, n_in: usize, xt: *const f32, y: *mut f32, stride: usize) {
            let mut sums = [_mm256_setzero_ps(); T];
            for k in (0..n_in).step_by(8) {
                let v = transpose8(std::array::from_fn(|i| W::load8(w.add(i * n_in + k))));
                for (i, sum) in sums.iter_mut().enumerate() {
                    for (j, &weights) in v.iter().enumerate() {
                        let x = _mm256_set1_ps(*xt.add((k + j) * 8 + i));
                        *sum = _mm256_fmadd_ps(weights, x, *sum);
                    }
                }
            }
            for (i, &v) in sums.iter().enumerate() {
                _mm256_storeu_ps(y.add(i * stride), v);
            }
        }
        let dst = y.add(c0 * n_out + rb);
        macro_rules! go {
            ($tc:literal) => {
                short::<W, $tc>(w, n_in, xt, dst, n_out)
            };
        }
        crate::kernels::with_cols!(c_valid, go);
        return;
    }
    let mut acc = [_mm256_setzero_ps(); 8];
    let mut k = 0;
    while k < n_in {
        let xv = _mm256_loadu_ps(xt.add(k * 8));
        for r in 0..8 {
            acc[r] = _mm256_fmadd_ps(W::bcast(w.add(r * n_in + k)), xv, acc[r]);
        }
        k += 1;
    }
    let mut tmp = [0f32; 8];
    for r in 0..8 {
        _mm256_storeu_ps(tmp.as_mut_ptr(), acc[r]);
        for c in 0..c_valid {
            *y.add((c0 + c) * n_out + rb + r) = tmp[c];
        }
    }
}

/// The prefill GEMM on AVX-512: `rows` (a multiple of 8) weight rows starting at `w` times the
/// tokens of the 8-token panels `g0..g1` of `xt` (as [`gemm_8x8`] takes them; `t` tokens in all),
/// two or four panels and up to 16 rows per kernel call. The panels stay in L2 while the
/// rows pass over them. Every output is the fused multiply-add chain over `k` of
/// [`gemm_8x8`]'s AVX2 kernel, so the results are bit-identical to it.
///
/// # Safety
/// [`avx512`] is true; the pointers cover the rows, panels and outputs named.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_tiles_avx512<W: LoadW4>(
    w: *const W,
    rows: usize,
    n_in: usize,
    xt: *const f32,
    g0: usize,
    g1: usize,
    t: usize,
    y: *mut f32,
    n_out: usize,
    rb: usize,
) {
    debug_assert!(rows.is_multiple_of(8));
    let mut tile = g0;
    while tile < g1 {
        let c0 = tile * 8;
        let xa = xt.add(tile * n_in * 8);
        // An odd last panel is paired with itself; its second copy is not stored.
        let (xb, cv) = if tile + 1 < g1 {
            (xa.add(n_in * 8), (t - c0).min(16))
        } else {
            (xa, (t - c0).min(8))
        };
        let mut r = 0;
        let bf16 = std::mem::size_of::<W>() == 2;
        // BF16 pair broadcasts cost more than float broadcasts, so
        // transposed weights still win for part of a second panel.
        let short = cv <= 8 || (bf16 && cv <= 12);
        if short && n_in.is_multiple_of(16) {
            while r + 16 <= rows {
                gemm_short::<W, false>(w.add(r * n_in), n_in, xa, cv, y.add(c0 * n_out + rb + r), n_out);
                r += 16;
            }
        }
        if bf16 && tile + 2 < g1 {
            // Share each pair of adjacent weights across two pairs of
            // panels. Three panels repeat the last one as above.
            let xc = xb.add(n_in * 8);
            let (xd, count) = if tile + 3 < g1 { (xc.add(n_in * 8), 32) } else { (xc, 24) };
            let panels = [[xa, xb], [xc, xd]];
            while r < rows {
                gemm_x16_avx512::<W, 8, 2>(w.add(r * n_in), n_in, panels, y, n_out, rb + r, c0, (t - c0).min(count));
                r += 8;
            }
            tile += 4;
            continue;
        }
        // A 4 KiB multiple between rows sends every bf16 stream to
        // the same L1 set. Read eight rows at a time at these strides.
        let narrow = bf16 && n_in.is_multiple_of(2048);
        while !narrow && r + 16 <= rows {
            gemm_x16_avx512::<W, 16, 1>(w.add(r * n_in), n_in, [[xa, xb]], y, n_out, rb + r, c0, cv);
            r += 16;
        }
        while r < rows {
            gemm_x16_avx512::<W, 8, 1>(w.add(r * n_in), n_in, [[xa, xb]], y, n_out, rb + r, c0, cv);
            r += 8;
        }
        tile += 2;
    }
}

/// R weight rows by P pairs of 8-token panels, each panel shaped
/// `[n_in][8]`. One accumulator of 16 tokens per row and pair.
#[target_feature(enable = "avx512f,avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_x16_avx512<W: LoadW4, const R: usize, const P: usize>(
    w: *const W,
    n_in: usize,
    panels: [[*const f32; 2]; P],
    y: *mut f32,
    n_out: usize,
    rb: usize,
    c0: usize,
    c_valid: usize,
) {
    let mut acc = [[_mm512_setzero_ps(); R]; P];
    let inputs = |k| {
        let mut v = [_mm512_setzero_ps(); P];
        for p in 0..P {
            let [a, b] = panels[p];
            let lo = _mm512_castpd256_pd512(_mm256_castps_pd(_mm256_loadu_ps(a.add(k * 8))));
            v[p] = _mm512_castpd_ps(_mm512_insertf64x4::<1>(lo, _mm256_castps_pd(_mm256_loadu_ps(b.add(k * 8)))));
        }
        v
    };
    let paired = if std::mem::size_of::<W>() == 2 { n_in / 2 * 2 } else { 0 };
    for k in (0..paired).step_by(2) {
        let (a, b) = (inputs(k), inputs(k + 1));
        for r in 0..R {
            let [u, v] = W::pair16(w.add(r * n_in + k));
            for p in 0..P {
                acc[p][r] = _mm512_fmadd_ps(u, a[p], acc[p][r]);
                acc[p][r] = _mm512_fmadd_ps(v, b[p], acc[p][r]);
            }
        }
    }
    for k in paired..n_in {
        let xv = inputs(k);
        for r in 0..R {
            let v = W::bcast16(w.add(r * n_in + k));
            for p in 0..P {
                acc[p][r] = _mm512_fmadd_ps(v, xv[p], acc[p][r]);
            }
        }
    }
    for p in 0..P {
        store_x16(acc[p], y, n_out, rb, c0 + 16 * p, (c_valid - 16 * p).min(16));
    }
}

/// Keep the output transpose separate from the products so all
/// 16 accumulators stay in registers over the input columns.
#[target_feature(enable = "avx512f,avx2,fma")]
#[inline(never)]
unsafe fn store_x16<const R: usize>(acc: [__m512; R], y: *mut f32, n_out: usize, rb: usize, c0: usize, c_valid: usize) {
    let y = y.add(c0 * n_out + rb);
    if R == 16 {
        let v = transpose16(std::array::from_fn(|i| acc[i]));
        for (c, &out) in v.iter().take(c_valid).enumerate() {
            _mm512_storeu_ps(y.add(c * n_out), out);
        }
    } else {
        debug_assert_eq!(R, 8);
        let lo = transpose8(std::array::from_fn(|i| _mm512_castps512_ps256(acc[i])));
        for (c, &out) in lo.iter().take(c_valid).enumerate() {
            _mm256_storeu_ps(y.add(c * n_out), out);
        }
        if c_valid > 8 {
            let hi = transpose8(std::array::from_fn(|i| {
                _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(acc[i])))
            }));
            for (c, &out) in hi.iter().take(c_valid - 8).enumerate() {
                _mm256_storeu_ps(y.add((c + 8) * n_out), out);
            }
        }
    }
}

/// Transpose a 16×16 tile. First transpose the 4×4 blocks within
/// lanes, then exchange the lanes between groups of four rows.
///
/// # Safety
/// The CPU has AVX-512F.
#[inline(always)]
pub(crate) unsafe fn transpose16(v: [__m512; 16]) -> [__m512; 16] {
    let mut f = [_mm512_setzero_ps(); 16];
    for r in (0..16).step_by(4) {
        let a = _mm512_unpacklo_ps(v[r], v[r + 1]);
        let b = _mm512_unpackhi_ps(v[r], v[r + 1]);
        let c = _mm512_unpacklo_ps(v[r + 2], v[r + 3]);
        let d = _mm512_unpackhi_ps(v[r + 2], v[r + 3]);
        f[r] = _mm512_shuffle_ps::<0x44>(a, c);
        f[r + 1] = _mm512_shuffle_ps::<0xee>(a, c);
        f[r + 2] = _mm512_shuffle_ps::<0x44>(b, d);
        f[r + 3] = _mm512_shuffle_ps::<0xee>(b, d);
    }
    let mut out = [_mm512_setzero_ps(); 16];
    for i in 0..4 {
        let a = _mm512_shuffle_f32x4::<0x44>(f[i], f[i + 4]);
        let b = _mm512_shuffle_f32x4::<0xee>(f[i], f[i + 4]);
        let c = _mm512_shuffle_f32x4::<0x44>(f[i + 8], f[i + 12]);
        let d = _mm512_shuffle_f32x4::<0xee>(f[i + 8], f[i + 12]);
        out[i] = _mm512_shuffle_f32x4::<0x88>(a, c);
        out[i + 4] = _mm512_shuffle_f32x4::<0xdd>(a, c);
        out[i + 8] = _mm512_shuffle_f32x4::<0x88>(b, d);
        out[i + 12] = _mm512_shuffle_f32x4::<0xdd>(b, d);
    }
    out
}

/// A routed expert often receives only one or two tokens. Put its
/// 16 weight rows in the vector lanes and broadcast each real input.
/// Each output still adds one column at a time in order.
///
/// # Safety
/// AVX-512F, AVX2 and FMA. `w` holds 16 rows of `kn` weights, `kn` a
/// multiple of 16. `xt` holds a panel of `kn` groups of eight tokens,
/// followed by a second such panel for BF16 with more than eight tokens.
/// `dst` holds 16 outputs per token at a stride of `stride` floats,
/// initialized to the partial sums of earlier blocks if `ADD` is set.
pub(super) unsafe fn gemm_short<W: LoadW4, const ADD: bool>(
    w: *const W,
    kn: usize,
    xt: *const f32,
    tokens: usize,
    dst: *mut f32,
    stride: usize,
) {
    #[target_feature(enable = "avx512f,avx2,fma")]
    unsafe fn product<W: LoadW4, const ADD: bool, const T: usize>(w: *const W, kn: usize, xt: *const f32, dst: *mut f32, stride: usize) {
        let mut sums = [_mm512_setzero_ps(); T];
        if ADD {
            for (c, sum) in sums.iter_mut().enumerate() {
                *sum = _mm512_loadu_ps(dst.add(c * stride));
            }
        }
        for k in (0..kn).step_by(16) {
            if let Some(cols) = W::packed_columns(w.add(k), kn, kn - k) {
                // Keep only eight packed columns live across the transpose.
                // Widen each pair once, then add it to every real token in order.
                for (j, &pair) in cols.iter().enumerate() {
                    let [lo, hi] = bf16_pair(pair);
                    for (c, sum) in sums.iter_mut().enumerate() {
                        let xp = xt.add((c / 8 * kn + k + 2 * j) * 8 + c % 8);
                        *sum = _mm512_fmadd_ps(lo, _mm512_set1_ps(*xp), *sum);
                        *sum = _mm512_fmadd_ps(hi, _mm512_set1_ps(*xp.add(8)), *sum);
                    }
                }
            } else {
                let cols = transpose16(std::array::from_fn(|i| W::load16(w.add(i * kn + k))));
                for (c, sum) in sums.iter_mut().enumerate() {
                    for (j, &weights) in cols.iter().enumerate() {
                        let x = _mm512_set1_ps(*xt.add((c / 8 * kn + k + j) * 8 + c % 8));
                        *sum = _mm512_fmadd_ps(weights, x, *sum);
                    }
                }
            }
        }
        for (c, &v) in sums.iter().enumerate() {
            _mm512_storeu_ps(dst.add(c * stride), v);
        }
    }
    debug_assert!(kn.is_multiple_of(16));
    macro_rules! go {
        ($tc:literal) => {
            product::<W, ADD, $tc>(w, kn, xt, dst, stride)
        };
    }
    if std::mem::size_of::<W>() == 2 && tokens > 8 {
        match tokens {
            9 => go!(9),
            10 => go!(10),
            11 => go!(11),
            12 => go!(12),
            _ => unreachable!("short panel of {tokens}"),
        }
    } else {
        crate::kernels::with_cols!(tokens, go);
    }
}

/// Store a blocked product, transposing its accumulators in 8x8
/// squares. A power-of-two output stride can send every token to the
/// same L1 set, so finish one panel of eight tokens at a time.
///
/// # Safety
/// AVX2. `rows` is a multiple of eight. `acc` holds one 16x16 tile per
/// group of 16 rows and pair of panels (padded on the right and below).
/// `y` covers `rows` outputs per token at a stride of `n_out` floats.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn gemm_store(acc: &[f32], rows: usize, t: usize, y: *mut f32, n_out: usize, short: bool) {
    let np = t.div_ceil(16);
    debug_assert!(rows.is_multiple_of(8));
    debug_assert_eq!(acc.len(), rows.div_ceil(16) * np * 256);
    debug_assert!(!short || t <= 8);
    for start in (0..t).step_by(8) {
        let valid = (t - start).min(8);
        let dst = y.add(start * n_out);
        for (g, a) in acc.as_chunks::<256>().0.iter().skip(start / 16).step_by(np).enumerate() {
            let dst = dst.add(16 * g);
            let count = (rows - 16 * g).min(16);
            if short && count == 16 {
                // gemm_short has already accumulated in token order.
                for c in 0..valid {
                    std::ptr::copy_nonoverlapping(a.as_ptr().add(16 * c), dst.add(c * n_out), 16);
                }
                continue;
            }
            for r in (0..count).step_by(8) {
                let v = transpose8(std::array::from_fn(|i| _mm256_loadu_ps(a.as_ptr().add(16 * (r + i) + start % 16))));
                for (c, &out) in v.iter().take(valid).enumerate() {
                    _mm256_storeu_ps(dst.add(c * n_out + r), out);
                }
            }
        }
    }
}

/// Add a column block of dequantized weights to each token panel's
/// partial sums. Up to six panels of eight tokens share each weight load.
/// The last one or two panels use the 16-token kernel, repeating
/// the last panel if needed. Only valid tokens are stored by the caller.
///
/// # Safety
/// [`avx512`] is true. `w` holds `rows` (8 or 16) rows of `kn` floats.
/// Starting at `xt` there are `tiles` panels, each containing `kn`
/// groups of eight floats with `stride` floats between panel starts.
/// `acc` holds a 16-by-16 tile for each pair of panels, rounded up.
pub unsafe fn gemm_acc_avx512(w: *const f32, rows: usize, kn: usize, xt: *const f32, stride: usize, tiles: usize, acc: *mut f32) {
    debug_assert!(matches!(rows, 8 | 16));
    // Six panels use 24 accumulators and share eight broadcasts
    // per column. Leave seven or eight panels to two smaller calls
    // instead of finishing with a single pair of panels.
    let mut full = 0;
    while tiles - full >= 3 {
        let count = match tiles - full {
            3 => 3,
            4 | 7 | 8 => 4,
            5 => 5,
            _ => 6,
        };
        let x = xt.add(full * stride);
        for r in (0..rows).step_by(8) {
            let w = w.add(r * kn);
            let a = acc.add(full / 2 * 256 + 16 * r);
            // An odd final panel is repeated in the unused lanes.
            match count {
                3 => gemm_acc::<8, 2, true>(w, kn, x, stride, a),
                4 => gemm_acc::<8, 2, false>(w, kn, x, stride, a),
                5 => gemm_acc::<8, 3, true>(w, kn, x, stride, a),
                _ => gemm_acc::<8, 3, false>(w, kn, x, stride, a),
            }
        }
        full += count;
    }
    if full < tiles {
        let x = xt.add(full * stride);
        let pitch = if full + 1 < tiles { stride } else { 0 };
        let a = acc.add(full / 2 * 256);
        if rows == 16 {
            gemm_acc::<16, 1, false>(w, kn, x, pitch, a);
        } else {
            gemm_acc::<8, 1, false>(w, kn, x, pitch, a);
        }
    }
}

/// Keep the row stride constant in the default block, and support
/// arbitrary block sizes and the last, possibly shorter, block.
#[inline(always)]
unsafe fn gemm_acc<const R: usize, const P: usize, const REPEAT_LAST: bool>(
    w: *const f32,
    kn: usize,
    xt: *const f32,
    stride: usize,
    acc: *mut f32,
) {
    if kn == 512 {
        gemm_acc_tile::<R, P, REPEAT_LAST, 512>(w, kn, xt, stride, acc)
    } else {
        gemm_acc_tile::<R, P, REPEAT_LAST, 0>(w, kn, xt, stride, acc)
    }
}

/// R rows by P pairs of panels. Each output keeps one fused
/// multiply-add chain, in column order across successive calls.
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn gemm_acc_tile<const R: usize, const P: usize, const REPEAT_LAST: bool, const K: usize>(
    w: *const f32,
    kn: usize,
    xt: *const f32,
    stride: usize,
    acc: *mut f32,
) {
    let kn = if K == 0 { kn } else { K };
    let mut a = [[_mm512_setzero_ps(); R]; P];
    for p in 0..P {
        for r in 0..R {
            a[p][r] = _mm512_loadu_ps(acc.add(256 * p + 16 * r));
        }
    }
    for k in 0..kn {
        let mut xv = [_mm512_setzero_ps(); P];
        for p in 0..P {
            let xa = xt.add(2 * p * stride + k * 8);
            let xb = if REPEAT_LAST && p + 1 == P { xa } else { xa.add(stride) };
            let lo = _mm512_castpd256_pd512(_mm256_castps_pd(_mm256_loadu_ps(xa)));
            xv[p] = _mm512_castpd_ps(_mm512_insertf64x4::<1>(lo, _mm256_castps_pd(_mm256_loadu_ps(xb))));
        }
        for r in 0..R {
            let v = _mm512_set1_ps(*w.add(r * kn + k));
            for p in 0..P {
                a[p][r] = _mm512_fmadd_ps(v, xv[p], a[p][r]);
            }
        }
    }
    for p in 0..P {
        for r in 0..R {
            _mm512_storeu_ps(acc.add(256 * p + 16 * r), a[p][r]);
        }
    }
}

/// The same blocked product as [`gemm_acc_avx512`] with AVX2. Share
/// each broadcast between two eight-token panels, with four rows in
/// flight. The last panel on its own uses eight rows.
///
/// # Safety
/// As [`gemm_acc_avx512`], with AVX2 and FMA.
pub unsafe fn gemm_acc_avx2(w: *const f32, rows: usize, kn: usize, xt: *const f32, stride: usize, tiles: usize, acc: *mut f32) {
    debug_assert!(matches!(rows, 8 | 16));
    for p in 0..tiles / 2 {
        let x = xt.add(2 * p * stride);
        for r in (0..rows).step_by(4) {
            gemm_acc_256::<4, 2>(w.add(r * kn), kn, x, stride, acc.add(256 * p + 16 * r));
        }
    }
    if !tiles.is_multiple_of(2) {
        let x = xt.add((tiles - 1) * stride);
        for r in (0..rows).step_by(8) {
            gemm_acc_256::<8, 1>(w.add(r * kn), kn, x, stride, acc.add(256 * (tiles / 2) + 16 * r));
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_acc_256<const R: usize, const P: usize>(w: *const f32, kn: usize, xt: *const f32, stride: usize, acc: *mut f32) {
    let mut a = [[_mm256_setzero_ps(); R]; P];
    for p in 0..P {
        for r in 0..R {
            a[p][r] = _mm256_loadu_ps(acc.add(8 * p + 16 * r));
        }
    }
    for k in 0..kn {
        let mut xv = [_mm256_setzero_ps(); P];
        for p in 0..P {
            xv[p] = _mm256_loadu_ps(xt.add(p * stride + k * 8));
        }
        for r in 0..R {
            let v = _mm256_set1_ps(*w.add(r * kn + k));
            for p in 0..P {
                a[p][r] = _mm256_fmadd_ps(v, xv[p], a[p][r]);
            }
        }
    }
    for p in 0..P {
        for r in 0..R {
            _mm256_storeu_ps(acc.add(8 * p + 16 * r), a[p][r]);
        }
    }
}

// ---- Q8 -----------------------------------------------------------------------------------------

/// Q8: R weight rows against TC quantized activation rows (token stride `n_in`).
#[inline(never)]
pub unsafe fn q8_dot_rows_tc<const R: usize, const TC: usize>(
    q: *const i8,
    s: *const f32,
    n_in: usize,
    xq: *const i8,
    xs: *const f32,
) -> [[f32; TC]; R] {
    if avx2() {
        q8_dot_rows_tc_avx2::<R, TC>(q, s, n_in, xq, xs)
    } else {
        q8_dot_rows_tc_scalar::<R, TC>(q, s, n_in, xq, xs)
    }
}

/// Scalar fallback of [`q8_dot_rows_tc`]: one integer sum per block of 32, scaled in f32.
unsafe fn q8_dot_rows_tc_scalar<const R: usize, const TC: usize>(
    q: *const i8,
    s: *const f32,
    n_in: usize,
    xq: *const i8,
    xs: *const f32,
) -> [[f32; TC]; R] {
    let bpr = n_in / 32;
    let mut out = [[0f32; TC]; R];
    for r in 0..R {
        for c in 0..TC {
            let mut acc = 0f32;
            for b in 0..bpr {
                let mut sum = 0i32;
                for j in 0..32 {
                    sum += *q.add(r * n_in + b * 32 + j) as i32 * *xq.add(c * n_in + b * 32 + j) as i32;
                }
                acc += sum as f32 * *s.add(r * bpr + b) * *xs.add(c * bpr + b);
            }
            out[r][c] = acc;
        }
    }
    out
}

#[target_feature(enable = "avx2,fma")]
unsafe fn q8_dot_rows_tc_avx2<const R: usize, const TC: usize>(
    q: *const i8,
    s: *const f32,
    n_in: usize,
    xq: *const i8,
    xs: *const f32,
) -> [[f32; TC]; R] {
    let bpr = n_in / 32;
    let ones = _mm256_set1_epi16(1);
    let mut accf = [[_mm256_setzero_ps(); TC]; R];
    for b in 0..bpr {
        let k = b * 32;
        let mut xv = [_mm256_setzero_si256(); TC];
        for c in 0..TC {
            xv[c] = _mm256_loadu_si256(xq.add(c * n_in + k) as *const __m256i);
        }
        for r in 0..R {
            let wv = _mm256_loadu_si256(q.add(r * n_in + k) as *const __m256i);
            let wabs = _mm256_sign_epi8(wv, wv);
            let d = *s.add(r * bpr + b);
            for c in 0..TC {
                let xsgn = _mm256_sign_epi8(xv[c], wv);
                let p16 = _mm256_maddubs_epi16(wabs, xsgn);
                let p32 = _mm256_madd_epi16(p16, ones);
                let scale = _mm256_set1_ps(d * *xs.add(c * bpr + b));
                accf[r][c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), scale, accf[r][c]);
            }
        }
    }
    let mut out = [[0f32; TC]; R];
    for r in 0..R {
        for c in 0..TC {
            out[r][c] = hsum(accf[r][c]);
        }
    }
    out
}

/// A pair of the native matrices' 32-value blocks in one register,
/// unsigned for VNNI. Scales are loaded for the full tile of pairs.
pub(super) trait RowPair {
    const Q4: bool;
    fn shape(&self) -> (usize, usize);
    /// Native code and scale storage in block order. Each block has
    /// 16 bytes and an f16 scale (Q4), or 32 bytes and an f32 scale
    /// (Q8). Both formats have a scale byte per eight code bytes.
    fn streams(&self) -> (*const i8, *const i8);
    /// Requires AVX-512F, AVX-512 BW and F16C. Read blocks `k` and `k + bpr`.
    unsafe fn pair(&self, k: usize, bpr: usize) -> __m512i;
    /// With the same features, load a tile of Q4 scales (one per
    /// row for two or four pairs) or a single pair of Q8 scales
    /// broadcast over the two halves of the register.
    unsafe fn scales<const PAIRS: usize>(&self, k: usize, bpr: usize) -> __m512;
}

impl RowPair for crate::quant::QMatrix {
    const Q4: bool = false;

    fn shape(&self) -> (usize, usize) {
        (self.n_out, self.n_in)
    }

    #[inline(always)]
    fn streams(&self) -> (*const i8, *const i8) {
        (self.q.as_ptr().cast(), self.scales.as_ptr().cast())
    }

    #[inline(always)]
    unsafe fn pair(&self, k: usize, bpr: usize) -> __m512i {
        let p = self.q.as_ptr();
        let a = _mm256_loadu_si256(p.add(k * 32).cast());
        let b = _mm256_loadu_si256(p.add((k + bpr) * 32).cast());
        let v = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a), b);
        _mm512_xor_si512(v, _mm512_set1_epi8(-128))
    }

    #[inline(always)]
    unsafe fn scales<const PAIRS: usize>(&self, k: usize, bpr: usize) -> __m512 {
        debug_assert_eq!(PAIRS, 1);
        let d = self.scales.as_ptr().add(k);
        _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(*d), _mm512_set1_ps(*d.add(bpr)))
    }
}

impl RowPair for crate::quant::Q4Matrix {
    const Q4: bool = true;

    fn shape(&self) -> (usize, usize) {
        (self.n_out, self.n_in)
    }

    #[inline(always)]
    fn streams(&self) -> (*const i8, *const i8) {
        (self.q.as_ptr().cast(), self.scales.as_ptr().cast())
    }

    #[inline(always)]
    unsafe fn pair(&self, k: usize, bpr: usize) -> __m512i {
        let p = self.q.as_ptr();
        let a = _mm_loadu_si128(p.add(k * 16).cast());
        let b = _mm_loadu_si128(p.add((k + bpr) * 16).cast());
        let v = _mm512_mask_broadcast_i32x4(_mm512_broadcast_i32x4(a), 0xff00, b);
        let v = _mm512_mask_srli_epi16::<4>(v, 0xff00_ff00, v);
        _mm512_and_si512(v, _mm512_set1_epi8(15))
    }

    #[inline(always)]
    unsafe fn scales<const PAIRS: usize>(&self, k: usize, bpr: usize) -> __m512 {
        debug_assert!(matches!(PAIRS, 2 | 4));
        let d = self.scales.as_ptr().add(k);
        let at = |i: usize| if i < 2 * PAIRS { *d.add(i * bpr) as i16 } else { 0 };
        let raw = _mm_setr_epi16(at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7));
        _mm512_zextps256_ps512(_mm256_cvtph_ps(raw))
    }
}

/// Native Q8 and Q4 matrix kernels. Return the first row
/// left for the two-row or scalar kernels.
///
/// # Safety
/// `xq`, `xs`, and for Q4 also `sums`, cover TC activation rows. `y`
/// covers TC rows of outputs. `r0..r1` is within the matrix.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn native_rows<const TC: usize, W: RowPair>(
    m: &W,
    xq: *const i8,
    xs: *const f32,
    sums: *const i32,
    y: *mut f32,
    r0: usize,
    r1: usize,
) -> usize {
    if r1 - r0 < 4 {
        return r0;
    }
    if !crate::kernels::i8gemm::available() {
        if crate::kernels::i8gemm::enabled() {
            return native_vnni256::<TC, W>(m, xq, xs, sums, y, r0, r1);
        }
        if W::Q4 && avx2() {
            return native_q4_avx2::<TC, W>(m, xq, xs, sums, y, r0, r1);
        }
        return r0;
    }
    // Eight Q4 rows share a single scale conversion and correction.
    let mut r = r0;
    if W::Q4 && r1 - r >= 8 {
        r = native_vnni::<4, TC, W>(m, xq, xs, sums, y, r, r1);
    }
    if r1 - r >= 4 {
        r = native_vnni::<2, TC, W>(m, xq, xs, sums, y, r, r1);
    }
    r
}

/// As [`native_rows`], with AVX-VNNI, AVX2, FMA and F16C.
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn native_vnni256<const TC: usize, W: RowPair>(
    m: &W,
    xq: *const i8,
    xs: *const f32,
    sums: *const i32,
    y: *mut f32,
    r: usize,
    r1: usize,
) -> usize {
    native_256::<TC, W, true>(m, xq, xs, sums, y, r, r1)
}

/// As [`native_rows`], with AVX2, FMA, F16C and Q4 weights.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn native_q4_avx2<const TC: usize, W: RowPair>(
    m: &W,
    xq: *const i8,
    xs: *const f32,
    sums: *const i32,
    y: *mut f32,
    r: usize,
    r1: usize,
) -> usize {
    debug_assert!(W::Q4);
    native_256::<TC, W, false>(m, xq, xs, sums, y, r, r1)
}

/// Four rows share one conversion of their f16 scales, activation
/// loads, Q4 corrections and reduction. AVX-VNNI uses unsigned
/// weights and signed activations. For Q8 undo the +128 weight
/// bias with one correction per activation, shared by all rows.
///
/// # Safety
/// As [`native_rows`] with AVX2, FMA and F16C. The VNNI case
/// also requires AVX-VNNI. Only Q4 can use the plain AVX2 case.
#[inline(always)]
unsafe fn native_256<const TC: usize, W: RowPair, const VNNI: bool>(
    m: &W,
    xq: *const i8,
    xs: *const f32,
    sums: *const i32,
    y: *mut f32,
    mut r: usize,
    r1: usize,
) -> usize {
    let (rows, n) = m.shape();
    let bpr = n / 32;
    let (codes, scales) = m.streams();
    debug_assert!(W::Q4 || VNNI);
    let zero = _mm256_setzero_si256();
    let sign = _mm256_set1_epi8(-128);
    let bytes = if W::Q4 { 16 } else { 32 };
    let step = 4 * bytes;
    let end = r1 * bpr * bytes;
    const AHEAD: usize = 16 * 1024;
    // Prefetch in file order as in the AVX-512 kernel below.
    while r + 4 <= r1 {
        let start = r * bpr * bytes;
        let lead = if end - start >= AHEAD + step * bpr { start + AHEAD } else { start };
        let mut acc = [[_mm256_setzero_ps(); TC]; 4];
        let mut corr = [_mm_setzero_ps(); TC];
        for b in 0..bpr {
            let at = lead + b * step;
            _mm_prefetch::<_MM_HINT_T0>(codes.add(at));
            if step >= 128 {
                _mm_prefetch::<_MM_HINT_T0>(codes.add(at + 64));
            }
            if (b * step).is_multiple_of(512) {
                _mm_prefetch::<_MM_HINT_T0>(scales.add(at / 8));
            }
            let mut xv = [zero; TC];
            let mut bias = [zero; TC];
            for c in 0..TC {
                xv[c] = _mm256_loadu_si256(xq.add(c * n + b * 32).cast());
                if VNNI && !W::Q4 {
                    bias[c] = _mm256_sub_epi32(zero, _mm256_dpbusd_avx_epi32(zero, sign, xv[c]));
                }
            }
            let mut factors = [_mm_setzero_ps(); TC];
            if W::Q4 {
                // Convert four block scales in one F16C instruction.
                let at = |j: usize| *scales.cast::<i16>().add((r + j) * bpr + b);
                let d = _mm_cvtph_ps(_mm_setr_epi16(at(0), at(1), at(2), at(3), 0, 0, 0, 0));
                for c in 0..TC {
                    factors[c] = _mm_mul_ps(d, _mm_set1_ps(*xs.add(c * bpr + b)));
                    let ss = _mm_set1_ps(*sums.add(c * bpr + b) as f32);
                    corr[c] = _mm_add_ps(corr[c], _mm_mul_ps(factors[c], ss));
                }
            }
            for j in 0..4 {
                let k = (r + j) * bpr + b;
                let w = if W::Q4 {
                    let raw = _mm256_broadcastsi128_si256(_mm_loadu_si128(codes.add(16 * k).cast()));
                    // The two 128-bit lanes hold the low and high nibbles.
                    let v = _mm256_srlv_epi32(raw, _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4));
                    _mm256_and_si256(v, _mm256_set1_epi8(15))
                } else {
                    _mm256_xor_si256(_mm256_loadu_si256(codes.add(32 * k).cast()), sign)
                };
                for c in 0..TC {
                    let p = if VNNI {
                        _mm256_dpbusd_avx_epi32(bias[c], w, xv[c])
                    } else {
                        // Nibbles times signed bytes fit the pairwise i16 sums.
                        _mm256_madd_epi16(_mm256_maddubs_epi16(w, xv[c]), _mm256_set1_epi16(1))
                    };
                    let ds = if W::Q4 {
                        _mm256_permutevar8x32_ps(_mm256_castps128_ps256(factors[c]), _mm256_set1_epi32(j as i32))
                    } else {
                        _mm256_set1_ps(*scales.cast::<f32>().add(k) * *xs.add(c * bpr + b))
                    };
                    acc[j][c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), ds, acc[j][c]);
                }
            }
        }
        for c in 0..TC {
            // Keep hsum's exact 4 + 2 + 1 addition order.
            let halves = |x, y| _mm256_add_ps(_mm256_permute2f128_ps::<0x20>(x, y), _mm256_permute2f128_ps::<0x31>(x, y));
            let a = halves(acc[0][c], acc[2][c]);
            let b = halves(acc[1][c], acc[3][c]);
            let v = _mm256_add_ps(_mm256_shuffle_ps::<0x44>(a, b), _mm256_shuffle_ps::<0xee>(a, b));
            let v = _mm256_add_ps(v, _mm256_permute_ps::<0xb1>(v));
            let mut sum = _mm_shuffle_ps::<0x88>(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
            if W::Q4 {
                sum = _mm_sub_ps(sum, _mm_mul_ps(corr[c], _mm_set1_ps(8.)));
            }
            _mm_storeu_ps(y.add(c * rows + r), sum);
        }
        r += 4;
    }
    r
}

/// Each half of a register keeps a row's eight floating sums,
/// following the AVX2 kernel's fused multiply-adds and reduction.
/// Q8 subtracts 128 times four activations' sum from each group
/// before scaling, Q4 accumulates its correction separately as in
/// [`q4_dot_rows_tc_avx2`].
///
/// # Safety
/// As [`native_rows`] with AVX-512F, BW and VNNI.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma,f16c")]
unsafe fn native_vnni<const PAIRS: usize, const TC: usize, W: RowPair>(
    m: &W,
    xq: *const i8,
    xs: *const f32,
    sums: *const i32,
    y: *mut f32,
    mut r: usize,
    r1: usize,
) -> usize {
    let (rows, n) = m.shape();
    let bpr = n / 32;
    // The 4 or 8 simultaneous row streams can be hard for the
    // hardware prefetcher to follow. Read ahead in file order,
    // once per line of codes and once per line of scales.
    let (codes, scales) = m.streams();
    let bytes = if W::Q4 { 16 } else { 32 };
    let step = 2 * PAIRS * bytes;
    let end = r1 * bpr * bytes;
    const AHEAD: usize = 16 * 1024;
    while r + 2 * PAIRS <= r1 {
        let start = r * bpr * bytes;
        let lead = if end - start >= AHEAD + step * bpr { start + AHEAD } else { start };
        let mut acc = [[_mm512_setzero_ps(); TC]; PAIRS];
        let mut corr = [_mm512_setzero_ps(); TC];
        for b in 0..bpr {
            let at = lead + b * step;
            // The full tile is inside the task for either lead.
            _mm_prefetch::<_MM_HINT_T0>(codes.add(at));
            if step >= 128 {
                _mm_prefetch::<_MM_HINT_T0>(codes.add(at + 64));
            }
            if (b * step).is_multiple_of(512) {
                _mm_prefetch::<_MM_HINT_T0>(scales.add(at / 8));
            }
            let mut xv = [_mm512_setzero_si512(); TC];
            let mut bias = [_mm512_setzero_si512(); TC];
            for c in 0..TC {
                xv[c] = _mm512_broadcast_i64x4(_mm256_loadu_si256(xq.add(c * n + 32 * b).cast()));
                if !W::Q4 {
                    let t = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8(-128), xv[c]);
                    bias[c] = _mm512_sub_epi32(_mm512_setzero_si512(), t);
                }
            }
            // One Q4 scale product and one correction per output row
            // suffice for all eight partial dots of a block.
            let mut factors = [_mm512_setzero_ps(); TC];
            if W::Q4 {
                let scale = m.scales::<PAIRS>(r * bpr + b, bpr);
                for c in 0..TC {
                    factors[c] = _mm512_mul_ps(scale, _mm512_set1_ps(*xs.add(c * bpr + b)));
                    let ss = _mm512_set1_ps(*sums.add(c * bpr + b) as f32);
                    corr[c] = _mm512_add_ps(corr[c], _mm512_mul_ps(factors[c], ss));
                }
            }
            for j in 0..PAIRS {
                let k = (r + 2 * j) * bpr + b;
                let w = m.pair(k, bpr);
                for c in 0..TC {
                    let p = _mm512_dpbusd_epi32(bias[c], w, xv[c]);
                    let ds = if W::Q4 {
                        // Broadcast two row scales to their respective halves.
                        let ix = _mm512_mask_blend_epi32(0xff00, _mm512_set1_epi32((2 * j) as i32), _mm512_set1_epi32((2 * j + 1) as i32));
                        _mm512_permutexvar_ps(ix, factors[c])
                    } else {
                        _mm512_mul_ps(m.scales::<1>(k, bpr), _mm512_set1_ps(*xs.add(c * bpr + b)))
                    };
                    acc[j][c] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), ds, acc[j][c]);
                }
            }
        }
        // Keep hsum's 4 + 2 + 1 reduction order. Each 128-bit lane
        // holds one row after summing the halves of four partial dots.
        for c in 0..TC {
            let halves = |a, b| _mm512_add_ps(_mm512_shuffle_f32x4::<0x88>(a, b), _mm512_shuffle_f32x4::<0xdd>(a, b));
            let a = halves(acc[0][c], acc[1][c]);
            let b = if PAIRS == 4 { halves(acc[2][c], acc[3][c]) } else { a };
            // Two partial sums of row i followed by two of row i + 4.
            let v = _mm512_add_ps(_mm512_shuffle_ps::<0x44>(a, b), _mm512_shuffle_ps::<0xee>(a, b));
            let v = _mm512_add_ps(v, _mm512_permute_ps::<0xb1>(v));
            let order = _mm512_setr_epi32(0, 4, 8, 12, 2, 6, 10, 14, 0, 0, 0, 0, 0, 0, 0, 0);
            let mut sum = _mm512_castps512_ps256(_mm512_permutexvar_ps(order, v));
            if W::Q4 {
                sum = _mm256_sub_ps(sum, _mm256_mul_ps(_mm512_castps512_ps256(corr[c]), _mm256_set1_ps(8.0)));
            }
            let dst = y.add(c * rows + r);
            if PAIRS == 4 {
                _mm256_storeu_ps(dst, sum);
            } else {
                _mm_storeu_ps(dst, _mm256_castps256_ps128(sum));
            }
        }
        r += 2 * PAIRS;
    }
    r
}

/// Q8 decode for one token: rows `r0..r1` of `m` against activation row (`xq`, `xs`), into `y[r]`.
pub unsafe fn q8_rows_t1(m: &crate::quant::QMatrix, xq: *const i8, xs: *const f32, y: *mut f32, r0: usize, r1: usize) {
    let n_in = m.n_in;
    let bpr = n_in / 32;
    let mut r = native_rows::<1, _>(m, xq, xs, std::ptr::null(), y, r0, r1);
    while r + 2 <= r1 {
        let o = q8_dot_rows_tc::<2, 1>(m.q.as_ptr().add(r * n_in), m.scales.as_ptr().add(r * bpr), n_in, xq, xs);
        *y.add(r) = o[0][0];
        *y.add(r + 1) = o[1][0];
        r += 2;
    }
    if r < r1 {
        let o = q8_dot_rows_tc::<1, 1>(m.q.as_ptr().add(r * n_in), m.scales.as_ptr().add(r * bpr), n_in, xq, xs);
        *y.add(r) = o[0][0];
    }
}

// ---- Q4_0 ---------------------------------------------------------------------------------------

/// Q4_0: R weight rows against TC quantized activation rows. Nibbles are used unsigned (0..15) and
/// the +8 offset is folded in via the block sums of x.
#[inline(never)]
pub unsafe fn q4_dot_rows_tc<const R: usize, const TC: usize>(
    q: *const u8,
    s: *const u16,
    n_in: usize,
    xq: *const i8,
    xs: *const f32,
    xsums: *const i32,
) -> [[f32; TC]; R] {
    if avx2() {
        q4_dot_rows_tc_avx2::<R, TC>(q, s, n_in, xq, xs, xsums)
    } else {
        q4_dot_rows_tc_scalar::<R, TC>(q, s, n_in, xq, xs)
    }
}

/// Scalar fallback of [`q4_dot_rows_tc`]: signed nibbles (`q - 8`), one integer sum per block.
unsafe fn q4_dot_rows_tc_scalar<const R: usize, const TC: usize>(
    q: *const u8,
    s: *const u16,
    n_in: usize,
    xq: *const i8,
    xs: *const f32,
) -> [[f32; TC]; R] {
    let bpr = n_in / 32;
    let half_row = n_in / 2;
    let mut out = [[0f32; TC]; R];
    for r in 0..R {
        for c in 0..TC {
            let mut acc = 0f32;
            for b in 0..bpr {
                let blk = q.add(r * half_row + b * 16);
                let mut sum = 0i32;
                for j in 0..16 {
                    let v = *blk.add(j);
                    sum += ((v & 15) as i32 - 8) * *xq.add(c * n_in + b * 32 + j) as i32;
                    sum += ((v >> 4) as i32 - 8) * *xq.add(c * n_in + b * 32 + j + 16) as i32;
                }
                acc += sum as f32 * f16_to_f32(*s.add(r * bpr + b)) * *xs.add(c * bpr + b);
            }
            out[r][c] = acc;
        }
    }
    out
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4_dot_rows_tc_avx2<const R: usize, const TC: usize>(
    q: *const u8,
    s: *const u16,
    n_in: usize,
    xq: *const i8,
    xs: *const f32,
    xsums: *const i32,
) -> [[f32; TC]; R] {
    let bpr = n_in / 32;
    let half_row = n_in / 2;
    let ones = _mm256_set1_epi16(1);
    let m0f = _mm_set1_epi8(0x0F);
    let mut accf = [[_mm256_setzero_ps(); TC]; R];
    let mut corr = [[0f32; TC]; R];
    for b in 0..bpr {
        let k = b * 32;
        let mut xv = [_mm256_setzero_si256(); TC];
        for c in 0..TC {
            xv[c] = _mm256_loadu_si256(xq.add(c * n_in + k) as *const __m256i);
        }
        for r in 0..R {
            let bytes = _mm_loadu_si128(q.add(r * half_row + b * 16) as *const __m128i);
            let lo = _mm_and_si128(bytes, m0f);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(bytes), m0f);
            let wv = _mm256_set_m128i(hi, lo); // elements 0..15 = low nibbles, 16..31 = high nibbles
            let d = f16c_to_f32(*s.add(r * bpr + b));
            for c in 0..TC {
                let p16 = _mm256_maddubs_epi16(wv, xv[c]);
                let p32 = _mm256_madd_epi16(p16, ones);
                let sc = d * *xs.add(c * bpr + b);
                accf[r][c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(sc), accf[r][c]);
                corr[r][c] += sc * *xsums.add(c * bpr + b) as f32;
            }
        }
    }
    let mut out = [[0f32; TC]; R];
    for r in 0..R {
        for c in 0..TC {
            out[r][c] = hsum(accf[r][c]) - 8.0 * corr[r][c];
        }
    }
    out
}

/// Q4 decode for one token: rows `r0..r1` of `m` against activation row, into `y[r]`.
pub unsafe fn q4_rows_t1(m: &crate::quant::Q4Matrix, xq: *const i8, xs: *const f32, xsums: *const i32, y: *mut f32, r0: usize, r1: usize) {
    let n_in = m.n_in;
    let bpr = n_in / 32;
    let mut r = native_rows::<1, _>(m, xq, xs, xsums, y, r0, r1);
    while r + 2 <= r1 {
        let o = q4_dot_rows_tc::<2, 1>(m.q.as_ptr().add(r * n_in / 2), m.scales.as_ptr().add(r * bpr), n_in, xq, xs, xsums);
        *y.add(r) = o[0][0];
        *y.add(r + 1) = o[1][0];
        r += 2;
    }
    if r < r1 {
        let o = q4_dot_rows_tc::<1, 1>(m.q.as_ptr().add(r * n_in / 2), m.scales.as_ptr().add(r * bpr), n_in, xq, xs, xsums);
        *y.add(r) = o[0][0];
    }
}

/// Horizontally add eight scores in parallel. Each key keeps the
/// scalar dot's original order of additions from lane zero to seven.
#[inline(always)]
unsafe fn score_sums(rows: [__m256; 8]) -> __m256 {
    let mut sum = _mm256_setzero_ps();
    for lane in transpose8(rows) {
        sum = _mm256_add_ps(sum, lane);
    }
    sum
}

/// Complete groups of eight keys, with two keys in each accumulator.
/// Load whole vectors of keys (including half keys) and queries, then
/// add products 0..8 and 8..16 in order, without contracting to an FMA.
///
/// # Safety
/// As `dots_avx2`, with AVX-512F, `hd` a multiple of 16 and `n` a
/// multiple of eight.
#[target_feature(enable = "avx512f,avx2,f16c")]
unsafe fn dots_avx512<T: crate::kernels::KvElem>(q: *const f32, hd: usize, keys: *const T, stride: usize, n: usize, out: *mut f32) {
    for row in (0..n).step_by(8) {
        let keys = keys.add(row * stride);
        let mut acc = [_mm512_setzero_ps(); 4];
        for i in (0..hd).step_by(16) {
            let qv = _mm512_loadu_ps(q.add(i));
            for (j, sum) in acc.iter_mut().enumerate() {
                let a = _mm512_mul_ps(qv, T::ld16(keys.add(j * stride + i)));
                let b = _mm512_mul_ps(qv, T::ld16(keys.add((j + 4) * stride + i)));
                *sum = _mm512_add_ps(*sum, _mm512_shuffle_f32x4::<0x44>(a, b));
                *sum = _mm512_add_ps(*sum, _mm512_shuffle_f32x4::<0xee>(a, b));
            }
        }
        let mut rows = [_mm256_setzero_ps(); 8];
        for j in 0..4 {
            rows[j] = _mm512_castps512_ps256(acc[j]);
            rows[j + 4] = _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(acc[j])));
        }
        _mm256_storeu_ps(out.add(row), score_sums(rows));
    }
}

/// `out[j] = dot(q, keys[j * stride..])` for `n` keys of `hd` values, with the bits of
/// `kernels::dot`: 8 partial sums per product (a multiply then an add, no FMA) added up in order,
/// then the leftover elements. Eight keys go at a time, so eight independent sums are in flight
/// instead of one that waits for each of its additions.
///
/// # Safety
/// The CPU has AVX2; `q` covers `hd` values, `keys` `(n - 1) * stride + hd`, `out` `n`.
#[target_feature(enable = "avx2,f16c")]
pub unsafe fn dots_avx2<T: crate::kernels::KvElem>(q: *const f32, hd: usize, keys: *const T, stride: usize, n: usize, out: *mut f32) {
    #[inline(always)]
    unsafe fn pass<T: crate::kernels::KvElem, const K: usize>(q: *const f32, hd: usize, keys: *const T, stride: usize, out: *mut f32) {
        let chunks = hd / 8;
        let mut acc = [_mm256_setzero_ps(); K];
        for i in 0..chunks {
            let qv = _mm256_loadu_ps(q.add(8 * i));
            for k in 0..K {
                acc[k] = _mm256_add_ps(acc[k], _mm256_mul_ps(qv, T::ld8(keys.add(k * stride + 8 * i))));
            }
        }
        if K == 8 && hd.is_multiple_of(8) {
            let rows = std::array::from_fn(|i| acc[i]);
            _mm256_storeu_ps(out, score_sums(rows));
            return;
        }
        for k in 0..K {
            let mut a = [0f32; 8];
            _mm256_storeu_ps(a.as_mut_ptr(), acc[k]);
            let mut s = a.iter().sum::<f32>();
            for i in chunks * 8..hd {
                s += *q.add(i) * (*keys.add(k * stride + i)).f32();
            }
            *out.add(k) = s;
        }
    }
    let mut j = 0;
    if n >= 8 && hd.is_multiple_of(16) && avx512() {
        j = n / 8 * 8;
        dots_avx512(q, hd, keys, stride, j, out);
    }
    while j + 8 <= n {
        pass::<T, 8>(q, hd, keys.add(j * stride), stride, out.add(j));
        j += 8;
    }
    if j + 4 <= n {
        pass::<T, 4>(q, hd, keys.add(j * stride), stride, out.add(j));
        j += 4;
    }
    while j < n {
        pass::<T, 1>(q, hd, keys.add(j * stride), stride, out.add(j));
        j += 1;
    }
}

/// `out[r][c] = sum_j w[r * ws + j] * values[j * stride + c]` for the first columns `c` of `hd`,
/// from zero (or, with `add`, from what `out` holds) in order of `j`, a multiply then an add (the
/// bits of an `axpy` per key into the row); returns the number of columns done (the rest is the
/// caller's). The sums of up to six
/// rows stay in registers while the keys pass, so each value is loaded once for
/// the rows that share it and nothing is stored per key.
///
/// # Safety
/// [`avx2`] is true; `w` holds `rows` rows of `n` weights `ws` apart, `values` covers
/// `(n - 1) * stride + hd`, `out` is `rows * hd`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn weighted_values<T: crate::kernels::KvElem>(
    w: *const f32,
    ws: usize,
    rows: usize,
    n: usize,
    values: *const T,
    stride: usize,
    hd: usize,
    out: *mut f32,
    add: bool,
) -> usize {
    let wide = avx512();
    let mut r = 0;
    let mut done = 0;
    // With fewer query heads in flight, keep more columns of
    // each head in registers and reuse each weight across them.
    while r < rows {
        let left = rows - r;
        // Up to 24 accumulators. With seven or eight rows left, prefer
        // 4+3 or 4+4 to a final block of only one or two rows.
        let g = if !wide {
            left.min(2)
        } else if left == 7 || left == 8 {
            4
        } else {
            left.min(6)
        };
        let pass = match (wide, g) {
            (true, 1) if hd.is_multiple_of(256) => weighted_avx512::<T, 1, 16>,
            (true, 1) if hd.is_multiple_of(192) => weighted_avx512::<T, 1, 12>,
            (true, 1) if hd.is_multiple_of(128) => weighted_avx512::<T, 1, 8>,
            (true, 1) if hd.is_multiple_of(96) => weighted_avx512::<T, 1, 6>,
            (true, 1) => weighted_avx512::<T, 1, 4>,
            (true, 2) if hd.is_multiple_of(128) => weighted_avx512::<T, 2, 8>,
            (true, 2) if hd.is_multiple_of(96) => weighted_avx512::<T, 2, 6>,
            (true, 2) => weighted_avx512::<T, 2, 4>,
            (true, 3) if hd.is_multiple_of(128) => weighted_avx512::<T, 3, 8>,
            (true, 3) if hd.is_multiple_of(96) => weighted_avx512::<T, 3, 6>,
            (true, 3) => weighted_avx512::<T, 3, 4>,
            (true, 4) if hd.is_multiple_of(96) => weighted_avx512::<T, 4, 6>,
            (true, 4) => weighted_avx512::<T, 4, 4>,
            (true, 5) => weighted_avx512::<T, 5, 4>,
            (true, _) => weighted_avx512::<T, 6, 4>,
            (false, 1) if hd.is_multiple_of(64) => weighted_avx2::<T, 1, 8>,
            (false, 1) => weighted_avx2::<T, 1, 4>,
            (false, _) => weighted_avx2::<T, 2, 4>,
        };
        done = pass(w.add(r * ws), ws, n, values, stride, hd, out.add(r * hd), add);
        r += g;
    }
    done
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx2,f16c")]
unsafe fn weighted_avx512<T: crate::kernels::KvElem, const R: usize, const V: usize>(
    w: *const f32,
    ws: usize,
    n: usize,
    values: *const T,
    stride: usize,
    hd: usize,
    out: *mut f32,
    add: bool,
) -> usize {
    let z = _mm512_setzero_ps();
    let mut c = 0;
    while c + 16 * V <= hd {
        let mut acc = [[z; V]; R];
        if add {
            for (r, a) in acc.iter_mut().enumerate() {
                *a = std::array::from_fn(|q| _mm512_loadu_ps(out.add(r * hd + c + 16 * q)));
            }
        }
        for j in 0..n {
            let p = values.add(j * stride + c);
            let v: [__m512; V] = std::array::from_fn(|i| T::ld16(p.add(i * 16)));
            for r in 0..R {
                let x = _mm512_set1_ps(*w.add(r * ws + j));
                for q in 0..V {
                    acc[r][q] = _mm512_add_ps(acc[r][q], _mm512_mul_ps(x, v[q]));
                }
            }
        }
        for r in 0..R {
            for q in 0..V {
                _mm512_storeu_ps(out.add(r * hd + c + 16 * q), acc[r][q]);
            }
        }
        c += 16 * V;
    }
    while c + 16 <= hd {
        let mut acc = [z; R];
        if add {
            acc = std::array::from_fn(|r| _mm512_loadu_ps(out.add(r * hd + c)));
        }
        for j in 0..n {
            let v = T::ld16(values.add(j * stride + c));
            for r in 0..R {
                acc[r] = _mm512_add_ps(acc[r], _mm512_mul_ps(_mm512_set1_ps(*w.add(r * ws + j)), v));
            }
        }
        for r in 0..R {
            _mm512_storeu_ps(out.add(r * hd + c), acc[r]);
        }
        c += 16;
    }
    c
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,f16c")]
unsafe fn weighted_avx2<T: crate::kernels::KvElem, const R: usize, const V: usize>(
    w: *const f32,
    ws: usize,
    n: usize,
    values: *const T,
    stride: usize,
    hd: usize,
    out: *mut f32,
    add: bool,
) -> usize {
    let z = _mm256_setzero_ps();
    let mut c = 0;
    while c + 8 * V <= hd {
        let mut acc = [[z; V]; R];
        if add {
            for (r, a) in acc.iter_mut().enumerate() {
                *a = std::array::from_fn(|q| _mm256_loadu_ps(out.add(r * hd + c + 8 * q)));
            }
        }
        for j in 0..n {
            let p = values.add(j * stride + c);
            let v: [__m256; V] = std::array::from_fn(|i| T::ld8(p.add(i * 8)));
            for r in 0..R {
                let x = _mm256_set1_ps(*w.add(r * ws + j));
                for q in 0..V {
                    acc[r][q] = _mm256_add_ps(acc[r][q], _mm256_mul_ps(x, v[q]));
                }
            }
        }
        for r in 0..R {
            for q in 0..V {
                _mm256_storeu_ps(out.add(r * hd + c + 8 * q), acc[r][q]);
            }
        }
        c += 8 * V;
    }
    while c + 8 <= hd {
        let mut acc = [z; R];
        if add {
            acc = std::array::from_fn(|r| _mm256_loadu_ps(out.add(r * hd + c)));
        }
        for j in 0..n {
            let v = T::ld8(values.add(j * stride + c));
            for r in 0..R {
                acc[r] = _mm256_add_ps(acc[r], _mm256_mul_ps(_mm256_set1_ps(*w.add(r * ws + j)), v));
            }
        }
        for r in 0..R {
            _mm256_storeu_ps(out.add(r * hd + c), acc[r]);
        }
        c += 8;
    }
    c
}

/// `y[i] += alpha * x[i]` for `n` values (a multiply then an add per element, as the scalar
/// loop: the same bits at any vector width).
///
/// # Safety
/// [`avx2`] is true; `y` and `x` cover `n` values.
pub unsafe fn axpy(y: *mut f32, alpha: f32, x: *const f32, n: usize) {
    if avx512() {
        axpy_avx512(y, alpha, x, n)
    } else {
        axpy_avx2(y, alpha, x, n)
    }
}

#[target_feature(enable = "avx512f,avx2")]
unsafe fn axpy_avx512(y: *mut f32, alpha: f32, x: *const f32, n: usize) {
    let a = _mm512_set1_ps(alpha);
    let mut i = 0;
    while i + 16 <= n {
        _mm512_storeu_ps(
            y.add(i),
            _mm512_add_ps(_mm512_loadu_ps(y.add(i)), _mm512_mul_ps(a, _mm512_loadu_ps(x.add(i)))),
        );
        i += 16;
    }
    while i < n {
        *y.add(i) += alpha * *x.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn axpy_avx2(y: *mut f32, alpha: f32, x: *const f32, n: usize) {
    let a = _mm256_set1_ps(alpha);
    let mut i = 0;
    while i + 8 <= n {
        _mm256_storeu_ps(
            y.add(i),
            _mm256_add_ps(_mm256_loadu_ps(y.add(i)), _mm256_mul_ps(a, _mm256_loadu_ps(x.add(i)))),
        );
        i += 8;
    }
    while i < n {
        *y.add(i) += alpha * *x.add(i);
        i += 1;
    }
}

/// Q4: columns `k0..k1` of row `r` for the int8 prefill GEMM ([`crate::kernels::QMat::unpack_cols_i8`]):
/// the nibbles minus 8 (low nibbles first in each block of 32), the f16 scales and the offsets.
///
/// # Safety
/// AVX2 and F16C. Whole 32-column blocks within row r. Outputs
/// cover k1 - k0 codes and one scale and optional offset per 16.
#[target_feature(enable = "avx2,f16c")]
pub unsafe fn q4_unpack_cols(m: &crate::quant::Q4Matrix, r: usize, k0: usize, k1: usize, q: *mut i8, s: *mut f32, mn: *mut f32) {
    let (n, bpr) = (m.n_in, m.n_in / 32);
    let b0 = k0 / 32;
    let blocks = k1 / 32 - b0;
    let src = m.q.as_ptr().add(r * n / 2 + b0 * 16);
    let sc = &m.scales[r * bpr + b0..r * bpr + b0 + blocks];
    let mut o = 0;
    // Unpack eight blocks together so the scales take one F16C
    // conversion. Each scale is used for two adjacent halves.
    while o + 8 <= blocks {
        for b in o..o + 8 {
            let v = _mm_loadu_si128(src.add(16 * b).cast());
            let lo = _mm_and_si128(v, _mm_set1_epi8(15));
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(v), _mm_set1_epi8(15));
            let pairs = _mm256_set_m128i(hi, lo);
            _mm256_storeu_si256(q.add(32 * b).cast(), _mm256_sub_epi8(pairs, _mm256_set1_epi8(8)));
        }
        let scales = _mm256_cvtph_ps(_mm_loadu_si128(sc.as_ptr().add(o).cast()));
        let lo = _mm256_permutevar8x32_ps(scales, _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3));
        let hi = _mm256_permutevar8x32_ps(scales, _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7));
        _mm256_storeu_ps(s.add(2 * o), lo);
        _mm256_storeu_ps(s.add(2 * o + 8), hi);
        o += 8;
    }
    let (m4, eight) = (_mm_set1_epi8(0x0F), _mm_set1_epi8(8));
    for b in o..blocks {
        let v = _mm_loadu_si128(src.add(16 * b) as *const __m128i);
        let lo = _mm_sub_epi8(_mm_and_si128(v, m4), eight);
        let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(v), m4), eight);
        _mm_storeu_si128(q.add(32 * b) as *mut __m128i, lo);
        _mm_storeu_si128(q.add(32 * b + 16) as *mut __m128i, hi);
        let d = f16c_to_f32(sc[b]);
        *s.add(2 * b) = d;
        *s.add(2 * b + 1) = d;
    }
    if let Some(of) = &m.offsets {
        let gpr = n / of.group;
        // Full groups need no division per block. A column tile
        // can start or stop partway through a group, so keep the
        // original indexing for that case.
        if matches!(of.group, 32 | 64 | 128) && k0.is_multiple_of(of.group) && k1.is_multiple_of(of.group) {
            let src = &of.v[r * gpr + k0 / of.group..r * gpr + k1 / of.group];
            match of.group {
                32 => spread_offsets::<2>(src, mn),
                64 => spread_offsets::<4>(src, mn),
                _ => spread_offsets::<8>(src, mn),
            }
            return;
        }
        for b in 0..blocks {
            let v = crate::kernels::bf16_to_f32(of.v[r * gpr + (b0 + b) * 32 / of.group]);
            *mn.add(2 * b) = v;
            *mn.add(2 * b + 1) = v;
        }
    }
}

#[inline(always)]
unsafe fn spread_offsets<const N: usize>(src: &[u16], out: *mut f32) {
    for (i, &v) in src.iter().enumerate() {
        let d = crate::kernels::bf16_to_f32(v);
        for j in 0..N {
            *out.add(i * N + j) = d;
        }
    }
}

/// The AVX2 kernels against their scalar fallbacks, called directly (the dispatch picks one per
/// process). They skip on CPUs without AVX2 + FMA.
#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> u32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as u32
    }
    fn unit(seed: &mut u64) -> f32 {
        lcg(seed) as f32 / (1u64 << 31) as f32 * 2.0 - 1.0
    }
    fn skip() -> bool {
        if !cpu_has_avx2() {
            eprintln!("skipped: this CPU has no AVX2 + FMA");
        }
        !cpu_has_avx2()
    }
    fn bf16(v: f32) -> u16 {
        (v.to_bits() >> 16) as u16
    }
    /// |a - b| <= tol * mag, with `mag` the sum of the absolute products behind the value.
    fn close(name: &str, a: f32, b: f32, mag: f32, tol: f32) {
        assert!((a - b).abs() <= tol * mag.max(1e-30), "{name}: {a} vs {b} (magnitude {mag})");
    }

    /// Weights of each float type with the same values.
    trait Wt: Load8 + LoadW4 {
        const NAME: &'static str;
        fn of(v: f32) -> Self;
    }
    impl Wt for u16 {
        const NAME: &'static str = "bf16";
        fn of(v: f32) -> u16 {
            bf16(v)
        }
    }
    impl Wt for f32 {
        const NAME: &'static str = "f32";
        fn of(v: f32) -> f32 {
            v
        }
    }

    #[test]
    fn avx2_is_detected_and_selected() {
        // The dispatch follows the CPU unless OXINFER_SIMD=scalar turns the AVX2 kernels off.
        let off = matches!(std::env::var("OXINFER_SIMD").as_deref(), Ok("scalar" | "off" | "0"));
        assert_eq!(avx2(), cpu_has_avx2() && !off);
        let wide = avx2() && cpu_has_avx512() && std::env::var("OXINFER_SIMD").as_deref() != Ok("avx2");
        assert_eq!(avx512(), wide);
        let name = if wide {
            "avx2+fma+avx512f"
        } else if avx2() {
            "avx2+fma"
        } else {
            "scalar"
        };
        assert_eq!(level_name(), name);
        eprintln!("x86-64 kernels in use: {}", level_name());
    }

    /// The AVX-512 GEMM gives the AVX2 GEMM's bits: 8 to 40 rows, any number of panels (an odd
    /// last one included) and of valid tokens in the last panel, and it writes nothing else.
    fn gemm_wide<W: Wt>(seed: &mut u64) {
        for n_in in [1usize, 7, 16, 37, 96, 192, 208, 1056, 2048, 3072] {
            let (n_out, rb) = (47usize, 3usize);
            let w: Vec<W> = (0..40 * n_in).map(|_| W::of(unit(seed))).collect();
            for t in [
                1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 24, 29, 32, 40, 41, 44,
            ] {
                let tiles = t.div_ceil(8);
                // The padding tokens of the last panel hold values too: they must not reach `y`.
                let xt: Vec<f32> = (0..tiles * n_in * 8).map(|_| unit(seed) * 2.0).collect();
                for (rows, g0) in [(16usize, 0usize), (8, 0), (40, 0), (24, tiles / 2), (8, tiles - 1)] {
                    let mut ya = vec![f32::NAN; t * n_out];
                    let mut yw = ya.clone();
                    unsafe {
                        for tile in g0..tiles {
                            let c0 = tile * 8;
                            for h in 0..rows / 8 {
                                gemm_8x8_avx2::<W>(
                                    w.as_ptr().add(h * 8 * n_in),
                                    n_in,
                                    xt.as_ptr().add(tile * n_in * 8),
                                    ya.as_mut_ptr(),
                                    n_out,
                                    rb + 8 * h,
                                    c0,
                                    (t - c0).min(8),
                                );
                            }
                        }
                        gemm_tiles_avx512::<W>(w.as_ptr(), rows, n_in, xt.as_ptr(), g0, tiles, t, yw.as_mut_ptr(), n_out, rb);
                    }
                    for (i, (a, b)) in ya.iter().zip(&yw).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{} n_in={n_in} t={t} rows={rows} panels {g0}..{tiles}: y[{}][{}] {a} vs {b}",
                            W::NAME,
                            i / n_out,
                            i % n_out
                        );
                    }
                    assert!(ya[g0 * 8 * n_out + rb].is_finite() && ya[(t - 1) * n_out + rb + rows - 1].is_finite());
                }
            }
        }
    }

    #[test]
    fn avx512_gemm_matches_avx2_bit_for_bit() {
        if skip() || !cpu_has_avx512() {
            eprintln!("skipped: no AVX-512");
            return;
        }
        let mut seed = 5u64;
        gemm_wide::<u16>(&mut seed);
        gemm_wide::<f32>(&mut seed);
    }

    /// F16C conversion of the f16 scales equals the software one for all 65536 values.
    #[test]
    fn f16c_matches_software_conversion() {
        if skip() {
            return;
        }
        #[target_feature(enable = "f16c")]
        unsafe fn conv(h: u16) -> f32 {
            f16c_to_f32(h)
        }
        for h in 0..=u16::MAX {
            let (a, b) = (unsafe { conv(h) }, half::f16::from_bits(h).to_f32_const());
            assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()), "{h:#06x}: {a} vs {b}");
        }
    }

    fn dot_tiles<W: Wt, const R: usize, const TC: usize, const G: usize, const A: usize>(seed: &mut u64) {
        for n in [8 * G, 16 * G, 96, 4128].into_iter().filter(|n| n % (8 * G) == 0) {
            // Strides larger than the row, so a kernel reading past `n` picks up other values.
            let (ws, xs) = (n + 8, n + 16);
            let w: Vec<W> = (0..R * ws).map(|_| W::of(unit(seed))).collect();
            let x: Vec<f32> = (0..TC * xs).map(|_| unit(seed) * 3.0).collect();
            let (a, s) = unsafe {
                (
                    kernel_avx2::<W, R, TC, G, A>(w.as_ptr(), ws, x.as_ptr(), xs, n),
                    kernel_scalar::<W, R, TC>(w.as_ptr(), ws, x.as_ptr(), xs, n),
                )
            };
            for r in 0..R {
                for c in 0..TC {
                    let (mut exact, mut mag) = (0f64, 0f32);
                    for i in 0..n {
                        let p = w[r * ws + i].to_f32() as f64 * x[c * xs + i] as f64;
                        exact += p;
                        mag += p.abs() as f32;
                    }
                    let name = format!("{} R={R} TC={TC} G={G} A={A} n={n} [{r}][{c}]", W::NAME);
                    close(&name, a[r][c], s[r][c], mag, 1e-6);
                    close(&format!("{name} vs f64"), a[r][c], exact as f32, mag, 1e-6);
                }
            }
        }
    }

    #[test]
    fn q4_column_unpack_matches_blocks() {
        if !avx2() {
            return;
        }
        let (rows, n) = (3, 1536);
        let mut seed = 7;
        let mut m = crate::quant::quantize_q4_f32(&(0..rows * n).map(|_| unit(&mut seed)).collect::<Vec<_>>(), rows, n);
        for group in [0, 32, 64, 96, 128] {
            if let Some(count) = (rows * n).checked_div(group) {
                let mut offsets = crate::quant::PageVec::<u16>::zeroed(count);
                for d in offsets.iter_mut() {
                    *d = bf16(unit(&mut seed));
                }
                m.offsets = Some(crate::quant::Offsets { v: offsets.into(), group });
            }
            for (k0, k1) in [(0, n), (32, 64), (32, 512), (128, 384), (512, 1024), (1184, n)] {
                let r = 2;
                let mut q = vec![42; k1 - k0 + 1];
                let mut s = vec![9.0; (k1 - k0) / 16 + 1];
                let mut mn = s.clone();
                // SAFETY: AVX2 and F16C checked, valid whole-block
                // ranges, and one guard element after each output.
                unsafe {
                    q4_unpack_cols(&m, r, k0, k1, q.as_mut_ptr(), s.as_mut_ptr(), mn.as_mut_ptr());
                }
                for i in 0..k1 - k0 {
                    let at = k0 + i;
                    let block = (r * n + at) / 32;
                    let byte = m.q[16 * block + at % 16];
                    let nibble = if at % 32 < 16 { byte & 15 } else { byte >> 4 };
                    assert_eq!(q[i], nibble as i8 - 8);
                    assert_eq!(s[i / 16].to_bits(), f16_to_f32(m.scales[block]).to_bits());
                    let v = m.offsets.as_ref().map_or(9.0, |o| o.v[(r * n + at) / o.group].to_f32());
                    assert_eq!(mn[i / 16].to_bits(), v.to_bits());
                }
                assert_eq!(q.last(), Some(&42));
                assert_eq!(s.last(), Some(&9.0));
                assert_eq!(mn.last(), Some(&9.0));
            }
        }
    }

    /// Every tile shape the drivers instantiate (`block_tc`, `dot_bf16`), bf16 and f32 weights.
    #[test]
    fn avx2_dot_tiles_match_scalar() {
        if skip() {
            return;
        }
        let mut seed = 1u64;
        macro_rules! go {
            ($W:ty) => {
                dot_tiles::<$W, 2, 1, 4, 2>(&mut seed);
                dot_tiles::<$W, 1, 1, 4, 2>(&mut seed);
                dot_tiles::<$W, 2, 2, 2, 2>(&mut seed);
                dot_tiles::<$W, 1, 2, 2, 2>(&mut seed);
                dot_tiles::<$W, 1, 1, 4, 8>(&mut seed);
            };
        }
        go!(u16);
        go!(f32);
    }

    #[test]
    fn wide_stream_matches_cached_on_partial_row_ranges() {
        if !avx512() {
            return;
        }
        let mut seed = 123;
        let rows = 39;
        for width in [256, 512, 2048, 4096 + 32] {
            let w: Vec<_> = (0..rows * width).map(|_| bf16(unit(&mut seed))).collect();
            let x: Vec<_> = (0..4 * width).map(|_| unit(&mut seed)).collect();
            let mut a = vec![0f32; 4 * rows];
            let mut b = a.clone();
            let mut narrow = a.clone();
            for (r0, r1) in [(2, 38), (3, 11), (7, rows)] {
                // SAFETY: whole four-row tiles in all buffers.
                unsafe {
                    block_tc_narrow(w.as_ptr(), width, x.as_ptr(), narrow.as_mut_ptr(), rows, r0, r1, 0, 4);
                    run_wide::<_, 4, false>(w.as_ptr(), width, x.as_ptr(), a.as_mut_ptr(), rows, r0, r1, 0);
                    run_wide::<_, 4, true>(w.as_ptr(), width, x.as_ptr(), b.as_mut_ptr(), rows, r0, r1, 0);
                }
                assert!(a.iter().zip(&narrow).all(|(x, y)| x.to_bits() == y.to_bits()));
                assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
            }
        }
    }

    /// `block_tc` over 1..=4 tokens and odd row ranges: every output equals the scalar kernel's
    /// within rounding, and is bit-identical to the same token run alone (the property that makes
    /// speculative verification reproduce plain decoding).
    #[test]
    fn block_tc_is_batch_invariant() {
        if skip() {
            return;
        }
        let mut seed = 2u64;
        let (n_out, n_in) = (13usize, 4096 + 32);
        let w: Vec<u16> = (0..n_out * n_in).map(|_| bf16(unit(&mut seed))).collect();
        let wf: Vec<f32> = w.iter().map(|v| v.to_f32()).collect();
        let x: Vec<f32> = (0..4 * n_in).map(|_| unit(&mut seed)).collect();
        #[allow(clippy::too_many_arguments)]
        fn run<W: Load8>(w: &[W], x: &[f32], n_out: usize, n_in: usize, r0: usize, r1: usize, c0: usize, tc: usize) -> Vec<u32> {
            let mut y = vec![0f32; 4 * n_out];
            unsafe { block_tc::<W>(w.as_ptr(), n_in, x.as_ptr(), y.as_mut_ptr(), n_out, r0, r1, c0, tc) };
            if avx512() {
                let mut narrow = vec![0f32; 4 * n_out];
                unsafe { block_tc_narrow::<W>(w.as_ptr(), n_in, x.as_ptr(), narrow.as_mut_ptr(), n_out, r0, r1, c0, tc) };
                assert!(
                    y.iter().zip(&narrow).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "AVX-512 vs AVX2: rows {r0}..{r1}, tc={tc} c0={c0}"
                );
            }
            y.iter().map(|v| v.to_bits()).collect()
        }
        if !avx2() {
            eprintln!("skipped: OXINFER_SIMD=scalar");
            return;
        }
        for (r0, r1) in [(0usize, n_out), (1, 13), (3, 8), (4, 5)] {
            let mut alone = vec![0u32; 4 * n_out];
            for c in 0..4 {
                let one = run(&w, &x, n_out, n_in, r0, r1, c, 1);
                alone[c * n_out..(c + 1) * n_out].copy_from_slice(&one[c * n_out..(c + 1) * n_out]);
            }
            for tc in 2..=4usize {
                for c0 in 0..=4 - tc {
                    let got = run(&w, &x, n_out, n_in, r0, r1, c0, tc);
                    for c in c0..c0 + tc {
                        assert_eq!(
                            got[c * n_out..(c + 1) * n_out],
                            alone[c * n_out..(c + 1) * n_out],
                            "rows {r0}..{r1} tc={tc} c0={c0} token {c}"
                        );
                    }
                }
            }
            // f32 weights (dequantized rows in prefill tails) give the same bits as bf16 ones.
            for tc in 1..=4 {
                assert_eq!(run(&wf, &x, n_out, n_in, r0, r1, 0, tc), run(&w, &x, n_out, n_in, r0, r1, 0, tc));
            }
            for c in 0..4 {
                for r in r0..r1 {
                    let s =
                        unsafe { kernel_scalar::<u16, 1, 1>(w.as_ptr().add(r * n_in), n_in, x.as_ptr().add(c * n_in), n_in, n_in) }[0][0];
                    let mag: f32 = (0..n_in).map(|i| (wf[r * n_in + i] * x[c * n_in + i]).abs()).sum();
                    close(&format!("block_tc [{r}][{c}]"), f32::from_bits(alone[c * n_out + r]), s, mag, 1e-6);
                }
            }
        }
    }

    fn gemm<W: Wt>(seed: &mut u64) {
        // Any n_in (the GEMM has no multiple-of-32 requirement), 1..=8 valid tokens of the tile.
        for n_in in [1usize, 7, 37, 96, 4128] {
            let (n_out, rb, c0) = (11usize, 2usize, 3usize);
            let w: Vec<W> = (0..8 * n_in).map(|_| W::of(unit(seed))).collect();
            let xt: Vec<f32> = (0..n_in * 8).map(|_| unit(seed) * 2.0).collect();
            for c_valid in 1..=8usize {
                let mut ya = vec![f32::NAN; (c0 + 8) * n_out];
                let mut ys = ya.clone();
                unsafe {
                    gemm_8x8_avx2::<W>(w.as_ptr(), n_in, xt.as_ptr(), ya.as_mut_ptr(), n_out, rb, c0, c_valid);
                    gemm_8x8_scalar::<W>(w.as_ptr(), n_in, xt.as_ptr(), ys.as_mut_ptr(), n_out, rb, c0, c_valid);
                }
                for (i, (a, s)) in ya.iter().zip(&ys).enumerate() {
                    let (c, r) = (i / n_out, i % n_out);
                    let written = (c0..c0 + c_valid).contains(&c) && (rb..rb + 8).contains(&r);
                    // Both write exactly the valid tokens of the 8 rows and nothing else.
                    assert_eq!(a.is_nan(), !written, "{} n_in={n_in} c_valid={c_valid}: y[{c}][{r}]", W::NAME);
                    assert_eq!(s.is_nan(), !written);
                    if written {
                        // The short transposed products must keep
                        // the original fused chain in column order.
                        let exact = (0..n_in).fold(0f32, |sum, k| {
                            crate::kernels::reference_fma(w[(r - rb) * n_in + k].to_f32(), xt[k * 8 + c - c0], sum)
                        });
                        assert_eq!(
                            a.to_bits(),
                            exact.to_bits(),
                            "{} n_in={n_in} c_valid={c_valid}: [{r}, {c}]",
                            W::NAME
                        );
                        let mag: f32 = (0..n_in)
                            .map(|k| (w[(r - rb) * n_in + k].to_f32() * xt[k * 8 + c - c0]).abs())
                            .sum();
                        close(
                            &format!("{} gemm n_in={n_in} c_valid={c_valid} [{r}][{c}]", W::NAME),
                            *a,
                            *s,
                            mag,
                            1e-6,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn avx2_gemm_matches_scalar() {
        if skip() {
            return;
        }
        let mut seed = 3u64;
        gemm::<u16>(&mut seed);
        gemm::<f32>(&mut seed);
    }

    /// Q8 rows and activations for the tests: random, or every value at +-127 (the largest
    /// `maddubs` pair sums), with float or power-of-two scales.
    struct QFix {
        q: Vec<i8>,
        s: Vec<f32>,
        xq: Vec<i8>,
        xs: Vec<f32>,
        xsums: Vec<i32>,
    }
    fn qfix(rows: usize, tokens: usize, n_in: usize, extreme: Option<(i8, i8)>, pow2: bool, seed: &mut u64) -> QFix {
        let bpr = n_in / 32;
        let val = |seed: &mut u64, e: Option<i8>| e.unwrap_or_else(|| ((lcg(seed) % 255) as i32 - 127) as i8);
        let scale = |seed: &mut u64| {
            if pow2 {
                [0.5f32, 1.0, 2.0][(lcg(seed) % 3) as usize]
            } else {
                0.001 + unit(seed).abs() * 0.01
            }
        };
        let q: Vec<i8> = (0..rows * n_in).map(|_| val(seed, extreme.map(|e| e.0))).collect();
        let xq: Vec<i8> = (0..tokens * n_in).map(|_| val(seed, extreme.map(|e| e.1))).collect();
        let xsums = xq.chunks(32).map(|b| b.iter().map(|&v| v as i32).sum()).collect();
        QFix {
            q,
            s: (0..rows * bpr).map(|_| scale(seed)).collect(),
            xq,
            xs: (0..tokens * bpr).map(|_| scale(seed)).collect(),
            xsums,
        }
    }

    #[test]
    fn native_rows_match_avx2_bit_for_bit() {
        if !avx2() {
            return;
        }
        use crate::quant::{quantize_f32, quantize_q4_f32};
        let mut seed = 0x1e1a;
        let rows = 17;
        for n in [32, 96, 512, 2048, 4096] {
            let w: Vec<f32> = (0..rows * n).map(|_| unit(&mut seed)).collect();
            let q4 = quantize_q4_f32(&w, rows, n);
            let q8 = quantize_f32(&w, rows, n);
            for extreme in [None, Some((127, 127)), Some((127, -127))] {
                let f = qfix(rows, 4, n, extreme, false, &mut seed);
                let (x, s, h) = (f.xq.as_ptr(), f.xs.as_ptr(), f.xsums.as_ptr());
                macro_rules! check {
                    ($tc:literal) => {{
                        for four in [false, true] {
                            if !four && !crate::kernels::i8gemm::enabled() {
                                continue;
                            }
                            let mut y = vec![-1.0f32; rows * $tc];
                            let mut want = y.clone();
                            // SAFETY: checked above, all inputs cover four tokens.
                            unsafe {
                                let end = if four {
                                    native_rows::<$tc, _>(&q4, x, s, h, y.as_mut_ptr(), 2, rows)
                                } else {
                                    native_rows::<$tc, _>(&q8, x, s, std::ptr::null(), y.as_mut_ptr(), 2, rows)
                                };
                                assert_eq!(end, 14);
                                for r in (2..end).step_by(2) {
                                    let v = if four {
                                        q4_dot_rows_tc_avx2::<2, $tc>(
                                            q4.q.as_ptr().add(r * n / 2),
                                            q4.scales.as_ptr().add(r * n / 32),
                                            n,
                                            x,
                                            s,
                                            h,
                                        )
                                    } else {
                                        q8_dot_rows_tc_avx2::<2, $tc>(q8.q.as_ptr().add(r * n), q8.scales.as_ptr().add(r * n / 32), n, x, s)
                                    };
                                    for c in 0..$tc {
                                        want[c * rows + r] = v[0][c];
                                        want[c * rows + r + 1] = v[1][c];
                                    }
                                }
                            }
                            let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                            assert_eq!(bits(&y), bits(&want), "Q4={four} width={n} tokens={}", $tc);
                            // Also exercise the 256-bit kernels on AVX-512 CPUs.
                            if four {
                                y.fill(-1.);
                                unsafe {
                                    native_q4_avx2::<$tc, _>(&q4, x, s, h, y.as_mut_ptr(), 2, rows);
                                }
                                assert_eq!(bits(&y), bits(&want), "AVX2 Q4 width={n} tokens={}", $tc);
                            }
                            if is_x86_feature_detected!("avxvnni") {
                                y.fill(-1.);
                                unsafe {
                                    if four {
                                        native_vnni256::<$tc, _>(&q4, x, s, h, y.as_mut_ptr(), 2, rows);
                                    } else {
                                        native_vnni256::<$tc, _>(&q8, x, s, std::ptr::null(), y.as_mut_ptr(), 2, rows);
                                    }
                                }
                                assert_eq!(bits(&y), bits(&want), "AVX-VNNI Q4={four} width={n} tokens={}", $tc);
                            }
                        }
                    }};
                }
                check!(1);
                check!(2);
                check!(3);
                check!(4);
            }
        }
    }

    fn q8_case<const R: usize, const TC: usize>(n_in: usize, extreme: Option<(i8, i8)>, pow2: bool, seed: &mut u64) {
        let f = qfix(R, TC, n_in, extreme, pow2, seed);
        let (a, s) = unsafe {
            (
                q8_dot_rows_tc_avx2::<R, TC>(f.q.as_ptr(), f.s.as_ptr(), n_in, f.xq.as_ptr(), f.xs.as_ptr()),
                q8_dot_rows_tc_scalar::<R, TC>(f.q.as_ptr(), f.s.as_ptr(), n_in, f.xq.as_ptr(), f.xs.as_ptr()),
            )
        };
        let bpr = n_in / 32;
        for r in 0..R {
            for c in 0..TC {
                let name = format!("q8 R={R} TC={TC} n_in={n_in} extreme={extreme:?} pow2={pow2} [{r}][{c}]");
                if pow2 {
                    // Integer sums times powers of two below 2^24: every f32 operation is exact,
                    // so the integer arithmetic (signs, saturation) is checked bit for bit.
                    assert_eq!(a[r][c].to_bits(), s[r][c].to_bits(), "{name}: {} vs {}", a[r][c], s[r][c]);
                } else {
                    let mag: f32 = (0..n_in)
                        .map(|i| {
                            (f.q[r * n_in + i] as f32 * f.xq[c * n_in + i] as f32 * f.s[r * bpr + i / 32] * f.xs[c * bpr + i / 32]).abs()
                        })
                        .sum();
                    close(&name, a[r][c], s[r][c], mag, 1e-6);
                }
            }
        }
    }

    /// Q8 (`maddubs` sign trick) for every tile shape of the drivers: 1 or 2 rows, 1..=4 tokens.
    #[test]
    fn avx2_q8_matches_scalar() {
        if skip() {
            return;
        }
        let mut seed = 4u64;
        macro_rules! go {
            ($R:literal, $TC:literal) => {
                for n_in in [32usize, 96, 4128] {
                    q8_case::<$R, $TC>(n_in, None, false, &mut seed);
                }
                // 96 inputs: sums stay below 2^24 even with every product at 127 * 127.
                q8_case::<$R, $TC>(96, None, true, &mut seed);
                for e in [(127i8, 127i8), (-127, 127), (127, -127), (-127, -127), (0, -127)] {
                    q8_case::<$R, $TC>(96, Some(e), true, &mut seed);
                }
            };
        }
        go!(1, 1);
        go!(2, 1);
        go!(1, 2);
        go!(2, 2);
        go!(1, 3);
        go!(2, 3);
        go!(1, 4);
        go!(2, 4);
    }

    fn q4_case<const R: usize, const TC: usize>(n_in: usize, nibble: Option<u8>, xval: Option<i8>, pow2: bool, seed: &mut u64) {
        let f = qfix(R, TC, n_in, xval.map(|v| (0, v)), pow2, seed);
        let bpr = n_in / 32;
        let q: Vec<u8> = (0..R * n_in / 2)
            .map(|_| nibble.map_or(lcg(seed) as u8, |v| v | (v << 4)))
            .collect();
        let s: Vec<u16> =
            f.s.iter()
                .map(|&v| half::f16::from_f32(if lcg(seed) & 1 == 1 { -v } else { v }).to_bits())
                .collect();
        let (a, sc) = unsafe {
            (
                q4_dot_rows_tc_avx2::<R, TC>(q.as_ptr(), s.as_ptr(), n_in, f.xq.as_ptr(), f.xs.as_ptr(), f.xsums.as_ptr()),
                q4_dot_rows_tc_scalar::<R, TC>(q.as_ptr(), s.as_ptr(), n_in, f.xq.as_ptr(), f.xs.as_ptr()),
            )
        };
        for r in 0..R {
            for c in 0..TC {
                let name = format!("q4 R={R} TC={TC} n_in={n_in} nibble={nibble:?} x={xval:?} pow2={pow2} [{r}][{c}]");
                if pow2 {
                    assert_eq!(a[r][c].to_bits(), sc[r][c].to_bits(), "{name}: {} vs {}", a[r][c], sc[r][c]);
                } else {
                    // The AVX2 kernel sums unsigned nibbles and subtracts 8 * sum(x) per block:
                    // its terms are up to 15 * |x| + 8 * |sum x|, not |q - 8| * |x|.
                    let mut mag = 0f32;
                    for b in 0..bpr {
                        let d = (f16_to_f32(s[r * bpr + b]) * f.xs[c * bpr + b]).abs();
                        let ax: f32 = f.xq[c * n_in + b * 32..][..32].iter().map(|&v| (v as f32).abs()).sum();
                        mag += d * (15.0 * ax + 8.0 * (f.xsums[c * bpr + b] as f32).abs());
                    }
                    close(&name, a[r][c], sc[r][c], mag, 1e-6);
                }
            }
        }
    }

    /// Q4 (unsigned nibbles, the +8 folded through the activation block sums) for every tile shape.
    #[test]
    fn avx2_q4_matches_scalar() {
        if skip() {
            return;
        }
        let mut seed = 5u64;
        macro_rules! go {
            ($R:literal, $TC:literal) => {
                for n_in in [32usize, 96, 4128] {
                    q4_case::<$R, $TC>(n_in, None, None, false, &mut seed);
                }
                q4_case::<$R, $TC>(96, None, None, true, &mut seed);
                for (nib, x) in [(15u8, 127i8), (15, -127), (0, 127), (0, -127), (8, 127)] {
                    q4_case::<$R, $TC>(96, Some(nib), Some(x), true, &mut seed);
                }
            };
        }
        go!(1, 1);
        go!(2, 1);
        go!(1, 2);
        go!(2, 2);
        go!(1, 3);
        go!(2, 3);
        go!(1, 4);
        go!(2, 4);
    }
}
