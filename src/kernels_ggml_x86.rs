//! x86-64 decode kernels for the GGUF formats. Each block is unpacked to the int8 values and
//! per-16 scales / offsets of `decode_i8` (in registers for the block-of-32 formats, the K-quants
//! and IQ4_XS; through `decode_i8` itself for the grid-table i-quants), then multiplied with the
//! int8 activations by `maddubs` / `madd` or AVX-VNNI `vpdpbusd`. The integer sums per 16
//! elements are exact and the f32 operations are those of the portable kernel
//! (`dot_row_generic`) in the same order, so every result is bit-identical to it: the AVX2 path
//! changes speed only, and multi-token passes stay bit-identical to one-token ones.
//! Q2_K, Q3_K, Q6_K, IQ4_XS, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, Q8_0, MXFP4
//! and NVFP4 can take VNNI dot products in groups of 16 with the same float sums.
//! Q4_K and Q5_K have separate per-256 activation kernels with and without VNNI.
//!
//! Dequantization (prefill) reuses the unpacking for the formats whose reference formula is
//! `scale * q` (and Q4_K / Q5_K with their mins), bit-identical to `dequantize_row`.
#![allow(unsafe_op_in_unsafe_fn)]

use super::{Act, GgmlType, GgufMatrix, QK_K, decode_i8, e8m0_half, iq4xs_scale, q3k_scales, scale_min_k4, u32at, ue4m3_half_table};
use crate::ggml::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL, KVALUES_MXFP4,
};
use crate::kernels::simd::f16c_to_f32;
use crate::quant::QBLOCK;
use std::arch::x86_64::*;

/// The f16 at byte `i` of a block (`super::f16at` with F16C: the same value, inlined).
#[inline(always)]
unsafe fn f16at(b: &[u8], i: usize) -> f32 {
    f16c_to_f32(u16::from_le_bytes([b[i], b[i + 1]]))
}

/// One block's int8 values, aligned for whole-register loads.
#[repr(align(32))]
struct Q([i8; QK_K]);

/// The 32 nibbles of 16 bytes: elements 0..16 are the low nibbles, 16..32 the high ones.
#[inline(always)]
unsafe fn nibbles(p: *const u8) -> __m256i {
    let bytes = _mm_loadu_si128(p as *const __m128i);
    let m = _mm_set1_epi8(0x0F);
    _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(bytes), m), _mm_and_si128(bytes, m))
}

/// All ones where bit `i` of `bits` is set, for the 32 elements `i`.
#[inline(always)]
unsafe fn bit_mask(bits: u32) -> __m256i {
    let v = _mm256_set1_epi32(bits as i32);
    // Byte i / 8 of `bits` in element i (the shuffle is per 128-bit lane: bytes 0, 1 then 2, 3).
    let sh = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    );
    let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(v, sh), bit), bit)
}

/// 16 where bit `i` of `bits` is set, for the 32 elements `i`.
#[inline(always)]
unsafe fn high_bits(bits: u32) -> __m256i {
    _mm256_and_si256(bit_mask(bits), _mm256_set1_epi8(16))
}

/// The 32 grid magnitudes `mag` (bytes below 128) of an i-quant sub-block, element `i` negated
/// where bit `i` of `signs` is set.
#[inline(always)]
unsafe fn signed(mag: __m256i, signs: u32) -> __m256i {
    let m = bit_mask(signs);
    _mm256_sub_epi8(_mm256_xor_si256(mag, m), m)
}

/// Four 8-value grid entries (the IQ2 grids: one byte per value, lowest first) in element order.
#[inline(always)]
unsafe fn grid4x8(g: [u64; 4]) -> __m256i {
    // (Built in registers: a 32-byte load of four 8-byte stores still in flight cannot be
    // forwarded from them.)
    _mm256_set_epi64x(g[3] as i64, g[2] as i64, g[1] as i64, g[0] as i64)
}

/// The four sign bytes of a sub-block of IQ2_XXS / IQ3_XXS: 7-bit indices `l` of `aux` into the
/// even-parity sign table.
#[inline(always)]
fn ksigns4(aux: u32) -> u32 {
    let k = |l: u32| KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize] as u32;
    k(0) | (k(1) << 8) | (k(2) << 16) | (k(3) << 24)
}

/// 16 signed table entries looked up by 32 nibbles.
#[inline(always)]
unsafe fn lookup(table: &[i8; 16], idx: __m256i) -> __m256i {
    let t = _mm_loadu_si128(table.as_ptr() as *const __m128i);
    _mm256_shuffle_epi8(_mm256_set_m128i(t, t), idx)
}

/// The 32 two-bit fields of the 8 bytes at `p` in order (field `j % 4` of byte `j / 4`), minus 1:
/// the codes of Q2_0 / PQ2_0.
#[inline(always)]
unsafe fn fields2(p: *const u8) -> __m256i {
    let x = _mm_loadl_epi64(p as *const __m128i);
    let m = _mm_set1_epi8(3);
    // Field k of every byte (the 16-bit shifts leak the neighbour's bits above the mask only).
    let t0 = _mm_and_si128(x, m);
    let t1 = _mm_and_si128(_mm_srli_epi16::<2>(x), m);
    let t2 = _mm_and_si128(_mm_srli_epi16::<4>(x), m);
    let t3 = _mm_and_si128(_mm_srli_epi16::<6>(x), m);
    let (lo, hi) = (_mm_unpacklo_epi8(t0, t1), _mm_unpacklo_epi8(t2, t3));
    let v = _mm256_set_m128i(_mm_unpackhi_epi16(lo, hi), _mm_unpacklo_epi16(lo, hi));
    _mm256_sub_epi8(v, _mm256_set1_epi8(1))
}

/// One run of `c` (a multiple of 8) base-3 bytes at `src` into `5 * c` trits at `dst`, digit
/// `n` of byte `m` at `n * c + m`: `((b * 3^n mod 256) * 3 >> 8) - 1`, as ggml computes it.
#[inline(always)]
unsafe fn trit_run(src: *const u8, c: usize, dst: *mut i8) {
    const POW3: [i16; 5] = [1, 3, 9, 27, 81];
    for m0 in (0..c).step_by(8) {
        let x = _mm_cvtepu8_epi16(_mm_loadl_epi64(src.add(m0) as *const __m128i));
        for (n, &pw) in POW3.iter().enumerate() {
            let q = _mm_and_si128(_mm_mullo_epi16(x, _mm_set1_epi16(pw)), _mm_set1_epi16(0xFF));
            let t = _mm_srli_epi16::<8>(_mm_mullo_epi16(q, _mm_set1_epi16(3)));
            let t = _mm_sub_epi8(_mm_packus_epi16(t, t), _mm_set1_epi8(1));
            _mm_storel_epi64(dst.add(n * c + m0) as *mut __m128i, t);
        }
    }
}

/// The trits of a TQ1_0 / PTQ1_0 block: its base-3 bytes in `runs`, then four trits per byte
/// of `qh` (digit-major like the runs), see `super::low_bit_i8`.
#[inline(always)]
unsafe fn trits(qs: *const u8, runs: [usize; 2], qh: &[u8], q: *mut i8) {
    let (mut at, mut o) = (0, 0);
    for c in runs {
        trit_run(qs.add(at), c, q.add(o));
        at += c;
        o += 5 * c;
    }
    for n in 0..4 {
        for (h, &v) in qh.iter().enumerate() {
            *q.add(o + n * qh.len() + h) = super::TRITS[v as usize][n];
        }
    }
}

#[inline(always)]
unsafe fn st(q: *mut i8, at: usize, v: __m256i) {
    _mm256_storeu_si256(q.add(at) as *mut __m256i, v)
}

/// `v >> n` per byte (logical), then `& mask`.
#[inline(always)]
unsafe fn shr_and(v: __m256i, n: i32, mask: i8) -> __m256i {
    _mm256_and_si256(_mm256_srl_epi16(v, _mm_cvtsi32_si128(n)), _mm256_set1_epi8(mask))
}

/// AVX2 unpacks one MXFP4 block at a time. Keep the scalar
/// exponent conversion, including both subnormals, off that loop.
static MX_HALF: [f32; 256] = {
    let mut scales = [0.0; 256];
    let mut i = 0;
    while i < scales.len() {
        scales[i] = e8m0_half(i as u8);
        i += 1;
    }
    scales
};

/// `decode_i8` with the int8 values unpacked in registers: the same `q`, `s`, `m` and return
/// value, bit for bit. Formats without a vector unpacker go through `decode_i8`.
#[inline(always)]
unsafe fn unpack(kind: GgmlType, b: &[u8], q: &mut [i8; QK_K], s: &mut [f32; 16], m: &mut [f32; 16]) -> bool {
    use GgmlType::*;
    let (p, q) = (b.as_ptr(), q.as_mut_ptr());
    match kind {
        Q8_0 => {
            debug_assert!(b.len() >= 34);
            st(q, 0, _mm256_loadu_si256(p.add(2) as *const __m256i));
            s[..2].fill(f16at(b, 0));
            false
        }
        Q4_0 => {
            debug_assert!(b.len() >= 18);
            st(q, 0, _mm256_sub_epi8(nibbles(p.add(2)), _mm256_set1_epi8(8)));
            s[..2].fill(f16at(b, 0));
            false
        }
        IQ4_NL => {
            debug_assert!(b.len() >= 18);
            st(q, 0, lookup(&KVALUES_IQ4NL, nibbles(p.add(2))));
            s[..2].fill(f16at(b, 0));
            false
        }
        MXFP4 => {
            debug_assert!(b.len() >= 17);
            st(q, 0, lookup(&KVALUES_MXFP4, nibbles(p.add(1))));
            s[..2].fill(MX_HALF[b[0] as usize]);
            false
        }
        NVFP4 => {
            // Four scale bytes, then per 16 values 8 bytes: their low nibbles are values 0..8,
            // their high nibbles values 8..16.
            debug_assert!(b.len() >= 36);
            let lut = ue4m3_half_table();
            let m4 = _mm_set1_epi8(0x0F);
            for h in 0..2 {
                let bytes = _mm_loadu_si128(p.add(4 + 16 * h) as *const __m128i);
                let (lo, hi) = (_mm_and_si128(bytes, m4), _mm_and_si128(_mm_srli_epi16::<4>(bytes), m4));
                let idx = _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi));
                st(q, 32 * h, lookup(&KVALUES_MXFP4, idx));
            }
            for (sb, o) in s[..4].iter_mut().enumerate() {
                *o = lut[b[sb] as usize];
            }
            false
        }
        Q4_1 => {
            debug_assert!(b.len() >= 20);
            let d = f16at(b, 0);
            st(q, 0, _mm256_sub_epi8(nibbles(p.add(4)), _mm256_set1_epi8(8)));
            s[..2].fill(d);
            m[..2].fill(f16at(b, 2) + d * 8.0);
            true
        }
        Q5_0 => {
            debug_assert!(b.len() >= 22);
            let v = _mm256_or_si256(nibbles(p.add(6)), high_bits(u32at(b, 2)));
            st(q, 0, _mm256_sub_epi8(v, _mm256_set1_epi8(16)));
            s[..2].fill(f16at(b, 0));
            false
        }
        Q5_1 => {
            debug_assert!(b.len() >= 24);
            let d = f16at(b, 0);
            let v = _mm256_or_si256(nibbles(p.add(8)), high_bits(u32at(b, 4)));
            st(q, 0, _mm256_sub_epi8(v, _mm256_set1_epi8(16)));
            s[..2].fill(d);
            m[..2].fill(f16at(b, 2) + d * 16.0);
            true
        }
        Q2_K => {
            debug_assert!(b.len() >= 84);
            let (d, min) = (f16at(b, 80), f16at(b, 82));
            for g in 0..16 {
                s[g] = d * (b[g] & 0xF) as f32;
                m[g] = 2.0 * s[g] - min * (b[g] >> 4) as f32;
            }
            for n in 0..2 {
                let v = _mm256_loadu_si256(p.add(16 + 32 * n) as *const __m256i);
                for j in 0..4 {
                    st(
                        q,
                        128 * n + 32 * j,
                        _mm256_sub_epi8(shr_and(v, 2 * j as i32, 3), _mm256_set1_epi8(2)),
                    );
                }
            }
            true
        }
        Q3_K => {
            debug_assert!(b.len() >= 110);
            let d = f16at(b, 108);
            let sc = q3k_scales(&b[96..108]);
            for g in 0..16 {
                s[g] = d * (sc[g] as i32 - 32) as f32;
            }
            let hm = _mm256_loadu_si256(p as *const __m256i);
            for n in 0..2 {
                let v = _mm256_loadu_si256(p.add(32 + 32 * n) as *const __m256i);
                for j in 0..4 {
                    let bit = _mm256_set1_epi8((1u8 << (4 * n + j)) as i8);
                    let set = _mm256_cmpeq_epi8(_mm256_and_si256(hm, bit), bit);
                    let sub = _mm256_andnot_si256(set, _mm256_set1_epi8(4));
                    st(q, 128 * n + 32 * j, _mm256_sub_epi8(shr_and(v, 2 * j as i32, 3), sub));
                }
            }
            false
        }
        Q4_K | Q5_K => {
            let five = kind == Q5_K;
            debug_assert!(b.len() >= if five { 176 } else { 144 });
            let (d, min, sc, mn) = k_factors(p);
            let off: i8 = if five { 16 } else { 8 };
            let (qh, qs) = if five {
                (_mm256_loadu_si256(p.add(16) as *const __m256i), p.add(48))
            } else {
                (_mm256_setzero_si256(), p.add(16))
            };
            // d * sc and off * s - min * mn per 32 weights, each written for both halves.
            let f8 = |v: u64| _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(v as i64)));
            let s8 = _mm256_mul_ps(_mm256_set1_ps(d), f8(sc));
            let m8 = _mm256_sub_ps(
                _mm256_mul_ps(_mm256_set1_ps(off as f32), s8),
                _mm256_mul_ps(_mm256_set1_ps(min), f8(mn)),
            );
            for (v8, out) in [(s8, s.as_mut_ptr()), (m8, m.as_mut_ptr())] {
                let (lo, hi) = (_mm256_unpacklo_ps(v8, v8), _mm256_unpackhi_ps(v8, v8));
                _mm256_storeu_ps(out, _mm256_permute2f128_ps::<0x20>(lo, hi));
                _mm256_storeu_ps(out.add(8), _mm256_permute2f128_ps::<0x31>(lo, hi));
            }
            for j in 0..4 {
                let v = _mm256_loadu_si256(qs.add(32 * j) as *const __m256i);
                for h in 0..2 {
                    let mut w = shr_and(v, 4 * h as i32, 0x0F);
                    if five {
                        let bit = _mm256_set1_epi8((1u8 << (2 * j + h)) as i8);
                        let set = _mm256_cmpeq_epi8(_mm256_and_si256(qh, bit), bit);
                        w = _mm256_or_si256(w, _mm256_and_si256(set, _mm256_set1_epi8(16)));
                    }
                    st(q, 64 * j + 32 * h, _mm256_sub_epi8(w, _mm256_set1_epi8(off)));
                }
            }
            true
        }
        Q6_K => {
            debug_assert!(b.len() >= 210);
            let d = f16at(b, 208);
            for g in 0..16 {
                s[g] = d * (b[192 + g] as i8) as f32;
            }
            let c32 = _mm256_set1_epi8(32);
            for n in 0..2 {
                let ql = [
                    _mm256_loadu_si256(p.add(64 * n) as *const __m256i),
                    _mm256_loadu_si256(p.add(64 * n + 32) as *const __m256i),
                ];
                let qh = _mm256_loadu_si256(p.add(128 + 32 * n) as *const __m256i);
                for k in 0..4 {
                    // Elements 32 k ..: nibble k / 2 of ql[k % 2], with bits 2 k, 2 k + 1 of qh on top.
                    let lo = shr_and(ql[k % 2], 4 * (k as i32 / 2), 0x0F);
                    let hi = _mm256_slli_epi16::<4>(shr_and(qh, 2 * k as i32, 3));
                    st(q, 128 * n + 32 * k, _mm256_sub_epi8(_mm256_or_si256(lo, hi), c32));
                }
            }
            false
        }
        IQ4_XS => {
            debug_assert!(b.len() >= 136);
            let d = f16at(b, 0);
            for ib in 0..8 {
                s[2 * ib] = d * iq4xs_scale(b, ib) as f32;
                s[2 * ib + 1] = s[2 * ib];
                st(q, 32 * ib, lookup(&KVALUES_IQ4NL, nibbles(p.add(8 + 16 * ib))));
            }
            false
        }
        // The grid-table i-quants: a sub-block of 32 is four 8-value (IQ2) or eight 4-value
        // (IQ3, gathered) grid entries, negated by 32 sign bits.
        IQ2_XXS => {
            debug_assert!(b.len() >= 66);
            let d = f16at(b, 0);
            for ib in 0..8 {
                let (a0, a1) = (u32at(b, 2 + 8 * ib), u32at(b, 6 + 8 * ib));
                s[2 * ib] = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                s[2 * ib + 1] = s[2 * ib];
                let g = [0, 1, 2, 3].map(|l| IQ2XXS_GRID[((a0 >> (8 * l)) & 255) as usize]);
                st(q, 32 * ib, signed(grid4x8(g), ksigns4(a1)));
            }
            false
        }
        IQ2_XS => {
            debug_assert!(b.len() >= 74);
            let d = f16at(b, 0);
            for ib in 0..8 {
                let sc = b[66 + ib];
                s[2 * ib] = d * (0.5 + (sc & 0xF) as f32) * 0.25;
                s[2 * ib + 1] = d * (0.5 + (sc >> 4) as f32) * 0.25;
                // The four 16-bit codes in one load (an array `map` here was not inlined).
                let w = p.add(2 + 8 * ib).cast::<u64>().read_unaligned();
                let v = |l: u32| (w >> (16 * l)) as u32 & 0xFFFF;
                let g = [
                    IQ2XS_GRID[(v(0) & 511) as usize],
                    IQ2XS_GRID[(v(1) & 511) as usize],
                    IQ2XS_GRID[(v(2) & 511) as usize],
                    IQ2XS_GRID[(v(3) & 511) as usize],
                ];
                let k = |l: u32| (KSIGNS_IQ2XS[(v(l) >> 9) as usize] as u32) << (8 * l);
                st(q, 32 * ib, signed(grid4x8(g), k(0) | k(1) | k(2) | k(3)));
            }
            false
        }
        IQ2_S => {
            debug_assert!(b.len() >= 82);
            let d = f16at(b, 0);
            for ib in 0..8 {
                let sc = b[74 + ib];
                s[2 * ib] = d * (0.5 + (sc & 0xF) as f32) * 0.25;
                s[2 * ib + 1] = d * (0.5 + (sc >> 4) as f32) * 0.25;
                let h = b[66 + ib] as usize;
                let lo = u32at(b, 2 + 4 * ib) as usize;
                // (Spelled out: an array `map` here was not inlined.)
                let i = |l: usize| ((lo >> (8 * l)) & 255) | ((h << (8 - 2 * l)) & 0x300);
                let g = [IQ2S_GRID[i(0)], IQ2S_GRID[i(1)], IQ2S_GRID[i(2)], IQ2S_GRID[i(3)]];
                st(q, 32 * ib, signed(grid4x8(g), u32at(b, 34 + 4 * ib)));
            }
            false
        }
        IQ3_XXS => {
            debug_assert!(b.len() >= 98);
            let d = f16at(b, 0);
            for ib in 0..8 {
                let aux = u32at(b, 66 + 4 * ib);
                s[2 * ib] = d * (0.5 + (aux >> 28) as f32) * 0.5;
                s[2 * ib + 1] = s[2 * ib];
                // Eight scalar loads: a gather of eight took longer.
                let w = p.add(2 + 8 * ib).cast::<u64>().read_unaligned();
                let e = |l: u32| IQ3XXS_GRID[((w >> (8 * l)) & 255) as usize] as i32;
                let g = _mm256_setr_epi32(e(0), e(1), e(2), e(3), e(4), e(5), e(6), e(7));
                st(q, 32 * ib, signed(g, ksigns4(aux)));
            }
            false
        }
        IQ3_S => {
            debug_assert!(b.len() >= 110);
            let d = f16at(b, 0);
            // Bit k of the sub-block's `qh` byte is bit 8 of its grid index k.
            let hbit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            for ib in 0..8 {
                let sc = b[106 + ib / 2] >> (4 * (ib % 2));
                s[2 * ib] = d * (1 + 2 * (sc & 0xF) as i32) as f32;
                s[2 * ib + 1] = s[2 * ib];
                let lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p.add(2 + 8 * ib) as *const __m128i));
                let h = _mm256_and_si256(_mm256_set1_epi32(b[66 + ib] as i32), hbit);
                let hi = _mm256_and_si256(_mm256_cmpeq_epi32(h, hbit), _mm256_set1_epi32(256));
                let g = _mm256_i32gather_epi32::<4>(IQ3S_GRID.as_ptr() as *const i32, _mm256_or_si256(lo, hi));
                st(q, 32 * ib, signed(g, u32at(b, 74 + 4 * ib)));
            }
            false
        }
        // `8 * grid + delta` (grid bytes -1, 0 or 1; delta +-1 per 8 or 32 values): the bytes
        // times 8 by a 16-bit shift whose spill into the next byte the mask drops.
        IQ1_S => {
            debug_assert!(b.len() >= 50);
            let d = f16at(b, 0);
            for ib in 0..8 {
                let qh = super::u16at(b, 34 + 2 * ib) as usize;
                s[2 * ib] = d * (2 * ((qh >> 12) & 7) + 1) as f32 * 0.125;
                s[2 * ib + 1] = s[2 * ib];
                let lo = u32at(b, 2 + 4 * ib) as usize;
                let i = |l: usize| ((lo >> (8 * l)) & 255) | (((qh >> (3 * l)) & 7) << 8);
                let g = grid4x8([IQ1S_GRID[i(0)], IQ1S_GRID[i(1)], IQ1S_GRID[i(2)], IQ1S_GRID[i(3)]]);
                let delta = _mm256_set1_epi8(if qh & 0x8000 != 0 { -1 } else { 1 });
                let g8 = _mm256_and_si256(_mm256_slli_epi16::<3>(g), _mm256_set1_epi8(-8));
                st(q, 32 * ib, _mm256_add_epi8(g8, delta));
            }
            false
        }
        IQ1_M => {
            debug_assert!(b.len() >= 56);
            let sc = [super::u16at(b, 48), super::u16at(b, 50), super::u16at(b, 52), super::u16at(b, 54)];
            let d = f16c_to_f32((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
            for ib in 0..8 {
                let sv = sc[ib / 2] >> (6 * (ib % 2));
                s[2 * ib] = d * (2 * (sv & 7) + 1) as f32 * 0.125;
                s[2 * ib + 1] = d * (2 * ((sv >> 3) & 7) + 1) as f32 * 0.125;
                let (h0, h1) = (b[32 + 2 * ib] as usize, b[32 + 2 * ib + 1] as usize);
                let lo = u32at(b, 4 * ib) as usize;
                let g = grid4x8([
                    IQ1S_GRID[(lo & 255) | ((h0 << 8) & 0x700)],
                    IQ1S_GRID[((lo >> 8) & 255) | ((h0 << 4) & 0x700)],
                    IQ1S_GRID[((lo >> 16) & 255) | ((h1 << 8) & 0x700)],
                    IQ1S_GRID[((lo >> 24) & 255) | ((h1 << 4) & 0x700)],
                ]);
                // -1 or +1 in every byte of an 8-value group.
                let dm = |h: usize, bit: usize| if h & bit != 0 { -1i64 } else { 0x0101_0101_0101_0101 };
                let delta = _mm256_set_epi64x(dm(h1, 0x80), dm(h1, 0x08), dm(h0, 0x80), dm(h0, 0x08));
                let g8 = _mm256_and_si256(_mm256_slli_epi16::<3>(g), _mm256_set1_epi8(-8));
                st(q, 32 * ib, _mm256_add_epi8(g8, delta));
            }
            false
        }
        Q1_0 => {
            debug_assert!(b.len() >= 18);
            for i in 0..4 {
                // 16 where the bit is set: +1, else -1.
                let v = _mm256_srli_epi16::<3>(high_bits(u32at(b, 2 + 4 * i)));
                st(q, 32 * i, _mm256_sub_epi8(v, _mm256_set1_epi8(1)));
            }
            s[..8].fill(f16at(b, 0));
            false
        }
        Q2_0 | PQ2_0 => {
            let n = kind.block_size() / 32;
            debug_assert!(b.len() >= 2 + 8 * n);
            for i in 0..n {
                st(q, 32 * i, fields2(p.add(2 + 8 * i)));
            }
            s[..2 * n].fill(f16at(b, 0));
            false
        }
        TQ2_0 => {
            debug_assert!(b.len() >= 66);
            for run in 0..2 {
                let v = _mm256_loadu_si256(p.add(32 * run) as *const __m256i);
                for l in 0..4 {
                    st(
                        q,
                        128 * run + 32 * l,
                        _mm256_sub_epi8(shr_and(v, 2 * l as i32, 3), _mm256_set1_epi8(1)),
                    );
                }
            }
            s.fill(f16at(b, 64));
            false
        }
        TQ1_0 => {
            debug_assert!(b.len() >= 54);
            trits(p, [32, 16], &b[48..52], q);
            s.fill(f16at(b, 52));
            false
        }
        PTQ1_0 => {
            debug_assert!(b.len() >= 28);
            trits(p, [16, 8], &b[24..26], q);
            s[..8].fill(f16at(b, 26));
            false
        }
        _ => {
            let bs = kind.block_size();
            decode_i8(
                kind,
                b,
                &mut std::slice::from_raw_parts_mut(q, QK_K)[..bs],
                &mut s[..bs / 16],
                &mut m[..bs / 16],
            )
        }
    }
}

/// Integer dot products of 32 int8 pairs, as 8 partial sums: lanes 0..4 add up to elements
/// 0..16, lanes 4..8 to elements 16..32. `|w| * |x|` pairs stay below 2^15 (the activations are
/// within +-127), so `maddubs` cannot saturate.
#[inline(always)]
unsafe fn dot32(w: *const i8, x: *const i8) -> __m256i {
    let wv = _mm256_load_si256(w as *const __m256i);
    let xv = _mm256_loadu_si256(x as *const __m256i);
    let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(wv, wv), _mm256_sign_epi8(xv, wv));
    _mm256_madd_epi16(p16, _mm256_set1_epi16(1))
}

/// `p[g] = s[g] * xs[g / 2] * (sum of q * xq over the 16 elements of group g)` for the `bs / 16`
/// groups of one block (of 32, 64, 128 or 256 elements; nothing past the block is read): the
/// terms the portable kernel adds up, bit for bit.
#[inline(always)]
unsafe fn products(q: *const i8, s: &[f32; 16], xq: *const i8, xs: *const f32, bs: usize, p: &mut [f32; 16]) {
    if bs == QBLOCK {
        let v = dot32(q, xq);
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256::<1>(v);
        // [lo01, lo23, hi01, hi23] -> [lo, hi, ..]
        let t = _mm_hadd_epi32(lo, hi);
        let t = _mm_hadd_epi32(t, t);
        p[0] = s[0] * *xs * _mm_cvtsi128_si32(t) as f32;
        p[1] = s[1] * *xs * _mm_extract_epi32::<1>(t) as f32;
        return;
    }
    if bs == 2 * QBLOCK {
        // Two blocks of 32 (Q2_0): [a01, a23, b01, b23 | a45, a67, b45, b67], added pairwise.
        let t = _mm256_hadd_epi32(dot32(q, xq), dot32(q.add(32), xq.add(32)));
        let t = _mm256_hadd_epi32(t, t);
        let (lo, hi) = (_mm256_castsi256_si128(t), _mm256_extracti128_si256::<1>(t));
        p[0] = s[0] * *xs * _mm_cvtsi128_si32(lo) as f32;
        p[1] = s[1] * *xs * _mm_cvtsi128_si32(hi) as f32;
        p[2] = s[2] * *xs.add(1) * _mm_extract_epi32::<1>(lo) as f32;
        p[3] = s[3] * *xs.add(1) * _mm_extract_epi32::<1>(hi) as f32;
        return;
    }
    // Blocks of 128 (Q1_0, PQ2_0, PTQ1_0) are one half of a super-block of 256.
    debug_assert!(bs == QK_K || bs == QK_K / 2);
    // Natural group order from [a_lo, b_lo, c_lo, d_lo | a_hi, b_hi, c_hi, d_hi].
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let twice = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
    for h in 0..bs / 128 {
        let (qh, xh) = (q.add(128 * h), xq.add(128 * h));
        let t0 = _mm256_hadd_epi32(dot32(qh, xh), dot32(qh.add(32), xh.add(32)));
        let t1 = _mm256_hadd_epi32(dot32(qh.add(64), xh.add(64)), dot32(qh.add(96), xh.add(96)));
        let isum = _mm256_permutevar8x32_epi32(_mm256_hadd_epi32(t0, t1), order);
        let sv = _mm256_loadu_ps(s.as_ptr().add(8 * h));
        let xsv = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(_mm_loadu_ps(xs.add(4 * h))), twice);
        let pv = _mm256_mul_ps(_mm256_mul_ps(sv, xsv), _mm256_cvtepi32_ps(isum));
        _mm256_storeu_ps(p.as_mut_ptr().add(8 * h), pv);
    }
}

/// One row against TC activation rows: `dot_row_generic` with the block unpacked and the integer
/// dot products formed by AVX2.
#[inline(always)]
unsafe fn dot_row<const TC: usize>(kind: GgmlType, row: &[u8], x: &Act) -> [f32; TC] {
    let (bs, ts) = (kind.block_size(), kind.type_size());
    let mut q = Q([0i8; QK_K]);
    let mut s = [0f32; 16];
    let mut m = [0f32; 16];
    let mut p = [0f32; 16];
    let mut acc = [0f32; TC];
    for (bi, blk) in row.chunks_exact(ts).enumerate() {
        let has_min = unpack(kind, blk, &mut q.0, &mut s, &mut m);
        let e0 = bi * bs;
        for (c, a) in acc.iter_mut().enumerate() {
            let xq = x.q.add(c * x.n_in + e0);
            let xs = x.s.add(c * x.n_in / QBLOCK + e0 / QBLOCK);
            products(q.0.as_ptr(), &s, xq, xs, bs, &mut p);
            let mut sum = 0f32;
            for pg in &p[..bs / 16] {
                sum += pg;
            }
            if has_min {
                let xh = x.h.add(c * x.n_in / 16 + e0 / 16);
                for g in 0..bs / 16 {
                    sum += m[g] * *xh.add(g);
                }
            }
            *a += sum;
        }
    }
    acc
}

/// Rows `r0..r1` of `m` (a quantized type) against TC activation rows, into `y[c * ys + r]`.
///
/// # Safety
/// The CPU has AVX2, FMA and F16C (`simd::avx2()`); `x` and `y` cover TC activation rows and the outputs written.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn rows<const TC: usize>(m: &GgufMatrix, x: &Act, y: *mut f32, ys: usize, r0: usize, r1: usize) {
    if wide_groups(m) && crate::kernels::i8gemm::available() {
        use GgmlType::*;
        match m.kind {
            // (Any column group: the weights unpacked once for all of its tokens.)
            Q2_K => return with_inputs::<TC>(m.kind, x, |packed| rows_q2::<TC>(m, x, y, ys, r0, r1, packed)),
            Q3_K => return with_inputs::<TC>(m.kind, x, |packed| rows_scaled::<TC, 110, 4>(m, x, y, ys, r0..r1, packed)),
            Q6_K => return with_inputs::<TC>(m.kind, x, |packed| rows_scaled::<TC, 210, 32>(m, x, y, ys, r0..r1, packed)),
            IQ4_XS => return with_inputs::<TC>(m.kind, x, |packed| rows_scaled::<TC, 136, 128>(m, x, y, ys, r0..r1, packed)),
            NVFP4 => return with_inputs::<TC>(m.kind, x, |packed| rows_nvfp4::<TC>(m, x, y, ys, r0, r1, packed)),
            Q8_0 if TC == 1 && m.n_in == QK_K => return rows_q8_group(m, x, y, r0, r1),
            Q8_0 => return with_inputs::<TC>(m.kind, x, |packed| rows_b32::<TC, 34, 128>(m, x, y, ys, r0, r1, packed)),
            MXFP4 => return with_inputs::<TC>(m.kind, x, |packed| rows_b32::<TC, 17, 128>(m, x, y, ys, r0, r1, packed)),
            IQ3_XXS | IQ3_S if !m.x4 && iq3_on() => {
                return with_inputs::<TC>(m.kind, x, |packed| rows_iq3::<TC>(m, x, y, ys, r0, r1, packed));
            }
            IQ2_XXS | IQ2_XS | IQ2_S | IQ1_S | IQ1_M if !m.x4 && grid_on() => {
                return with_inputs::<TC>(m.kind, x, |packed| rows_grid::<TC>(m, x, y, ys, r0, r1, packed));
            }
            _ if b32_kind(m.kind) && !m.x4 && b32_on() => {
                let run = match m.kind {
                    Q4_0 => rows_b32::<TC, 18, 8>,
                    Q4_1 => rows_b32::<TC, 20, 8>,
                    Q5_0 => rows_b32::<TC, 22, 16>,
                    Q5_1 => rows_b32::<TC, 24, 16>,
                    IQ4_NL => rows_b32::<TC, 18, 128>,
                    _ => unreachable!(),
                };
                return with_inputs::<TC>(m.kind, x, |packed| run(m, x, y, ys, r0, r1, packed));
            }
            _ => {}
        }
    }
    let mut r = r0;
    // Up to three tokens (a token's activation planes, see `quant::ActPlanes`): four rows at a
    // time as one token's ([`rows4`]), each unpacked once for all of them.
    if t1x4_on() && (TC == 1 || TC <= rows4_tokens()) && r + 4 <= r1 {
        FOUR_ROWS.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            let run = if is_x86_feature_detected!("avxvnni") {
                batch4_vnni::<TC>
            } else {
                batch4_avx2::<TC>
            };
            r = run(m, x, y, ys, r, r1, &mut scratch);
        });
    }
    for r in r..r1 {
        let o = dot_row::<TC>(m.kind, m.row(r), x);
        for c in 0..TC {
            *y.add(c * ys + r) = o[c];
        }
    }
}

/// Most tokens [`rows`] takes four rows at a time (3; `OXINFER_ROWS4_TOKENS`, to compare: more
/// tokens go a row at a time, or side by side in [`rows_lanes`]).
fn rows4_tokens() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("OXINFER_ROWS4_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(3))
}

/// Whether the AVX2 fallback takes four rows at a time (`OXINFER_T1X4=0` disables it).
fn t1x4_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_T1X4").map_or(true, |v| v != "0"))
}

/// `out[4 i + k] = rows[k][i]` for `i` and `k` in 0..4.
#[inline(always)]
unsafe fn transpose4(rows: [*const f32; 4], out: *mut f32) {
    let [mut a, mut b, mut c, mut d] = rows.map(|p| _mm_loadu_ps(p));
    _MM_TRANSPOSE4_PS(&mut a, &mut b, &mut c, &mut d);
    for (i, v) in [a, b, c, d].into_iter().enumerate() {
        _mm_storeu_ps(out.add(4 * i), v);
    }
}

/// Reuse about 20 KiB of expansion scratch per worker across short
/// row jobs. Each chunk overwrites every scale and offset it consumes.
struct FourRows {
    lanes: [LaneRow; 4],
    scales: [f32; FOUR_SCALES],
    offsets: [f32; FOUR_SCALES],
}

const FOUR_SCALES: usize = (LANE_CHUNK / 16 + 16) * 4;

thread_local! {
    static FOUR_ROWS: std::cell::RefCell<Box<FourRows>> = std::cell::RefCell::new(Box::new(FourRows {
        lanes: LaneRow::four(),
        scales: [0.; FOUR_SCALES],
        offsets: [0.; FOUR_SCALES],
    }));
}

#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn batch4_vnni<const TC: usize>(
    m: &GgufMatrix,
    x: &Act,
    y: *mut f32,
    ys: usize,
    mut r: usize,
    r1: usize,
    s: &mut FourRows,
) -> usize {
    while r + 4 <= r1 {
        rows4::<TC, true>(m, x, y, ys, r, s);
        r += 4;
    }
    r
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn batch4_avx2<const TC: usize>(
    m: &GgufMatrix,
    x: &Act,
    y: *mut f32,
    ys: usize,
    mut r: usize,
    r1: usize,
    s: &mut FourRows,
) -> usize {
    while r + 4 <= r1 {
        rows4::<TC, false>(m, x, y, ys, r, s);
        r += 4;
    }
    r
}

/// Four independent rows against TC activation rows, one output row per
/// SIMD lane. A chunk of each row is unpacked once, outside the multiply
/// loop. The sums still follow [`dot_row`] exactly, including the order of
/// the products and offsets that would form a chain of 32 dependent
/// additions per K-quant super-block on a single row.
#[inline(always)]
unsafe fn rows4<const TC: usize, const VNNI: bool>(m: &GgufMatrix, x: &Act, y: *mut f32, ys: usize, r: usize, scratch: &mut FourRows) {
    let FourRows {
        lanes: u,
        scales: st,
        offsets: mt,
    } = scratch;
    let kind = m.kind;
    let (bs, ts) = (kind.block_size(), kind.type_size());
    let n = m.n_in;
    let rows: [&[u8]; 4] = std::array::from_fn(|k| m.row(r + k));
    let mut acc = [_mm_setzero_ps(); TC];
    let mut e0 = 0;
    while e0 < n {
        let nb = (n - e0).min(LANE_CHUNK) / bs;
        let mut has_min = false;
        for (k, u) in u.iter_mut().enumerate() {
            // (Whether a format has offsets does not depend on the row.)
            has_min = unpack_blocks(kind, &rows[k][e0 / bs * ts..(e0 / bs + nb) * ts], u, false);
        }
        // Four groups of the four rows at a time: `st[4 g + k]` is row `k`'s scale of group `g`.
        let ng = nb * bs / 16;
        let mut g = 0;
        while g < ng {
            transpose4(std::array::from_fn(|k| u[k].s.as_ptr().add(g)), st.as_mut_ptr().add(4 * g));
            if has_min {
                transpose4(std::array::from_fn(|k| u[k].m.as_ptr().add(g)), mt.as_mut_ptr().add(4 * g));
            }
            g += 4;
        }
        let ones = _mm256_set1_epi16(1);
        for b in 0..nb {
            for (c, acc) in acc.iter_mut().enumerate() {
                let (xq, xs, xhs) = (x.q.add(c * n), x.s.add(c * n / QBLOCK), x.h.add(c * n / 16));
                let mut sum = _mm_setzero_ps();
                for j in 0..bs / 32 {
                    let o = b * bs + 32 * j;
                    let e = e0 + o;
                    let xv = _mm256_loadu_si256(xq.add(e) as *const __m256i);
                    // [`dot32`] of each row: 8 partial sums, 4 per 16 weights.
                    // Shift signed weights to unsigned bytes for VNNI and
                    // cancel the +128 once for all four rows.
                    let zero = _mm256_setzero_si256();
                    let sign = _mm256_set1_epi8(-128);
                    let bias = if VNNI {
                        _mm256_sub_epi32(zero, _mm256_dpbusd_avx_epi32(zero, sign, xv))
                    } else {
                        zero
                    };
                    let v: [__m256i; 4] = std::array::from_fn(|k| {
                        let wv = _mm256_load_si256(u[k].q.as_ptr().add(o) as *const __m256i);
                        if VNNI {
                            _mm256_dpbusd_avx_epi32(bias, _mm256_xor_si256(wv, sign), xv)
                        } else {
                            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(wv, wv), _mm256_sign_epi8(xv, wv)), ones)
                        }
                    });
                    // [the four rows' sums of the first 16 | of the second 16]
                    let pair = |a, b| {
                        let (a, b) = (_mm256_castsi256_ps(a), _mm256_castsi256_ps(b));
                        _mm256_add_epi32(
                            _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(a, b)),
                            _mm256_castps_si256(_mm256_shuffle_ps::<0xdd>(a, b)),
                        )
                    };
                    let t = pair(pair(v[0], v[1]), pair(v[2], v[3]));
                    let sx = _mm256_mul_ps(_mm256_loadu_ps(st.as_ptr().add(o / 4)), _mm256_set1_ps(*xs.add(e / QBLOCK)));
                    let p = _mm256_mul_ps(sx, _mm256_cvtepi32_ps(t));
                    sum = _mm_add_ps(sum, _mm256_castps256_ps128(p));
                    sum = _mm_add_ps(sum, _mm256_extractf128_ps::<1>(p));
                }
                if has_min {
                    for g in b * bs / 16..(b + 1) * bs / 16 {
                        let xh = _mm_set1_ps(*xhs.add(e0 / 16 + g));
                        sum = _mm_add_ps(sum, _mm_mul_ps(_mm_loadu_ps(mt.as_ptr().add(4 * g)), xh));
                    }
                }
                *acc = _mm_add_ps(*acc, sum);
            }
        }
        e0 += nb * bs;
    }
    for (c, acc) in acc.iter().enumerate() {
        _mm_storeu_ps(y.add(c * ys + r), *acc);
    }
}

/// Sixteen unsigned × signed dot products, one per group of 16 bytes.
/// Even the largest Q8_0 sum fits in i32 (16 × 255 × 127).
/// The caller has AVX-512 VNNI and `xq` points to 256 activation values.
#[inline(always)]
unsafe fn dot_16x16(w: [__m512i; 4], xq: *const i8) -> __m512i {
    let order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    let v: [__m512i; 4] = std::array::from_fn(|i| {
        let xq = _mm512_loadu_si512(xq.add(64 * i).cast());
        _mm512_dpbusd_epi32(_mm512_setzero_si512(), w[i], xq)
    });
    // Horizontal pairs within each 128-bit lane, twice, then
    // restore group order across the four 64-weight vectors.
    let pairs = |a, b| {
        let (a, b) = (_mm512_castsi512_ps(a), _mm512_castsi512_ps(b));
        _mm512_add_epi32(
            _mm512_castps_si512(_mm512_shuffle_ps::<0x88>(a, b)),
            _mm512_castps_si512(_mm512_shuffle_ps::<0xdd>(a, b)),
        )
    };
    let t = pairs(pairs(v[0], v[1]), pairs(v[2], v[3]));
    _mm512_permutexvar_epi32(order, t)
}

/// The 64 codes in 32 bytes. Each group contains eight (NVFP4) or
/// sixteen (IQ4_XS, MXFP4) bytes of low nibbles then high nibbles.
#[inline(always)]
unsafe fn map_nibbles<const SHORT: bool>(packed: __m256i, lut: __m512i) -> __m512i {
    let order = if SHORT {
        _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3)
    } else {
        _mm512_setr_epi64(0, 1, 0, 1, 2, 3, 2, 3)
    };
    let pairs = _mm512_permutexvar_epi64(order, _mm512_castsi256_si512(packed));
    let nib = _mm512_mask_srli_epi16::<4>(pairs, if SHORT { 0xf0f0_f0f0 } else { 0xff00_ff00 }, pairs);
    _mm512_shuffle_epi8(lut, _mm512_and_si512(nib, _mm512_set1_epi8(15)))
}

/// The eight MXFP4 scales at `p` (blocks of 17 bytes). For exponents
/// zero and one, [`e8m0_half`] gives a subnormal power of two.
#[inline(always)]
unsafe fn mx_scales(p: *const u8) -> __m256 {
    let raw: [u8; 8] = std::array::from_fn(|i| *p.add(i * 17));
    let e = _mm256_cvtepu8_epi32(_mm_loadl_epi64(raw.as_ptr().cast()));
    let normal = _mm256_slli_epi32::<23>(_mm256_sub_epi32(e, _mm256_set1_epi32(1)));
    let tiny = _mm256_sllv_epi32(_mm256_set1_epi32(0x0020_0000), e);
    _mm256_castsi256_ps(_mm256_blendv_epi8(normal, tiny, _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e)))
}

/// Codes and scales of eight consecutive MXFP4 blocks.
#[inline(always)]
unsafe fn mx_block(p: *const u8, bias: i8) -> ([__m512i; 4], __m256) {
    let t = _mm_xor_si128(_mm_loadu_si128(KVALUES_MXFP4.as_ptr().cast()), _mm_set1_epi8(bias));
    let lut = _mm512_broadcast_i32x4(t);
    let mut w = [_mm512_setzero_si512(); 4];
    for (i, v) in w.iter_mut().enumerate() {
        let q = p.add(i * 34 + 1);
        let a = _mm_loadu_si128(q.cast());
        let b = _mm_loadu_si128(q.add(17).cast());
        *v = map_nibbles::<false>(_mm256_set_m128i(b, a), lut);
    }
    (w, mx_scales(p))
}

/// Four consecutive NVFP4 blocks in column order for row expansion.
/// Their E2M1 values are doubled and the E4M3 scales are halved.
#[inline(always)]
unsafe fn nvfp4_block(b: &[u8; 4 * 36]) -> ([__m512i; 4], __m512) {
    let p = b.as_ptr();
    let lut = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_MXFP4.as_ptr().cast()));
    // Eight code bytes per group, low nibbles first then high nibbles.
    // A closure here can be compiled without this kernel's target features.
    let mut w = [_mm512_setzero_si512(); 4];
    for (i, v) in w.iter_mut().enumerate() {
        let packed = _mm256_loadu_si256(p.add(36 * i + 4).cast());
        *v = map_nibbles::<true>(packed, lut);
    }
    let raw: [i32; 4] = std::array::from_fn(|i| p.add(36 * i).cast::<i32>().read_unaligned());
    (w, nvfp4_scales(_mm_loadu_si128(raw.as_ptr().cast())))
}

/// Sixteen E4M3 scales in group order, halved to match the E2M1 table.
#[inline(always)]
unsafe fn nvfp4_scales(raw: __m128i) -> __m512 {
    // The scale byte 0x7f alone is a special zero, as in ggml.
    let x = _mm512_cvtepu8_epi32(raw);
    let x = _mm512_maskz_and_epi32(_mm512_cmpneq_epi32_mask(x, _mm512_set1_epi32(127)), x, _mm512_set1_epi32(127));
    let sub = _mm512_cmplt_epi32_mask(x, _mm512_set1_epi32(8));
    // Shift the biased exponent and mantissa together. At exponent
    // zero this gives (1 + m/8) * 2^-8. Double it and remove the
    // implicit leading bit to get the exact subnormal m * 2^-10.
    let biased = _mm512_add_epi32(x, _mm512_set1_epi32(119 << 3));
    let f = _mm512_castsi512_ps(_mm512_slli_epi32::<20>(biased));
    _mm512_mask_fmsub_ps(f, sub, _mm512_set1_ps(2.0), _mm512_set1_ps(1.0 / 128.0))
}

/// Which formats have a full 256 weights at a time for `unpack_wide`.
/// A partial group of 32- or 64-weight blocks takes the AVX2 fallback.
fn wide_unpack(kind: GgmlType, blocks: &[u8]) -> bool {
    use GgmlType::*;
    match kind {
        Q3_K | IQ4_XS => {}
        MXFP4 if blocks.len().is_multiple_of(8 * 17) => {}
        NVFP4 if blocks.len().is_multiple_of(4 * 36) => {}
        _ if b32_kind(kind) && b32_on() && blocks.len().is_multiple_of(8 * kind.type_size()) => {}
        _ => return false,
    }
    crate::kernels::i8gemm::available()
}

/// The same unpacking as the dot products, for the int8 GEMM and for
/// groups of tokens using [`rows_lanes`]. Write the signed bytes of
/// `decode_i8`, undoing any bias for unsigned dot products.
///
/// # Safety
/// AVX-512 BW. `wide_unpack(kind, blocks)` is true. `q` has room for
/// the weights and `s` for the scales (one per 16 values). Affine
/// formats also require `m` with room for one offset per scale.
#[target_feature(enable = "avx512f,avx512bw,avx2,fma,f16c")]
unsafe fn unpack_wide(kind: GgmlType, blocks: &[u8], q: *mut i8, s: *mut f32, m: *mut f32) {
    use GgmlType::*;
    #[inline(always)]
    unsafe fn store(q: *mut i8, s: *mut f32, i: usize, block: ([__m512i; 4], __m512), bias: i8) {
        let (w, sc) = block;
        for (j, v) in w.iter().enumerate() {
            _mm512_storeu_si512(q.add(QK_K * i + 64 * j).cast(), _mm512_sub_epi8(*v, _mm512_set1_epi8(bias)));
        }
        _mm512_storeu_ps(s.add(16 * i), sc);
    }
    match kind {
        Q3_K => {
            for (i, b) in blocks.as_chunks::<110>().0.iter().enumerate() {
                store(q, s, i, q3_block(b, false), 4);
            }
        }
        IQ4_XS => {
            for (i, b) in blocks.as_chunks::<136>().0.iter().enumerate() {
                store(q, s, i, iq4xs_block::<1>(b), -128);
            }
        }
        MXFP4 => {
            for (i, b) in blocks.as_chunks::<{ 8 * 17 }>().0.iter().enumerate() {
                let (w, sc) = mx_block(b.as_ptr(), 0);
                store(q, s, i, (w, per16(sc)), 0);
            }
        }
        NVFP4 => {
            for (i, b) in blocks.as_chunks::<{ 4 * 36 }>().0.iter().enumerate() {
                store(q, s, i, nvfp4_block(b), 0);
            }
        }
        Q4_0 | Q4_1 | Q5_0 | Q5_1 | IQ4_NL => {
            let bias = match kind {
                Q4_0 | Q4_1 => 8,
                Q5_0 | Q5_1 => 16,
                _ => -128,
            };
            for (i, b) in blocks.chunks_exact(8 * kind.type_size()).enumerate() {
                let (w, sc, mn) = b32_tile(kind, b.as_ptr());
                store(q, s, i, (w, per16(sc)), bias);
                if matches!(kind, Q4_1 | Q5_1) {
                    _mm512_storeu_ps(m.add(16 * i), per16(mn));
                }
            }
        }
        _ => unreachable!(),
    }
}

/// Four 64-weight blocks as four vectors. Lane g holds the weights
/// 0..4, 4..8, 8..12 or 12..16 of group g. The packed words alternate
/// between the first and second 4-byte group, with weights 8..16 in
/// their high nibbles.
#[inline(always)]
unsafe fn nvfp4_columns(b: &[u8; 4 * 36]) -> ([__m512i; 4], __m512) {
    let p = b.as_ptr();
    let lut = _mm512_add_epi8(
        _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_MXFP4.as_ptr().cast())),
        _mm512_set1_epi8(32),
    );

    // Four blocks of nine words. Load all 144 bytes in three reads.
    // The four scale words are at positions 0, 9, 18 and 27. After
    // extracting them, fill their slots with words 32 through 35.
    // Their positions modulo four match the broadcast's lanes.
    let a = _mm512_loadu_si512(p.cast());
    let b = _mm512_loadu_si512(p.add(64).cast());
    let tail = _mm512_broadcast_i32x4(_mm_loadu_si128(p.add(128).cast()));
    let ix = _mm512_setr_epi32(0, 9, 18, 27, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    let scales = nvfp4_scales(_mm512_castsi512_si128(_mm512_permutex2var_epi32(a, ix, b)));
    let a = _mm512_mask_blend_epi32(0x0201, a, tail);
    let b = _mm512_mask_blend_epi32(0x0804, b, tail);
    // One word of each eight-byte group per vector, in group order.
    let even = _mm512_permutex2var_epi32(a, _mm512_setr_epi32(1, 3, 5, 7, 10, 12, 14, 16, 19, 21, 23, 25, 28, 30, 0, 18), b);
    let odd = _mm512_permutex2var_epi32(a, _mm512_setr_epi32(2, 4, 6, 8, 11, 13, 15, 17, 20, 22, 24, 26, 29, 31, 9, 27), b);
    let mask = _mm512_set1_epi8(15);
    let w = [
        _mm512_shuffle_epi8(lut, _mm512_and_si512(even, mask)),
        _mm512_shuffle_epi8(lut, _mm512_and_si512(odd, mask)),
        _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16::<4>(even), mask)),
        _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16::<4>(odd), mask)),
    ];
    (w, scales)
}

/// Each lane accumulates a full group of 16, including the correction
/// for the bias in the unsigned weights. No horizontal sum is needed.
#[inline(always)]
unsafe fn packed_dot(w: [__m512i; 4], q: &[__m512i; 4], mut off: __m512i) -> __m512i {
    for i in 0..4 {
        off = _mm512_dpbusd_epi32(off, w[i], q[i]);
    }
    off
}

/// Read and transpose 256 adjacent activation bytes.
#[inline(always)]
unsafe fn pack_input(x: *const i8) -> [__m512i; 4] {
    let x0 = _mm512_loadu_si512(x.cast());
    let x1 = _mm512_loadu_si512(x.add(64).cast());
    let x2 = _mm512_loadu_si512(x.add(128).cast());
    let x3 = _mm512_loadu_si512(x.add(192).cast());
    transpose_words([x0, x1, x2, x3])
}

/// Four words of each 16-value group go into the same lane of
/// four vectors. Four VNNI instructions can then add the products
/// directly into each group's sum.
#[inline(always)]
unsafe fn transpose_words([x0, x1, x2, x3]: [__m512i; 4]) -> [__m512i; 4] {
    let a = _mm512_unpacklo_epi32(x0, x1);
    let b = _mm512_unpacklo_epi32(x2, x3);
    let c = _mm512_unpackhi_epi32(x0, x1);
    let d = _mm512_unpackhi_epi32(x2, x3);
    let order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    [
        _mm512_permutexvar_epi32(order, _mm512_unpacklo_epi64(a, b)),
        _mm512_permutexvar_epi32(order, _mm512_unpackhi_epi64(a, b)),
        _mm512_permutexvar_epi32(order, _mm512_unpacklo_epi64(c, d)),
        _mm512_permutexvar_epi32(order, _mm512_unpackhi_epi64(c, d)),
    ]
}

/// Use a single transposed copy per task. A single token usually
/// costs less in the original order. NVFP4 and the IQ1, IQ2 and IQ3
/// grids produce packed weight words directly, even for a single token.
#[inline(always)]
unsafe fn with_inputs<const TC: usize>(kind: GgmlType, x: &Act, run: impl FnOnce(&[[__m512i; 4]])) {
    if TC == 1 && !matches!(kind, GgmlType::NVFP4 | GgmlType::IQ3_XXS | GgmlType::IQ3_S) && grid_k(kind).is_none() {
        return run(&[]);
    }
    thread_local! {
        static INPUT: std::cell::RefCell<Vec<[__m512i; 4]>> = const {std::cell::RefCell::new(Vec::new())};
    }
    INPUT.with_borrow_mut(|packed| {
        pack_inputs(x, TC, packed);
        run(packed);
    });
}

#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2")]
unsafe fn pack_inputs(x: &Act, tokens: usize, packed: &mut Vec<[__m512i; 4]>) {
    let n = x.n_in;
    let groups = n.div_ceil(QK_K);
    packed.clear();
    packed.reserve(tokens * groups);
    for c in 0..tokens {
        for sb in 0..groups {
            // Match rows_b32's overlapping last group, within this token.
            let at = (sb * QK_K).min(n - QK_K);
            packed.push(pack_input(x.q.add(c * n + at)));
        }
    }
}

#[inline(always)]
unsafe fn weight_words<const TC: usize>(w: [__m512i; 4]) -> [__m512i; 4] {
    if TC == 1 { w } else { transpose_words(w) }
}

/// One dot per group in the same arithmetic order as [`dot_16x16`]
/// for the floating-point operations that follow.
#[inline(always)]
unsafe fn group_dot<const TC: usize>(w: [__m512i; 4], x: &Act, packed: &[[__m512i; 4]], at: usize, bias: __m512i) -> __m512i {
    if TC == 1 {
        _mm512_add_epi32(dot_16x16(w, x.q.add(at)), bias)
    } else {
        // SAFETY: with_inputs packed every 256-value group of every token.
        packed_dot(w, packed.get_unchecked(at / QK_K), bias)
    }
}

/// Transpose four columns, padding missing columns with zeros.
/// In 128-bit lane j, output m holds element 4j + m of each column.
#[inline(always)]
unsafe fn quad<const TC: usize>(t: &[__m512; TC], h: usize) -> [__m512; 4] {
    #[inline(always)]
    unsafe fn col<const TC: usize>(t: &[__m512; TC], c: usize) -> __m512 {
        if c < TC { t[c] } else { _mm512_setzero_ps() }
    }
    let (a, b, c, d) = (col(t, 4 * h), col(t, 4 * h + 1), col(t, 4 * h + 2), col(t, 4 * h + 3));
    let (l0, h0) = (_mm512_unpacklo_ps(a, b), _mm512_unpackhi_ps(a, b));
    let (l1, h1) = (_mm512_unpacklo_ps(c, d), _mm512_unpackhi_ps(c, d));
    [
        _mm512_shuffle_ps::<0x44>(l0, l1),
        _mm512_shuffle_ps::<0xEE>(l0, l1),
        _mm512_shuffle_ps::<0x44>(h0, h1),
        _mm512_shuffle_ps::<0xEE>(h0, h1),
    ]
}

/// Accumulate four columns in the low half of the result. In each
/// 128-bit lane, add the N terms in order before moving to the next.
#[inline(always)]
unsafe fn add_quad<const N: usize>(q: [__m512; N], sum: __m256) -> __m256 {
    let mut h = _mm256_castps256_ps128(sum);
    for lane in 0..4 {
        for x in q {
            let v = match lane {
                0 => _mm512_castps512_ps128(x),
                1 => _mm512_extractf32x4_ps::<1>(x),
                2 => _mm512_extractf32x4_ps::<2>(x),
                _ => _mm512_extractf32x4_ps::<3>(x),
            };
            h = _mm_add_ps(h, v);
        }
    }
    _mm256_insertf128_ps::<0>(sum, h)
}

/// Sum four NVFP4 blocks of four 16-weight products per token.
/// Up to four columns share one 128-bit lane per block.
/// Add those blocks to the total in order.
#[inline(always)]
unsafe fn sum_nv<const TC: usize>(p: &[__m512; TC], acc: &mut __m256) {
    let mut blocks = [_mm512_setzero_ps(); 2];
    for h in 0..2 {
        let [x0, x1, x2, x3] = quad(p, h);
        blocks[h] = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(x0, x1), x2), x3);
    }
    let [a, d] = blocks;
    if TC <= 4 {
        *acc = add_quad([a], *acc);
        return;
    }
    // Interleave the two sets of four columns, eight lanes per block.
    let lo = _mm512_permutex2var_ps(a, _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23), d);
    let hi = _mm512_permutex2var_ps(
        a,
        _mm512_setr_epi32(8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31),
        d,
    );
    for v in [lo, hi] {
        *acc = _mm256_add_ps(*acc, _mm512_castps512_ps256(v));
        *acc = _mm256_add_ps(*acc, _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(v))));
    }
}

/// Four blocks of 64 weights against each token. Restore signed dot products
/// using the activations' sums. Sum a block's four 16-value groups in order,
/// then the blocks in order, as in [`dot_row`].
///
/// # Safety
/// As [`rows`] for NVFP4 with a multiple of 256 columns. The CPU also has
/// AVX-512 BW and VNNI.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma,f16c")]
unsafe fn rows_nvfp4<const TC: usize>(m: &GgufMatrix, x: &Act, y: *mut f32, ys: usize, r0: usize, r1: usize, packed: &[[__m512i; 4]]) {
    let n = m.n_in;
    // Two rows share the packed input loads even for a single token.
    let ahead = 2 * stream_ahead(m);
    let mut r = r0;
    while r < r1 {
        let rr = (r1 - r).min(2);
        let mut acc = [_mm256_setzero_ps(); 2];
        let (a, b) = (m.row(r).as_chunks::<144>().0, m.row(r + rr - 1).as_chunks::<144>().0);
        let future = (r + ahead < r1).then(|| m.row(r + ahead).as_ptr());
        let future_b = (r + ahead + 1 < r1).then(|| m.row(r + ahead + 1).as_ptr());
        for (sb, (a, b)) in a.iter().zip(b).enumerate() {
            prefetch_step(future, sb, 144);
            prefetch_step(future_b, sb, 144);
            let (wa, sa) = nvfp4_columns(a);
            let (wb, scale_b) = nvfp4_columns(b);
            let p = pair_terms::<TC, 32>(x, packed, n, sb, [wa, wb], [sa, scale_b]);
            match TC {
                1 => sum_nv::<2>(p.as_flattened().try_into().unwrap(), &mut acc[0]),
                2 => sum_nv::<4>(p.as_flattened().try_into().unwrap(), &mut acc[0]),
                3 => sum_nv::<6>(p.as_flattened().try_into().unwrap(), &mut acc[0]),
                4 => sum_nv::<8>(p.as_flattened().try_into().unwrap(), &mut acc[0]),
                _ => {
                    for k in 0..2 {
                        sum_nv(&p[k], &mut acc[k])
                    }
                }
            }
        }
        store_pair::<TC>(acc, y, ys, r, rr);
        r += rr;
    }
}

/// The 4- and 5-bit formats controlled by `OXINFER_B32`.
fn b32_kind(kind: GgmlType) -> bool {
    use GgmlType::*;
    matches!(kind, Q4_0 | Q4_1 | Q5_0 | Q5_1 | IQ4_NL)
}

/// The block-of-32 decoders can overlap the last two groups when a row
/// contains at least 256 weights. Other kernels need whole groups.
fn wide_groups(m: &GgufMatrix) -> bool {
    m.n_in.is_multiple_of(QK_K) || (m.n_in >= QK_K && (matches!(m.kind, GgmlType::Q8_0 | GgmlType::MXFP4) || b32_kind(m.kind)))
}

/// How many tokens share a VNNI weight decode in one group.
/// The VNNI decoders share the weights for up to eight tokens.
/// Set `OXINFER_COLS` to compare with [`rows_lanes`].
pub(super) fn wide_cols(m: &GgufMatrix, t: usize) -> bool {
    use GgmlType::*;
    if !wide_groups(m) {
        return false;
    }
    let kind = m.kind;
    static MAX: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let max = *MAX.get_or_init(|| std::env::var("OXINFER_COLS").ok().and_then(|v| v.parse().ok()));
    let grid = (matches!(kind, IQ3_XXS | IQ3_S) && iq3_on()) || (grid_k(kind).is_some() && grid_on());
    t <= max.unwrap_or(crate::kernels::COLS_MAX)
        && crate::kernels::i8gemm::available()
        && (matches!(kind, Q2_K | Q3_K | Q6_K | IQ4_XS | Q8_0 | MXFP4 | NVFP4) || (b32_kind(kind) && b32_on()) || grid)
}

/// Whether `t` tokens of `kind` go side by side in [`rows_lanes`] (where [`lanes_on`]): two
/// tokens only per [`lanes_pair`]; three only for MXFP4, the others' four-row kernels ([`rows4`]) or
/// VNNI row kernels being faster there; four or more unless [`wide_cols`].
pub(super) fn lanes_for(m: &GgufMatrix, t: usize) -> bool {
    match t {
        0 | 1 => false,
        2 => lanes_pair(),
        _ if wide_cols(m, t) => false,
        3 => m.kind == GgmlType::MXFP4 || std::env::var_os("OXINFER_LANES3").is_some(),
        _ => true,
    }
}

/// Whether the VNNI decoders of the blocks of 32 are on (`OXINFER_B32=0`: the AVX2
/// kernels, to compare; the same bits).
fn b32_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_B32").map_or(true, |v| v != "0"))
}

/// Offset of the second load in 16-bit words. With a single
/// header word, two consecutive loads include all eight scales.
const fn b32_middle(header: usize) -> usize {
    if header == 1 { 32 } else { 4 * (header + 8) - 16 }
}

/// The 16-bit permutation indices used by b32_block.
/// Pair 0 uses the first vector and pair 3 the last.
/// The two inner pairs may span adjacent vectors. With one
/// header word the first two vectors cover all eight scales
/// and the entire third pair without overlap.
const fn b32_indices(header: usize) -> [[u16; 32]; 6] {
    let words = header + 8;
    let middle = b32_middle(header);
    let last = 8 * words - 32;
    let mut idx = [[0; 32]; 6];
    let mut i = 0;
    while i < 32 {
        // Each block's nibbles twice, for its low and high halves.
        let q = i / 16 * words + header + i % 8;
        let left = 2 * words + q;
        let right = 4 * words + q;
        idx[0][i] = q as u16;
        idx[1][i] = if left < 32 { left } else { 32 + left - middle } as u16;
        idx[2][i] = if right < middle + 32 { right - middle } else { 32 + right - last } as u16;
        idx[3][i] = (6 * words + q - last) as u16;

        // All scales, all biases, then the 8 little-endian u32s
        // containing bit 4. Unused fields can select any lane.
        let (r, off) = match i {
            0..8 => (i, 0),
            8..16 => (i - 8, 1),
            _ => ((i - 16) / 2, header.saturating_sub(2) + i % 2),
        };
        let at = r * words + off;
        match r {
            _ if header == 1 => idx[4][i] = (r * words) as u16,
            0..3 => idx[4][i] = at as u16,
            3..6 => idx[4][i] = (32 + at - middle) as u16,
            _ => idx[5][i] = (at - last) as u16,
        }
        i += 1;
    }
    idx
}

/// Eight GGML blocks of 32 weights. Each contains H halfwords
/// of headers then eight halfwords of nibble pairs.
#[inline(always)]
unsafe fn b32_block<const H: usize, const IQ: bool>(p: *const u8) -> ([__m512i; 4], __m256, __m256) {
    // H=1 for Q4_0 and IQ4_NL, 2 for Q4_1, 3 for Q5_0, 4 for Q5_1.
    // Each of these three loads is within the eight-block slice.
    let words = 8 + H;
    let a = _mm512_loadu_si512(p.cast());
    let middle = b32_middle(H);
    let b = _mm512_loadu_si512(p.add(2 * middle).cast());
    let c = _mm512_loadu_si512(p.add(16 * words - 64).cast());
    let indices = &const { b32_indices(H) };
    let idx = |i: usize| _mm512_loadu_si512(indices[i].as_ptr().cast());
    let pairs = [
        _mm512_permutexvar_epi16(idx(0), a),
        _mm512_permutex2var_epi16(a, idx(1), b),
        if H == 1 {
            _mm512_permutexvar_epi16(idx(2), b)
        } else {
            _mm512_permutex2var_epi16(b, idx(2), c)
        },
        _mm512_permutexvar_epi16(idx(3), c),
    ];
    // For Q4_0 and IQ4_NL the scale words are 0, 9, ..., 63.
    // Larger headers need two more blocks from the last load.
    let h0 = _mm512_permutex2var_epi16(a, idx(4), b);
    let h1 = if H == 1 {
        h0
    } else {
        _mm512_mask_permutexvar_epi16(h0, 0xf000c0c0, idx(5), c)
    };
    let scale = _mm256_cvtph_ps(_mm512_castsi512_si128(h1));
    // Keep decode_i8's multiply, then add for the affine offset.
    let mn = if H == 2 || H == 4 {
        let bias = _mm256_cvtph_ps(_mm512_extracti32x4_epi32::<1>(h1));
        _mm256_add_ps(bias, _mm256_mul_ps(_mm256_set1_ps(if H == 2 { 8.0 } else { 16.0 }), scale))
    } else {
        _mm256_setzero_ps()
    };
    // Each Q5 block contributes a bit mask with one bit per code.
    let mut high = [0u64; 4];
    _mm256_storeu_si256(high.as_mut_ptr().cast(), _mm512_extracti64x4_epi64::<1>(h1));
    let mut w = [_mm512_setzero_si512(); 4];
    for i in 0..4 {
        let v = _mm512_mask_srli_epi16::<4>(pairs[i], 0xff00ff00, pairs[i]);
        let low = _mm512_and_si512(v, _mm512_set1_epi8(15));
        w[i] = if IQ {
            let t = _mm_xor_si128(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr().cast()), _mm_set1_epi8(-128));
            _mm512_shuffle_epi8(_mm512_broadcast_i32x4(t), low)
        } else if H >= 3 {
            _mm512_or_si512(low, _mm512_maskz_mov_epi8(high[i], _mm512_set1_epi8(16)))
        } else {
            low
        };
    }
    (w, scale, mn)
}

/// Center the affine bias for products with rounded activations.
/// Float GEMM uses the original unsigned codes and unadjusted bias.
#[inline(always)]
unsafe fn b32_tile(kind: GgmlType, p: *const u8) -> ([__m512i; 4], __m256, __m256) {
    use GgmlType::*;
    match kind {
        Q4_0 => b32_block::<1, false>(p),
        Q4_1 => b32_block::<2, false>(p),
        Q5_0 => b32_block::<3, false>(p),
        Q5_1 => b32_block::<4, false>(p),
        IQ4_NL => b32_block::<1, true>(p),
        _ => unreachable!(),
    }
}

/// Eight Q8_0 blocks in 136 half-words. In vector j the scales are at
/// positions 2j and 2j + 17. Merge those eight disjoint lanes before
/// narrowing to the low 128 bits. Extract each pair of weight blocks
/// from two adjacent vectors, skipping the two scale words.
///
/// # Safety
/// AVX-512F and BW, AVX2 and F16C. The input covers all eight blocks.
#[inline(always)]
unsafe fn q8_block(p: *const u8) -> ([__m512i; 4], __m256) {
    let v = [
        _mm512_loadu_si512(p.cast()),
        _mm512_loadu_si512(p.add(64).cast()),
        _mm512_loadu_si512(p.add(128).cast()),
        _mm512_loadu_si512(p.add(192).cast()),
        _mm512_castsi128_si512(_mm_loadu_si128(p.add(256).cast())),
    ];
    let mut scales = v[0];
    for j in 1..4 {
        scales = _mm512_mask_blend_epi16(0x2_0001 << (2 * j), scales, v[j]);
    }
    let idx = _mm512_castsi128_si512(_mm_setr_epi16(0, 17, 2, 19, 4, 21, 6, 23));
    let s = _mm256_cvtph_ps(_mm512_castsi512_si128(_mm512_permutexvar_epi16(idx, scales)));
    let indices: [u16; 32] = std::array::from_fn(|i| (i + 1 + i / 16) as u16);
    let ix = _mm512_loadu_si512(indices.as_ptr().cast());
    let mut w = [_mm512_setzero_si512(); 4];
    for j in 0..4 {
        // j = 3 ends at word 39, the final word of the 16-byte tail.
        let sh = _mm512_add_epi16(ix, _mm512_set1_epi16((2 * j) as i16));
        let x = _mm512_permutex2var_epi16(v[j], sh, v[j + 1]);
        w[j] = _mm512_xor_si512(x, _mm512_set1_epi8(-128));
    }
    (w, s)
}

/// Eight blocks of B bytes. The integer bias distinguishes Q4_0
/// and IQ4_NL, which both use 18 bytes. Return the packed words,
/// scales, and any affine offsets for Q4_1 and Q5_1.
#[inline(always)]
unsafe fn columns_b32<const TC: usize, const B: usize, const BIAS: usize>(p: *const u8) -> ([__m512i; 4], __m256, __m256) {
    let (w, s) = if B == 17 {
        mx_block(p, -128)
    } else if B == 34 {
        q8_block(p)
    } else {
        let (w, s, mn) = match (B, BIAS) {
            (18, 8) => b32_block::<1, false>(p),
            (18, 128) => b32_block::<1, true>(p),
            (20, 8) => b32_block::<2, false>(p),
            (22, 16) => b32_block::<3, false>(p),
            (24, 16) => b32_block::<4, false>(p),
            _ => unreachable!(),
        };
        return (weight_words::<TC>(w), s, mn);
    };
    (weight_words::<TC>(w), s, _mm256_setzero_ps())
}

/// For Q4_1 and Q5_1, add the affine corrections to the sum
/// of both half-block products, in dot_row's order.
#[inline(always)]
unsafe fn add_b32_offsets(sum: __m512, offsets: __m512, x: &Act, at: usize) -> __m512 {
    let h = _mm512_loadu_ps(x.h.add(at / 16));
    let u = _mm512_mul_ps(offsets, h);
    _mm512_add_ps(_mm512_add_ps(sum, u), _mm512_permute_ps::<0xb1>(u))
}

/// Accumulate two rows, one group of eight blocks each. The mask
/// keeps both half-block lanes for each block to be added.
#[inline(always)]
unsafe fn b32_pair<const TC: usize, const B: usize, const BIAS: usize>(
    [a, b]: [*const u8; 2],
    x: &Act,
    packed: &[[__m512i; 4]],
    at: usize,
    mask: u16,
    acc: &mut [__m256; 2],
) {
    let (wa, sa, ma) = columns_b32::<TC, B, BIAS>(a);
    let (wb, scale_b, mb) = columns_b32::<TC, B, BIAS>(b);
    let weights = [wa, wb];
    let scales = [per16(sa), per16(scale_b)];
    let mut p = pair_terms_at::<TC, BIAS>(x, packed, x.n_in.div_ceil(QK_K), at, weights, scales);
    // Lane 2b holds block b's sum of the two scaled products.
    for row in &mut p {
        for v in row {
            *v = _mm512_add_ps(*v, _mm512_permute_ps::<0xb1>(*v));
        }
    }
    if B == 20 || B == 24 {
        let offsets = [per16(ma), per16(mb)];
        for (k, row) in p.iter_mut().enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                *v = add_b32_offsets(*v, offsets[k], x, c * x.n_in + at);
            }
        }
    }
    for v in p.as_flattened_mut() {
        *v = _mm512_maskz_mov_ps(mask, *v);
    }
    add_block_pair(&p, acc);
}

/// For a single group of eight Q8_0 blocks, treat four adjacent rows
/// as columns of the ordered sum, reusing the same input.
///
/// # Safety
/// As [`rows_b32`] for one input and plain 256-wide Q8_0 rows.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma,f16c")]
unsafe fn rows_q8_group(m: &GgufMatrix, x: &Act, y: *mut f32, r0: usize, r1: usize) {
    const BYTES: usize = 8 * 34;
    let groups = m.data[r0 * BYTES..r1 * BYTES].as_chunks::<{ 4 * BYTES }>().0;
    for (i, rows) in groups.iter().enumerate() {
        let future = groups.get(i + PF_ROWS).map(|g| g.as_ptr());
        prefetch_step(future, 0, 4 * BYTES);
        let terms: [__m512; 4] = std::array::from_fn(|j| b32_vector::<34, 128>(rows.as_ptr().add(j * BYTES), x, 0));
        let mut acc = _mm256_setzero_ps();
        add_blocks_by_column(&terms, &mut acc);
        _mm_storeu_ps(y.add(r0 + 4 * i), _mm256_castps256_ps128(acc));
    }
    let start = r0 + 4 * groups.len();
    if start < r1 {
        rows_b32::<1, 34, 128>(m, x, y, 0, start, r1, &[]);
    }
}

/// Decode 256 weights at a time. For one token keep the reads
/// sequential. Otherwise pack each activation once and reuse it for
/// both rows, accumulating each token's blocks in order.
///
/// # Safety
/// As [`rows`] for plain rows of at least 256 values with a scale per 32.
/// B and BIAS must match the format. The CPU also has AVX-512 BW and VNNI.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma,f16c")]
unsafe fn rows_b32<const TC: usize, const B: usize, const BIAS: usize>(
    m: &GgufMatrix,
    x: &Act,
    y: *mut f32,
    ys: usize,
    r0: usize,
    r1: usize,
    packed: &[[__m512i; 4]],
) {
    debug_assert_eq!(m.kind.type_size(), B);
    let bytes = 8 * B;
    let n = m.n_in;
    // Read the last eight blocks together for a partial group too,
    // ignoring the blocks it shares with the preceding full group.
    // E.g. a 1152-wide Gemma 3 projection uses blocks 32..36 of the
    // final load (28..36), with no padding or cross-row reads.
    let tail = n % QK_K;
    let ahead = stream_ahead(m);
    if TC >= 2 {
        let ahead = 2 * ahead;
        let mut r = r0;
        while r < r1 {
            let rr = (r1 - r).min(2);
            let mut acc = [_mm256_setzero_ps(); 2];
            let a = m.row(r).chunks_exact(bytes);
            let b = m.row(r + rr - 1).chunks_exact(bytes);
            let future = (r + ahead < r1).then(|| m.row(r + ahead).as_ptr());
            let future_b = (r + ahead + 1 < r1).then(|| m.row(r + ahead + 1).as_ptr());
            for (sb, (a, b)) in a.zip(b).enumerate() {
                prefetch_step(future, sb, bytes);
                prefetch_step(future_b, sb, bytes);
                b32_pair::<TC, B, BIAS>([a.as_ptr(), b.as_ptr()], x, packed, sb * QK_K, u16::MAX, &mut acc);
            }
            if tail != 0 {
                let last = |i| m.row(i).as_ptr().add((n - QK_K) / QBLOCK * B);
                let mask = u16::MAX << ((QK_K - tail) / 16);
                b32_pair::<TC, B, BIAS>([last(r), last(r + rr - 1)], x, packed, n - QK_K, mask, &mut acc);
            }
            store_pair::<TC>(acc, y, ys, r, rr);
            r += rr;
        }
        return;
    }
    for r in r0..r1 {
        let future = (r + ahead < r1).then(|| m.row(r + ahead).as_ptr());
        let mut acc = 0f32;
        for (sb, b) in m.row(r).chunks_exact(bytes).enumerate() {
            prefetch_step(future, sb, bytes);
            let terms = b32_terms::<B, BIAS>(b.as_ptr(), x, sb * QK_K);
            for pair in terms.as_chunks::<2>().0 {
                acc += pair[0];
            }
        }
        if tail != 0 {
            let at = n - QK_K;
            let terms = b32_terms::<B, BIAS>(m.row(r).as_ptr().add(at / QBLOCK * B), x, at);
            for pair in &terms.as_chunks::<2>().0[(QK_K - tail) / QBLOCK..] {
                acc += pair[0];
            }
        }
        *y.add(r) = acc;
    }
}

/// Eight block sums against a single input, in even lanes.
#[inline(always)]
unsafe fn b32_vector<const B: usize, const BIAS: usize>(b: *const u8, x: &Act, at: usize) -> __m512 {
    let (w, s, mn) = columns_b32::<1, B, BIAS>(b);
    let off = _mm512_loadu_si512(x.n32h.add(at / 16).cast());
    let bias = dot_bias::<BIAS>(off);
    let sum = _mm512_add_epi32(dot_16x16(w, x.q.add(at)), bias);
    let xs = _mm256_mul_ps(s, _mm256_loadu_ps(x.s.add(at / 32)));
    let v = _mm512_mul_ps(per16(xs), _mm512_cvtepi32_ps(sum));
    let mut t = _mm512_add_ps(v, _mm512_permute_ps::<0xb1>(v));
    if B == 20 || B == 24 {
        t = add_b32_offsets(t, per16(mn), x, at);
    }
    t
}

#[inline(always)]
unsafe fn b32_terms<const B: usize, const BIAS: usize>(b: *const u8, x: &Act, at: usize) -> [f32; 16] {
    let t = b32_vector::<B, BIAS>(b, x, at);
    let mut terms = [0f32; 16];
    _mm512_storeu_ps(terms.as_mut_ptr(), t);
    terms
}

/// `acc[c] += t[c][0]`, then `+= t[c][2]`, ..., `+= t[c][14]` for each column `c` (up to 8; lane
/// `2b` of `t[c]` is block `b`'s sum), the eight additions of [`rows_b32`]'s scalar loop in its
/// order, the columns in the lanes of one register: the blocks' sums of each pair of columns are
/// interleaved (the odd column's lane `2b` moved to `2b + 1`), then transposed by 64-bit pairs.
#[inline(always)]
unsafe fn add_blocks_by_column<const TC: usize>(t: &[__m512; TC], acc: &mut __m256) {
    let col = |c: usize| if c < TC { t[c] } else { _mm512_setzero_ps() };
    // Lanes (2b, 2b + 1): block b of columns (2k, 2k + 1).
    let b: [__m512i; 4] =
        std::array::from_fn(|k| _mm512_castps_si512(_mm512_mask_permute_ps::<0b10_11_00_01>(col(2 * k), 0xAAAA, col(2 * k + 1))));
    // 128-bit lane j of `lo01`: block 2j of columns 0-3 with `lo23`'s of columns 4-7; `hi*`: 2j + 1.
    let (lo01, hi01) = (_mm512_unpacklo_epi64(b[0], b[1]), _mm512_unpackhi_epi64(b[0], b[1]));
    // Four columns fill one 128-bit lane. Skip the empty second
    // half and add each pair of blocks directly.
    if TC == 4 {
        *acc = add_quad([_mm512_castsi512_ps(lo01), _mm512_castsi512_ps(hi01)], *acc);
        return;
    }
    let (lo23, hi23) = (_mm512_unpacklo_epi64(b[2], b[3]), _mm512_unpackhi_epi64(b[2], b[3]));
    let (i0, i1) = (
        _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11),
        _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15),
    );
    // Blocks (0, 2), (1, 3), (4, 6), (5, 7) in the halves of each.
    let q = [
        _mm512_permutex2var_epi64(lo01, i0, lo23),
        _mm512_permutex2var_epi64(hi01, i0, hi23),
        _mm512_permutex2var_epi64(lo01, i1, lo23),
        _mm512_permutex2var_epi64(hi01, i1, hi23),
    ];
    // (The upper halves by AVX-512 F's 64-bit extract: this function has no DQ.)
    let half = |v: __m512i, hi: bool| {
        _mm256_castsi256_ps(if hi {
            _mm512_extracti64x4_epi64::<1>(v)
        } else {
            _mm512_castsi512_si256(v)
        })
    };
    for h in [0, 2] {
        for hi in [false, true] {
            *acc = _mm256_add_ps(*acc, half(q[h], hi));
            *acc = _mm256_add_ps(*acc, half(q[h + 1], hi));
        }
    }
}

/// Accumulate both rows together when they fit in eight columns.
#[inline(always)]
unsafe fn add_block_pair<const TC: usize>(p: &[[__m512; TC]; 2], acc: &mut [__m256; 2]) {
    match TC {
        2 => add_blocks_by_column::<4>(p.as_flattened().try_into().unwrap(), &mut acc[0]),
        3 => add_blocks_by_column::<6>(p.as_flattened().try_into().unwrap(), &mut acc[0]),
        4 => add_blocks_by_column::<8>(p.as_flattened().try_into().unwrap(), &mut acc[0]),
        _ => {
            for k in 0..2 {
                add_blocks_by_column(&p[k], &mut acc[k])
            }
        }
    }
}

/// Four groups of 64, each pair read from a single two-bit plane.
/// Q3_K uses the same low bits as Q2_K.
#[inline(always)]
unsafe fn q2_codes(p: *const u8, columns: bool) -> [__m512i; 4] {
    if columns {
        // Group g reads word j from one of two halves and one of two
        // groups in each half. Bits 1 and 2 of g pick the bit plane.
        let base = _mm512_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4, 8, 12, 8, 12, 8, 12, 8, 12);
        let shifts = _mm512_setr_epi32(0, 0, 2, 2, 4, 4, 6, 6, 0, 0, 2, 2, 4, 4, 6, 6);
        let v = _mm512_loadu_si512(p.cast());
        let mut w = [_mm512_setzero_si512(); 4];
        for (j, x) in w.iter_mut().enumerate() {
            let ix = _mm512_add_epi32(base, _mm512_set1_epi32(j as i32));
            let codes = _mm512_permutexvar_epi32(ix, v);
            *x = _mm512_and_si512(_mm512_srlv_epi32(codes, shifts), _mm512_set1_epi8(3));
        }
        return w;
    }
    let mut w = [_mm512_setzero_si512(); 4];
    for i in 0..2 {
        let v = _mm512_broadcast_i64x4(_mm256_loadu_si256(p.add(i * 32).cast()));
        let v = _mm512_mask_srli_epi16::<2>(v, 0xffff_0000, v);
        w[2 * i] = _mm512_and_si512(v, _mm512_set1_epi8(3));
        w[2 * i + 1] = _mm512_and_si512(_mm512_srli_epi16::<4>(v), _mm512_set1_epi8(3));
    }
    w
}

/// Q2_K uses 16 scales per super-block, each with its own offset.
/// Return the unsigned codes, their scales and the amount to subtract.
#[inline(always)]
unsafe fn q2_block(b: &[u8; 84], columns: bool) -> ([__m512i; 4], __m512, __m512) {
    let p = b.as_ptr();
    let c = _mm512_cvtepu8_epi32(_mm_loadu_si128(p.cast()));
    let sc = _mm512_cvtepi32_ps(_mm512_and_si512(c, _mm512_set1_epi32(15)));
    let mn = _mm512_cvtepi32_ps(_mm512_srli_epi32::<4>(c));
    // Convert both adjacent half-precision factors together. Loading
    // them separately can tie the second load to the product sum.
    let d = _mm_cvtph_ps(_mm_cvtsi32_si128(u32at(b, 80) as i32));
    let s = _mm512_mul_ps(_mm512_broadcastss_ps(d), sc);
    let m = _mm512_mul_ps(_mm512_broadcastss_ps(_mm_shuffle_ps::<0x55>(d, d)), mn);
    (q2_codes(p.add(16), columns), s, m)
}

/// Q2_K has 32 dependent additions per super-block, 16 products
/// then 16 offsets. Preserve that order with one token per lane for
/// a row pair, or with eight adjacent blocks for a single token.
///
/// # Safety
/// As `rows` for plain Q2_K rows. The CPU has AVX-512 BW and VNNI.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma,f16c")]
unsafe fn rows_q2<const TC: usize>(m: &GgufMatrix, x: &Act, y: *mut f32, ys: usize, r0: usize, r1: usize, packed: &[[__m512i; 4]]) {
    let n = m.n_in;
    let ahead = stream_ahead(m);
    if TC >= 2 {
        // Advance both streams the same number of iterations ahead.
        let ahead = 2 * ahead;
        let mut r = r0;
        while r < r1 {
            let rr = (r1 - r).min(2);
            let mut acc = [_mm256_setzero_ps(); 2];
            let ra = m.row(r).as_chunks::<84>().0;
            let rb = m.row(r + rr - 1).as_chunks::<84>().0;
            let future = (r + ahead < r1).then(|| m.row(r + ahead).as_ptr());
            let future_b = (r + ahead + 1 < r1).then(|| m.row(r + ahead + 1).as_ptr());
            for (sb, (a, b)) in ra.iter().zip(rb).enumerate() {
                prefetch_step(future, sb, 84);
                prefetch_step(future_b, sb, 84);
                let (wa, sa, ma) = q2_block(a, true);
                let (wb, scale_b, mb) = q2_block(b, true);
                let p = pair_terms::<TC, 2>(x, packed, n, sb, [wa, wb], [sa, scale_b]);
                let mut sums = sum_pair(&p, [_mm256_setzero_ps(); 2]);

                // Finish the same lanes with their sixteen offsets.
                let mn = [
                    _mm512_sub_ps(_mm512_add_ps(sa, sa), ma),
                    _mm512_sub_ps(_mm512_add_ps(scale_b, scale_b), mb),
                ];
                let mut offsets = [[_mm512_setzero_ps(); TC]; 2];
                for c in 0..TC {
                    let h = _mm512_loadu_ps(x.h.add((c * n + sb * QK_K) / 16));
                    for k in 0..2 {
                        offsets[k][c] = _mm512_mul_ps(mn[k], h);
                    }
                }
                sums = sum_pair(&offsets, sums);
                for k in 0..2 {
                    acc[k] = _mm256_add_ps(acc[k], sums[k]);
                }
            }
            store_pair::<TC>(acc, y, ys, r, rr);
            r += rr;
        }
        return;
    }

    // One token streams single rows. Sum up to eight blocks together.
    let mut products = [_mm512_setzero_ps(); 8];
    let mut offsets = [_mm512_setzero_ps(); 8];
    for r in r0..r1 {
        let future = (r + ahead < r1).then(|| m.row(r + ahead).as_ptr());
        let mut acc = 0f32;
        for (sb, b) in m.row(r).as_chunks::<84>().0.iter().enumerate() {
            prefetch_step(future, sb, 84);
            let (w, s, min) = q2_block(b, false);
            let mn = _mm512_sub_ps(_mm512_add_ps(s, s), min);
            let at = sb * QK_K;
            let off = _mm512_loadu_si512(x.n32h.add(at / 16).cast());
            let sum = group_dot::<1>(w, x, packed, at, dot_bias::<2>(off));
            let xs = per16(_mm256_loadu_ps(x.s.add(at / 32)));
            let j = sb % 8;
            products[j] = _mm512_mul_ps(_mm512_mul_ps(s, xs), _mm512_cvtepi32_ps(sum));
            offsets[j] = _mm512_mul_ps(mn, _mm512_loadu_ps(x.h.add(at / 16)));
            if j == 7 || sb + 1 == n / QK_K {
                let s = sum_groups_by_column(&products, _mm256_setzero_ps());
                let v = sum_groups_by_column(&offsets, s);
                let mut sums = [0f32; 8];
                _mm256_storeu_ps(sums.as_mut_ptr(), v);
                for term in &sums[..=j] {
                    acc += term;
                }
            }
        }
        *y.add(r) = acc;
    }
}

/// Q3_K stores a low two-bit plane per 32 values and the high bits
/// across eight such groups. Keep the codes unsigned (four added).
#[inline(always)]
unsafe fn q3_block(b: &[u8; 110], columns: bool) -> ([__m512i; 4], __m512) {
    let p = b.as_ptr();
    // q3k_scales: eight low nibbles, eight high nibbles, the upper two
    // bits of all 16 scales in a separate word.
    let v = _mm_loadl_epi64(p.add(96).cast());
    let lo = _mm_and_si128(_mm_unpacklo_epi64(v, _mm_srli_epi16::<4>(v)), _mm_set1_epi8(15));
    let hi = _mm_srlv_epi32(_mm_set1_epi32(u32at(b, 104) as i32), _mm_setr_epi32(0, 2, 4, 6));
    let hi = _mm_and_si128(_mm_slli_epi32::<4>(hi), _mm_set1_epi8(0x30));
    let sc = _mm_sub_epi8(_mm_or_si128(lo, hi), _mm_set1_epi8(32));
    let scales = _mm512_mul_ps(_mm512_set1_ps(f16at(b, 108)), _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(sc)));

    if columns {
        // Bit g / 2 of each byte is group g's high bit. Rotate it
        // to bit 2 before joining it with the two low bits.
        let base = _mm512_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4);
        let shifts = _mm512_setr_epi32(30, 30, 31, 31, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5);
        let v = _mm512_castsi256_si512(_mm256_loadu_si256(p.cast()));
        let mut w = q2_codes(p.add(32), true);
        for (j, x) in w.iter_mut().enumerate() {
            let ix = _mm512_add_epi32(base, _mm512_set1_epi32(j as i32));
            let high = _mm512_rorv_epi32(_mm512_permutexvar_epi32(ix, v), shifts);
            *x = _mm512_or_si512(*x, _mm512_and_si512(high, _mm512_set1_epi8(4)));
        }
        return (w, scales);
    }

    // One copy of the high bits per half, the upper copy shifted
    // one bit so each pair of groups needs the same shift.
    let h = _mm512_broadcast_i64x4(_mm256_loadu_si256(p.cast()));
    let h = _mm512_mask_srli_epi16::<1>(h, 0xffff_0000, h);
    let high = [_mm512_slli_epi16::<2>(h), h, _mm512_srli_epi16::<2>(h), _mm512_srli_epi16::<4>(h)];
    let mut w = q2_codes(p.add(32), false);
    for i in 0..4 {
        w[i] = _mm512_or_si512(w[i], _mm512_and_si512(high[i], _mm512_set1_epi8(4)));
    }
    (w, scales)
}

/// IQ4_XS stores a non-linear nibble per value and a signed six-bit
/// scale per group of 32. Add 128 in the lookup table for VNNI.
#[inline(always)]
unsafe fn iq4xs_block<const TC: usize>(b: &[u8; 136]) -> ([__m512i; 4], __m512) {
    let v = _mm_cvtsi32_si128(u32at(b, 4) as i32);
    let lo = _mm_and_si128(_mm_unpacklo_epi8(v, _mm_srli_epi16::<4>(v)), _mm_set1_epi8(15));
    let hi = _mm256_srlv_epi32(
        _mm256_set1_epi32(super::u16at(b, 2) as i32),
        _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14),
    );
    let hi = _mm256_and_si256(_mm256_slli_epi32::<4>(hi), _mm256_set1_epi32(0x30));
    let sc = _mm256_sub_epi32(_mm256_or_si256(_mm256_cvtepu8_epi32(lo), hi), _mm256_set1_epi32(32));
    let scales = per16(_mm256_mul_ps(_mm256_set1_ps(f16at(b, 0)), _mm256_cvtepi32_ps(sc)));

    let table = _mm_xor_si128(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr().cast()), _mm_set1_epi8(-128));
    let lut = _mm512_broadcast_i32x4(table);
    if TC > 1 {
        // Each word supplies the same four positions to adjacent
        // groups of 16, low nibbles first and high nibbles second.
        let base = _mm512_setr_epi32(0, 0, 4, 4, 8, 8, 12, 12, 16, 16, 20, 20, 24, 24, 28, 28);
        let lo = _mm512_loadu_si512(b.as_ptr().add(8).cast());
        let hi = _mm512_loadu_si512(b.as_ptr().add(72).cast());
        let mut w = [_mm512_setzero_si512(); 4];
        for (j, x) in w.iter_mut().enumerate() {
            let ix = _mm512_add_epi32(base, _mm512_set1_epi32(j as i32));
            let codes = _mm512_permutex2var_epi32(lo, ix, hi);
            let c = _mm512_mask_srli_epi32::<4>(codes, 0xaaaa, codes);
            *x = _mm512_shuffle_epi8(lut, _mm512_and_si512(c, _mm512_set1_epi8(15)));
        }
        return (w, scales);
    }
    let mut w = [_mm512_setzero_si512(); 4];
    for (i, v) in w.iter_mut().enumerate() {
        let packed = _mm256_loadu_si256(b.as_ptr().add(8 + i * 32).cast());
        *v = map_nibbles::<false>(packed, lut);
    }
    (weight_words::<TC>(w), scales)
}

/// Q6_K stores 16 signed 6-bit weights per scale. Keep them unsigned
/// (32 added) for VNNI.
#[inline(always)]
unsafe fn q6_block(b: &[u8; 210], columns: bool) -> ([__m512i; 4], __m512) {
    let m4 = _mm512_set1_epi8(15);
    let m2 = _mm512_set1_epi8(48);
    let p = b.as_ptr();
    let d = _mm512_set1_ps(f16at(b, 208));
    let sc = _mm512_cvtepi8_epi32(_mm_loadu_si128(p.add(192).cast()));
    let s = _mm512_mul_ps(d, _mm512_cvtepi32_ps(sc));
    // Each half of 128 weights is 64 low nibbles, then 64 high
    // nibbles. The top two bits are packed by groups of 32.
    let mut w = [_mm512_setzero_si512(); 4];
    for i in 0..2 {
        let ql = _mm512_loadu_si512(p.add(i * 64).cast());
        let h = _mm512_broadcast_i64x4(_mm256_loadu_si256(p.add(128 + i * 32).cast()));
        let qh = _mm512_mask_srli_epi16::<2>(h, 0xffff_0000, h);
        w[2 * i] = _mm512_or_si512(_mm512_and_si512(ql, m4), _mm512_and_si512(_mm512_slli_epi16::<4>(qh), m2));
        w[2 * i + 1] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(ql), m4), _mm512_and_si512(qh, m2));
    }

    (if columns { transpose_words(w) } else { w }, s)
}

/// Convert each activation sum, already scaled by -32, into the
/// integer correction for weights stored with a positive bias.
#[inline(always)]
unsafe fn dot_bias<const BIAS: usize>(sum: __m512i) -> __m512i {
    match BIAS {
        2 => _mm512_srai_epi32::<4>(sum),
        4 => _mm512_srai_epi32::<3>(sum),
        8 => _mm512_srai_epi32::<2>(sum),
        16 => _mm512_srai_epi32::<1>(sum),
        32 => sum,
        64 => _mm512_slli_epi32::<1>(sum),
        128 => _mm512_slli_epi32::<2>(sum),
        _ => unreachable!(),
    }
}

/// Keep both unpack operations inside the VNNI loop. A closure
/// passed from the AVX2 caller may compile without AVX-512 and
/// exchange all the vectors through memory twice per block.
#[inline(always)]
unsafe fn scaled_block<const TC: usize, const B: usize>(b: &[u8; B]) -> ([__m512i; 4], __m512) {
    match B {
        110 => q3_block(b.as_slice().try_into().unwrap(), TC > 1),
        210 => q6_block(b.as_slice().try_into().unwrap(), TC > 1),
        136 => iq4xs_block::<TC>(b.as_slice().try_into().unwrap()),
        _ => unreachable!(),
    }
}

/// One scale per 16 weights, no offsets. Convert the activations'
/// precomputed -32 times each group sum into the correction for BIAS.
/// The floating-point products and additions follow `dot_row`'s order.
///
/// # Safety
/// As `rows` for plain rows of whole B-byte super-blocks, 256 values
/// each. The CPU also has AVX-512 BW and VNNI.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma,f16c")]
unsafe fn rows_scaled<const TC: usize, const B: usize, const BIAS: usize>(
    m: &GgufMatrix,
    x: &Act,
    y: *mut f32,
    ys: usize,
    rows: std::ops::Range<usize>,
    packed: &[[__m512i; 4]],
) {
    debug_assert_eq!(m.kind.type_size(), B);
    let n = m.n_in;
    let ahead = stream_ahead(m);
    let r1 = rows.end;
    if TC >= 2 {
        // Pair adjacent rows for multi-token passes. Prefetch every
        // line of both streams, including Q6_K's 210-byte blocks.
        // Advance both streams the same number of iterations ahead.
        let ahead = 2 * ahead;
        let mut r = rows.start;
        while r < r1 {
            let rr = (r1 - r).min(2);
            let future = (r + ahead < r1).then(|| m.row(r + ahead).as_ptr());
            let future_b = (r + ahead + 1 < r1).then(|| m.row(r + ahead + 1).as_ptr());
            let mut accv = [_mm256_setzero_ps(); 2];
            let a = m.row(r).as_chunks::<B>().0;
            let b = m.row(r + rr - 1).as_chunks::<B>().0;
            for (sb, (a, b)) in a.iter().zip(b).enumerate() {
                prefetch_step(future, sb, B);
                prefetch_step(future_b, sb, B);
                let (wa, sa) = scaled_block::<TC, B>(a);
                let (wb, scale_b) = scaled_block::<TC, B>(b);
                pair_products::<TC, BIAS>(x, packed, n, sb, [wa, wb], [sa, scale_b], &mut accv);
            }
            store_pair::<TC>(accv, y, ys, r, rr);
            r += rr;
        }
        return;
    }
    // Stream both halves in order. If the first half is one row
    // longer, use the unpaired row in both lanes and store it once.
    let half = rows.len().div_ceil(2);
    let mut fold = PairFolds::new();
    for r in rows.start..rows.start + half {
        let second = if r + half < r1 { r + half } else { r };
        let future = (r + ahead < rows.start + half).then(|| m.row(r + ahead).as_ptr());
        let future_b = (r + half + ahead < r1).then(|| m.row(r + half + ahead).as_ptr());
        let (mut left, mut right) = (0f32, 0f32);
        let a = m.row(r).as_chunks::<B>().0;
        let b = m.row(second).as_chunks::<B>().0;
        for (sb, (a, b)) in a.iter().zip(b).enumerate() {
            prefetch_step(future, sb, B);
            prefetch_step(future_b, sb, B);
            let at = sb * QK_K;
            let off = _mm512_loadu_si512(x.n32h.add(at / 16).cast());
            let bias = dot_bias::<BIAS>(off);
            let xs = per16(_mm256_loadu_ps(x.s.add(at / 32)));
            for (k, b) in [a, b].into_iter().enumerate() {
                let (w, s) = scaled_block::<1, B>(b);
                let sum = group_dot::<1>(w, x, packed, at, bias);
                let p = _mm512_mul_ps(_mm512_mul_ps(s, xs), _mm512_cvtepi32_ps(sum));
                fold.put(k, p);
            }
            fold.advance(&mut left, &mut right, sb + 1 == n / QK_K);
        }
        *y.add(r) = left;
        if second != r {
            *y.add(second) = right;
        }
    }
}

/// Whether IQ3_XXS and IQ3_S rows take [`rows_iq3`] (`OXINFER_IQ3=0`: the AVX2 kernels, to
/// compare; the same bits).
fn iq3_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| is_x86_feature_detected!("avx512vbmi") && std::env::var("OXINFER_IQ3").map_or(true, |v| v != "0"))
}

/// Each IQ3 grid entry has four magnitudes from a set of eight.
/// Encode the first pair in one byte and the second pair in another.
fn iq3_planes(s: bool) -> &'static [[u8; 512]; 2] {
    static P: std::sync::OnceLock<[[[u8; 512]; 2]; 2]> = std::sync::OnceLock::new();
    &P.get_or_init(|| {
        std::array::from_fn(|t| {
            let grid: &[u32] = if t == 1 { &IQ3S_GRID } else { &IQ3XXS_GRID };
            let mut planes = [[0u8; 512]; 2];
            let shift = if t == 1 { 1 } else { 3 };
            for (i, &entry) in grid.iter().enumerate() {
                for (j, v) in entry.to_le_bytes().into_iter().enumerate() {
                    let code = v >> shift;
                    debug_assert_eq!(IQ3_VALUES[t][code as usize], v);
                    planes[j / 2][i] |= code << (4 * (j % 2));
                }
            }
            planes
        })
    })[s as usize]
}

const IQ3_VALUES: [[u8; 8]; 2] = [[4, 12, 20, 28, 36, 44, 52, 62], [1, 3, 5, 7, 9, 11, 13, 15]];

/// Each 32-bit lane takes both code bytes of a single entry.
/// Select consecutive entries to unpack or every fourth entry
/// for the packed dot product (the same layout as [`transpose_words`]).
const IQ3_ORDER: [[[u8; 64]; 4]; 2] = {
    let mut order = [[[0u8; 64]; 4]; 2];
    let mut j = 0;
    while j < 4 {
        let mut l = 0;
        while l < 16 {
            order[0][j][4 * l] = (16 * j + l) as u8;
            order[0][j][4 * l + 1] = (16 * j + l + 64) as u8;
            order[1][j][4 * l] = (4 * l + j) as u8;
            order[1][j][4 * l + 1] = (4 * l + j + 64) as u8;
            l += 1;
        }
        j += 1;
    }
    order
};

/// The 256 weights of the IQ3_XXS (`xxs`) or IQ3_S super-block `b`
/// plus `off`, and the scales per 32. Negate by subtracting the biased
/// magnitude from twice the offset, including when unpacking at zero.
#[inline(always)]
unsafe fn iq3_block<const PACKED: bool>(xxs: bool, b: &[u8], planes: &[[u8; 512]; 2], off: __m512i) -> ([__m512i; 4], __m256) {
    let p = b.as_ptr();
    let d = _mm256_set1_ps(f16at(b, 0));
    // The scales per sub-block (as `unpack`: the same f32 operations) and the signs.
    let (sc, signs) = if xxs {
        // Fold the exact factor of 0.5 into the scale before multiplying
        // by d. The signs of each 7-bit field `l` of `aux`:
        // `l` and its parity in bit 7 (`KSIGNS_IQ2XS`).
        let aux = _mm256_loadu_si256(p.add(66).cast());
        let k = _mm256_cvtepi32_ps(_mm256_srli_epi32::<28>(aux));
        let sc = _mm256_mul_ps(d, _mm256_fmadd_ps(k, _mm256_set1_ps(0.5), _mm256_set1_ps(0.25)));
        let mut sg = [0u64; 4];
        _mm256_storeu_si256(sg.as_mut_ptr().cast(), ksigns8(aux));
        (sc, sg)
    } else {
        // `d * (1 + 2 * nibble)`: sub-block i's nibble at bit 4i of bytes 106..110.
        let w = _mm256_set1_epi32(u32at(b, 106) as i32);
        let nib = _mm256_and_si256(
            _mm256_srlv_epi32(w, _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)),
            _mm256_set1_epi32(15),
        );
        let k = _mm256_fmadd_ps(_mm256_cvtepi32_ps(nib), _mm256_set1_ps(2.0), _mm256_set1_ps(1.0));
        let mut sg = [0u64; 4];
        std::ptr::copy_nonoverlapping(p.add(74), sg.as_mut_ptr().cast::<u8>(), 32);
        (_mm256_mul_ps(d, k), sg)
    };
    // The low seven bits of each index select an entry within
    // a pair of registers. Bits 7 and 8 pick the pair.
    let idx = _mm512_loadu_si512(p.add(2).cast());
    let b8 = if xxs { 0 } else { p.add(66).cast::<u64>().read_unaligned() };
    let hm = [_mm512_movepi8_mask(idx), b8, 0, 0];
    let mut z = [_mm512_setzero_si512(); 2];
    for j in 0..2 {
        z[j] = if xxs {
            grid_plane::<2>(planes[j].as_ptr(), idx, &hm)
        } else {
            grid_plane::<4>(planes[j].as_ptr(), idx, &hm)
        };
    }
    let magnitudes = IQ3_VALUES[usize::from(!xxs)];
    let lut = _mm512_add_epi8(off, _mm512_set1_epi64(i64::from_le_bytes(magnitudes)));
    let ctrl = _mm512_set1_epi64(0x2c28_2420_0c08_0400);
    let neg = _mm512_castsi256_si512(_mm256_loadu_si256(signs.as_ptr().cast()));
    let mut w = [_mm512_setzero_si512(); 4];
    for j in 0..4 {
        let sel = _mm512_loadu_si512(IQ3_ORDER[PACKED as usize][j].as_ptr().cast());
        let fields = _mm512_multishift_epi64_epi8(ctrl, _mm512_permutex2var_epi8(z[0], sel, z[1]));
        let t = _mm512_permutexvar_epi8(fields, lut);
        let mask = if PACKED {
            let sel = _mm512_loadu_si512(GRID_IDX.words[0][j / 2].as_ptr().cast());
            word_signs(sel, neg, j)
        } else {
            signs[j]
        };
        w[j] = _mm512_mask_sub_epi8(t, mask, _mm512_add_epi8(off, off), t);
    }
    (w, sc)
}

/// Packed IQ2 and IQ3 words use the same sign layout. One byte
/// supplies two words, the low nibble first and then the high nibble.
#[inline(always)]
unsafe fn word_signs(sel: __m512i, signs: __m512i, j: usize) -> u64 {
    let sign = _mm512_permutexvar_epi8(sel, signs);
    _mm512_test_epi8_mask(sign, _mm512_set1_epi32(0x0804_0201 << (4 * (j % 2))))
}

/// Limit the prefetch lead to about 16 KiB per stream, up to four iterations.
#[inline(always)]
fn stream_ahead(m: &GgufMatrix) -> usize {
    (16_384 / m.row_bytes().max(1)).clamp(1, PF_ROWS)
}

/// If present, the future row has the same number of complete groups
/// as the current row. Fetch each cache line of group `sb` from it.
#[inline(always)]
unsafe fn prefetch_step(future: Option<*const u8>, sb: usize, bytes: usize) {
    if let Some(f) = future {
        let pf = f.add(sb * bytes);
        for i in (0..bytes).step_by(64) {
            _mm_prefetch::<_MM_HINT_T0>(pf.add(i).cast());
        }
    }
}

/// The super-block at `p` (`ts` bytes) of rows `r..r + rr` fetched [`PF_ROWS`] rows ahead: a decode
/// step streams its weights from memory, and rows read side by side defeat the hardware
/// prefetcher. (An LM head of 151936 x 2560 on one thread, ns per 256 weights: IQ2_XS 13.8 ->
/// 10.9, IQ3_XXS 17.9 -> 13.5, IQ1_S 12.5 either way; 11.2, 13.3 and 12.4 from the caches.)
#[inline(always)]
unsafe fn prefetch_rows_ahead(m: &GgufMatrix, r: usize, rr: usize, p: *const u8, ts: usize) {
    let rb = m.row_bytes();
    for k in 0..rr {
        if r + k + PF_ROWS < m.n_out {
            let f = p.add((k + PF_ROWS) * rb);
            _mm_prefetch::<_MM_HINT_T0>(f.cast());
            _mm_prefetch::<_MM_HINT_T0>(f.add(ts - 1).cast());
        }
    }
}

/// Rows ahead of [`prefetch_rows_ahead`] and iteration limit for [`stream_ahead`].
const PF_ROWS: usize = 4;

/// For two or more tokens, apply each packed input to both rows
/// before moving to the next token. The pair shares the scale loads,
/// the integer offset and the packed bytes. An odd final row already
/// has two copies of its weights, and only the first sum is stored.
#[inline(always)]
unsafe fn pair_products<const TC: usize, const BIAS: usize>(
    x: &Act,
    packed: &[[__m512i; 4]],
    n: usize,
    sb: usize,
    w: [[__m512i; 4]; 2],
    scale: [__m512; 2],
    acc: &mut [__m256; 2],
) {
    let terms = pair_terms::<TC, BIAS>(x, packed, n, sb, w, scale);
    let sums = sum_pair(&terms, [_mm256_setzero_ps(); 2]);
    for k in 0..2 {
        acc[k] = _mm256_add_ps(acc[k], sums[k]);
    }
}

/// Continue the per-block sums, keeping the rows separate. For
/// two to four tokens both rows fit in one vector of eight lanes.
#[inline(always)]
unsafe fn sum_pair<const TC: usize>(terms: &[[__m512; TC]; 2], mut sums: [__m256; 2]) -> [__m256; 2] {
    match TC {
        2 => sums[0] = sum_groups_by_column::<4>(terms.as_flattened().try_into().unwrap(), sums[0]),
        3 => sums[0] = sum_groups_by_column::<6>(terms.as_flattened().try_into().unwrap(), sums[0]),
        4 => sums[0] = sum_groups_by_column::<8>(terms.as_flattened().try_into().unwrap(), sums[0]),
        _ => {
            for k in 0..2 {
                sums[k] = sum_groups_by_column(&terms[k], sums[k]);
            }
        }
    }
    sums
}

#[inline(always)]
unsafe fn pair_terms<const TC: usize, const BIAS: usize>(
    x: &Act,
    packed: &[[__m512i; 4]],
    n: usize,
    sb: usize,
    w: [[__m512i; 4]; 2],
    scale: [__m512; 2],
) -> [[__m512; TC]; 2] {
    pair_terms_at::<TC, BIAS>(x, packed, n / QK_K, sb * QK_K, w, scale)
}

/// Advance by `stride` packed groups for each token. A last group
/// overlapping its predecessor is at the next packed index.
#[inline(always)]
unsafe fn pair_terms_at<const TC: usize, const BIAS: usize>(
    x: &Act,
    packed: &[[__m512i; 4]],
    stride: usize,
    start: usize,
    w: [[__m512i; 4]; 2],
    scale: [__m512; 2],
) -> [[__m512; TC]; 2] {
    let mut terms = [[_mm512_setzero_ps(); TC]; 2];
    for c in 0..TC {
        let at = c * x.n_in + start;
        let bias = _mm512_loadu_si512(x.n32h.add(at / 16).cast());
        let bias = dot_bias::<BIAS>(bias);
        let xs = per16(_mm256_loadu_ps(x.s.add(at / 32)));
        // SAFETY: with_inputs packs every block of these formats.
        let q = packed.get_unchecked(c * stride + start.div_ceil(QK_K));
        for k in 0..2 {
            let sum = packed_dot(w[k], q, bias);
            terms[k][c] = _mm512_mul_ps(_mm512_mul_ps(scale[k], xs), _mm512_cvtepi32_ps(sum));
        }
    }
    terms
}

/// Store only the live rows of a pair. For one through four
/// tokens both rows' sums occupy consecutive lanes of `columns[0]`.
#[inline(always)]
unsafe fn store_pair<const TC: usize>(columns: [__m256; 2], y: *mut f32, ys: usize, r: usize, rows: usize) {
    debug_assert!((1..=8).contains(&TC));
    let mut values = [0f32; 16];
    _mm256_storeu_ps(values.as_mut_ptr(), columns[0]);
    if TC > 4 {
        _mm256_storeu_ps(values.as_mut_ptr().add(8), columns[1]);
    }
    let second = if TC <= 4 { TC } else { 8 };
    for c in 0..TC {
        *y.add(c * ys + r) = values[c];
        if rows == 2 {
            *y.add(c * ys + r + 1) = values[c + second];
        }
    }
}

/// IQ3_XXS and IQ3_S a super-block at a time ([`iq3_block`]), with an offset (64 for IQ3_XXS's
/// magnitudes up to 62, 32 for IQ3_S's up to 15) so that `vpdpbusd` takes the weights unsigned
/// ([`packed_dot`]); the offset times each 16 activations' sum ([`Act::n32h`]) is then taken off
/// in integers. The floating-point products and sums are [`dot_row`]'s in its order.
///
/// # Safety
/// As `rows` for plain IQ3_XXS / IQ3_S rows with a multiple of 256 columns. The CPU also has
/// AVX-512 BW, VNNI and VBMI.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx512vbmi,avx2,fma,f16c")]
unsafe fn rows_iq3<const TC: usize>(m: &GgufMatrix, x: &Act, y: *mut f32, ys: usize, r0: usize, r1: usize, packed: &[[__m512i; 4]]) {
    if m.kind == GgmlType::IQ3_XXS {
        rows_iq3_of::<TC, true>(m, x, y, ys, r0, r1, packed)
    } else {
        rows_iq3_of::<TC, false>(m, x, y, ys, r0, r1, packed)
    }
}

/// [`rows_iq3`] for IQ3_XXS (`XXS`) or IQ3_S, compiled for each format rather than testing it at
/// run time. kernel_bench, one thread, 4096 x 4096, ns per 256 weights, before -> after: IQ3_XXS
/// t1 6.9 -> 6.0, t2 5.5 -> 4.5; IQ3_S t1 9.1 -> 8.5 (the fifth round's [`PairFolds`] had taken
/// it from 8.5 to 9.0), t2 6.6 -> 5.8. (A `Folds` per row for IQ3_S instead: t1 8.35, t2 6.2,
/// and the same whole-model speeds; December 22, sixth round in docs/performance.md.)
#[inline(always)]
unsafe fn rows_iq3_of<const TC: usize, const XXS: bool>(
    m: &GgufMatrix,
    x: &Act,
    y: *mut f32,
    ys: usize,
    r0: usize,
    r1: usize,
    packed: &[[__m512i; 4]],
) {
    let xxs = XXS;
    let ts = m.kind.type_size();
    let twice = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    let n = m.n_in;
    let (off, planes) = if xxs {
        (_mm512_set1_epi8(64), iq3_planes(false))
    } else {
        (_mm512_set1_epi8(32), iq3_planes(true))
    };
    // Only the single-token path uses PairFolds. Each row pair
    // leaves it empty, so initialize it once.
    let mut folds = [PairFolds::new(); TC];
    // Two rows side by side: each one's chains of additions overlap the other's.
    let mut r = r0;
    while r < r1 {
        let rr = (r1 - r).min(2);
        let mut acc = [[0f32; TC]; 2];
        // From two tokens on, sum both rows by column.
        let mut accv = [_mm256_setzero_ps(); 2];
        let nsb = n / QK_K;
        for sb in 0..nsb {
            prefetch_rows_ahead(m, r, rr, m.row(r).as_ptr().add(sb * ts), ts);
            // Both rows' weights first (one row left: its block twice).
            let w0 = iq3_block::<true>(xxs, &m.row(r)[sb * ts..(sb + 1) * ts], planes, off);
            let weights = [w0, iq3_block::<true>(xxs, &m.row(r + rr - 1)[sb * ts..(sb + 1) * ts], planes, off)];
            if TC >= 2 {
                let [(wa, sa), (wb, scale_b)] = weights;
                let products = if XXS { pair_products::<TC, 64> } else { pair_products::<TC, 32> };
                products(x, packed, n, sb, [wa, wb], [per16(sa), per16(scale_b)], &mut accv);
                continue;
            }
            for (k, &(w, sc)) in weights.iter().enumerate().take(rr) {
                let s = _mm512_permutexvar_ps(twice, _mm512_castps256_ps512(sc));
                for (c, f) in folds.iter_mut().enumerate() {
                    let at = c * n + sb * QK_K;
                    let o = _mm512_loadu_si512(x.n32h.add(at / 16).cast());
                    let o = if xxs { _mm512_slli_epi32::<1>(o) } else { o };
                    // SAFETY: with_inputs packs all IQ3 blocks, even at TC=1.
                    let sum = packed_dot(w, packed.get_unchecked(at / QK_K), o);
                    let xs = _mm512_permutexvar_ps(twice, _mm512_castps256_ps512(_mm256_loadu_ps(x.s.add(at / 32))));
                    let p = _mm512_mul_ps(_mm512_mul_ps(s, xs), _mm512_cvtepi32_ps(sum));
                    f.put(k, p);
                }
            }
            // One token: both rows' sums together, 8 super-blocks at a time.
            let [a0, a1] = &mut acc;
            for (c, f) in folds.iter_mut().enumerate() {
                f.advance(&mut a0[c], &mut a1[c], sb + 1 == nsb);
            }
        }
        if TC == 1 {
            *y.add(r) = acc[0][0];
            if rr == 2 {
                *y.add(r + 1) = acc[1][0];
            }
        } else {
            store_pair::<TC>(accv, y, ys, r, rr);
        }
        r += rr;
    }
}

/// [`ksigns4`] of each of eight words: byte `l` of word `i` is `KSIGNS_IQ2XS` of bits `7 l..7 l +
/// 7` of `aux[i]`, that is those seven bits and their parity in bit 7. (`vpmultishiftqb` moves
/// each field to its byte, `vpermi2b` looks it up, reading the low 7 bits of each byte.)
#[inline(always)]
unsafe fn ksigns8(aux: __m256i) -> __m256i {
    let ctrl = _mm512_set1_epi64(i64::from_le_bytes([0, 7, 14, 21, 32, 39, 46, 53]));
    _mm512_castsi512_si256(ksigns_lut(_mm512_multishift_epi64_epi8(ctrl, _mm512_castsi256_si512(aux))))
}

/// `KSIGNS_IQ2XS` of the low 7 bits of each byte of `f`.
#[inline(always)]
unsafe fn ksigns_lut(f: __m512i) -> __m512i {
    let t = KSIGNS_IQ2XS.as_ptr();
    _mm512_permutex2var_epi8(_mm512_loadu_si512(t.cast()), f, _mm512_loadu_si512(t.add(64).cast()))
}

// ---- IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S and IQ1_M: grid entries looked up in registers ----------
//
// Every byte of these grids takes one of three values (8, 25, 43 for the IQ2 grids; -1, 0, 1 for
// IQ1's), so an 8-value entry is a 16-bit code of eight 2-bit fields. The codes are stored as two
// byte planes; the indices of two super-blocks (two rows side by side, or two blocks of one row)
// look up each plane with `vpermi2b` (128 entries per pair of registers, the tables picked by the
// index's higher bits). A 64-bit lane takes two code bytes, either one entire grid entry for
// unpacking or two half entries for a dot product. `vpmultishiftqb` moves each field to its
// byte and `vpermb` turns the fields into the weights,
// with an offset that makes them unsigned for `vpdpbusd` or none for the unpackers; a masked
// subtraction then negates them where a sign is set (or gives IQ1's `- 1` delta in place of `+ 1`).

/// The formats of [`rows_grid`] (its `K`).
const G_IQ2XXS: u8 = 0;
const G_IQ2XS: u8 = 1;
const G_IQ2S: u8 = 2;
const G_IQ1S: u8 = 3;
const G_IQ1M: u8 = 4;

/// [`rows_grid`]'s `K` for `kind`.
fn grid_k(kind: GgmlType) -> Option<u8> {
    use GgmlType::*;
    Some(match kind {
        IQ2_XXS => G_IQ2XXS,
        IQ2_XS => G_IQ2XS,
        IQ2_S => G_IQ2S,
        IQ1_S => G_IQ1S,
        IQ1_M => G_IQ1M,
        _ => return None,
    })
}

/// Whether the IQ2 and IQ1 formats take [`rows_grid`] and their rows unpack in registers
/// ([`unpack_grid`]; `OXINFER_GRID=0`: the AVX2 kernels, to compare; the same bits).
fn grid_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::kernels::i8gemm::available()
            && is_x86_feature_detected!("avx512vbmi")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("bmi2")
            && std::env::var("OXINFER_GRID").map_or(true, |v| v != "0")
    })
}

/// Whether rows of `kind` unpack through [`unpack_grid`] (the grid formats, IQ3's with [`iq3_on`]).
fn grid_unpack(kind: GgmlType) -> bool {
    match kind {
        GgmlType::IQ3_XXS | GgmlType::IQ3_S => iq3_on() && grid_on(),
        k => grid_k(k).is_some() && grid_on(),
    }
}

/// The 128-entry tables of format `K`'s grid (2, 4, 8 or 16).
const fn grid_tables(k: u8) -> usize {
    match k {
        G_IQ2XXS => 2,
        G_IQ2XS => 4,
        G_IQ2S => 8,
        _ => 16,
    }
}

/// The codes of format `K`'s grid as two byte planes (`[0]` the low bytes: fields 0..4).
/// IQ1's high plane uses three short tables, see [`iq1_high`].
fn grid_codes(k: u8) -> &'static [[u8; 2048]; 2] {
    static C: std::sync::OnceLock<[[[u8; 2048]; 2]; 4]> = std::sync::OnceLock::new();
    let c = C.get_or_init(|| {
        let grids: [&[u64]; 4] = [&IQ2XXS_GRID, &IQ2XS_GRID, &IQ2S_GRID, &IQ1S_GRID];
        std::array::from_fn(|g| {
            let mut planes = [[0u8; 2048]; 2];
            for (i, &e) in grids[g].iter().enumerate() {
                let mut code = 0u16;
                for j in 0..8 {
                    let v = (e >> (8 * j)) as u8;
                    let f = match (g, v) {
                        (3, _) => (v as i8 + 1) as u16,
                        (_, 8) => 0,
                        (_, 25) => 1,
                        (_, 43) => 2,
                        _ => unreachable!("IQ2 grid value {v}"),
                    };
                    code |= f << (2 * j);
                }
                planes[0][i] = code as u8;
                planes[1][i] = (code >> 8) as u8;
            }
            if g == 3 {
                // Every aligned group of 16 IQ1 grid entries has one or
                // two runs of identical high bytes. Store the two values
                // and the last index in the first run, modulo 256.
                let mut runs = [0u8; 3 * 128];
                for (i, row) in planes[1].as_chunks::<16>().0.iter().enumerate() {
                    let end = row.iter().position(|&v| v != row[0]).unwrap_or(16);
                    assert!(row[end..].iter().all(|&v| v == row[15]));
                    runs[i] = row[0];
                    runs[128 + i] = row[15];
                    runs[256 + i] = (16 * i + end - 1) as u8;
                }
                planes[1][..runs.len()].copy_from_slice(&runs);
            }
            planes
        })
    });
    &c[(k as usize).min(3)]
}

/// What a super-block of a grid format needs before its lookups: the low 8 bits of its 32 grid
/// indices, bits 8, 9 and 10 of each (bit `e` for index `e`), per 64 weights the byte mask of the
/// second table ([`grid_vals`]), and the scale of each 16 weights (`decode_i8`'s, bit for bit).
struct GridBlock {
    lo: __m256i,
    hi: [u32; 3],
    neg: [u64; 4],
    s: __m512,
}

/// The parity of each 7-bit field of IQ2_XS's codes in bit 7 above it (`KSIGNS_IQ2XS`): byte
/// `e` of the result for the 16-bit code `e` of `v`.
#[inline(always)]
unsafe fn ksigns_xs(v: __m512i) -> __m256i {
    let f = _mm512_cvtepi16_epi8(_mm512_srli_epi16::<9>(v));
    _mm512_castsi512_si256(ksigns_lut(_mm512_castsi256_si512(f)))
}

/// For IQ2 and IQ1 the factor `(2 * field + 1) / 8` is exact in f32.
/// Folding the power of two into the factor keeps the same bits for
/// every finite f16 multiplier. Here the fields are the 16 nibbles of
/// the 8 bytes at `q` (low nibble first).
#[inline(always)]
unsafe fn scales_nib16(q: *const u8, d: f32) -> __m512 {
    let x = _mm_loadl_epi64(q.cast());
    let nib = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_unpacklo_epi8(x, _mm_srli_epi16::<4>(x)), _mm_set1_epi8(15)));
    let k = _mm512_fmadd_ps(_mm512_cvtepi32_ps(nib), _mm512_set1_ps(0.25), _mm512_set1_ps(0.125));
    _mm512_mul_ps(_mm512_set1_ps(d), k)
}

/// A scale per 32 weights twice: per 16.
#[inline(always)]
unsafe fn per16(sc: __m256) -> __m512 {
    _mm512_permutexvar_ps(
        _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7),
        _mm512_castps256_ps512(sc),
    )
}

/// Each of the 8 bits of `b` as a byte of ones.
#[inline(always)]
unsafe fn bytes_of(b: u32) -> u64 {
    _pdep_u64(b as u64 & 0xFF, 0x0101_0101_0101_0101) * 0xFF
}

/// IQ1's per-entry `- 1` deltas (bit `e` for entry `e`) as byte masks per 64 weights.
#[inline(always)]
unsafe fn neg_bytes<const K: u8>(d: u32, packed: bool) -> [u64; 4] {
    if !packed {
        return [bytes_of(d), bytes_of(d >> 8), bytes_of(d >> 16), bytes_of(d >> 24)];
    }
    if K == G_IQ1S {
        // One sign per four entries, hence per pair of lanes in all four words.
        return [bytes_of(_pext_u32(d, 0x1111_1111)); 4];
    }
    // IQ1_M has one sign per entry. The first two words of each
    // 16-weight group use its even entry, the next two its odd entry.
    let even = _pdep_u64(_pext_u32(d, 0x5555_5555) as u64, 0x1111_1111_1111_1111) * 15;
    let odd = _pdep_u64(_pext_u32(d, 0xaaaa_aaaa) as u64, 0x1111_1111_1111_1111) * 15;
    [even, even, odd, odd]
}

/// The constant indices of [`grid_block`] and [`grid_vals`].
struct GridIdx {
    /// Byte `e`: `e / 4` (IQ2_S's `qh` byte of index `e`).
    e4: [u8; 32],
    /// Byte `e`: `e / 2` (IQ1_M's).
    e2: [u8; 32],
    /// Word `e`: `e / 4` (IQ1_S's `qh` word of index `e`).
    w4: [u16; 32],
    /// Word `i`: `i / 8` (IQ1_M's scale word of dword `i / 2`).
    w8: [u16; 32],
    /// `[h][j]`: lane `l` takes the low then the high code byte of entry `32 h + 8 j + l`.
    sel: [[[u8; 64]; 4]; 2],
    /// Packed word i in each lane l selects entry 2l + i/2.
    /// Repeat its index for each byte so IQ2 can use it for signs too.
    words: [[[u8; 64]; 2]; 2],
}

const GRID_IDX: GridIdx = {
    let mut g = GridIdx {
        e4: [0; 32],
        e2: [0; 32],
        w4: [0; 32],
        w8: [0; 32],
        sel: [[[0; 64]; 4]; 2],
        words: [[[0; 64]; 2]; 2],
    };
    let mut e = 0;
    while e < 32 {
        g.e4[e] = (e / 4) as u8;
        g.e2[e] = (e / 2) as u8;
        g.w4[e] = (e / 4) as u16;
        g.w8[e] = (e / 8) as u16;
        e += 1;
    }
    let mut h = 0;
    while h < 2 {
        let mut j = 0;
        while j < 4 {
            let mut l = 0;
            while l < 8 {
                let e = (32 * h + 8 * j + l) as u8;
                g.sel[h][j][8 * l] = e;
                g.sel[h][j][8 * l + 1] = 64 + e;
                l += 1;
            }
            j += 1;
        }
        let mut byte = 0;
        while byte < 64 {
            let even = (32 * h + 2 * (byte / 4)) as u8;
            g.words[h][0][byte] = even;
            g.words[h][1][byte] = even + 1;
            byte += 1;
        }
        h += 1;
    }
    g
};

/// [`GridBlock`] of the super-block at `p` of format `K`. (These helpers have no closures: they
/// would not have the callers' target features.)
#[inline(always)]
unsafe fn grid_block<const K: u8>(p: *const u8, packed: bool) -> GridBlock {
    let d = f16c_to_f32(p.cast::<u16>().read_unaligned());
    match K {
        G_IQ2XXS => {
            // Sub-block i: its four grid indices (word 2i) and its signs and scale (2i + 1).
            let all = _mm512_loadu_si512(p.add(2).cast());
            let even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 0, 0, 0, 0, 0, 0, 0, 0);
            let odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 0, 0, 0, 0, 0, 0, 0, 0);
            let lo = _mm512_castsi512_si256(_mm512_permutexvar_epi32(even, all));
            let a1 = _mm512_castsi512_si256(_mm512_permutexvar_epi32(odd, all));
            // `d * (0.5 + (a1 >> 28)) * 0.25`.
            let kf = _mm256_cvtepi32_ps(_mm256_srli_epi32::<28>(a1));
            let k = _mm256_fmadd_ps(kf, _mm256_set1_ps(0.25), _mm256_set1_ps(0.125));
            let sc = _mm256_mul_ps(_mm256_set1_ps(d), k);
            let mut neg = [0u64; 4];
            _mm256_storeu_si256(neg.as_mut_ptr().cast(), ksigns8(a1));
            GridBlock {
                lo,
                hi: [0; 3],
                neg,
                s: per16(sc),
            }
        }
        G_IQ2XS => {
            // 32 codes: a 9-bit index, then a 7-bit sign field.
            let v = _mm512_loadu_si512(p.add(2).cast());
            let lo = _mm512_cvtepi16_epi8(v);
            let h8 = _mm512_test_epi16_mask(v, _mm512_set1_epi16(0x100));
            let mut neg = [0u64; 4];
            _mm256_storeu_si256(neg.as_mut_ptr().cast(), ksigns_xs(v));
            GridBlock {
                lo,
                hi: [h8, 0, 0],
                neg,
                s: scales_nib16(p.add(66), d),
            }
        }
        G_IQ2S => {
            // Bits 8 and 9 of index 4i + l: bits 2l and 2l + 1 of `qh` byte i.
            let lo = _mm256_loadu_si256(p.add(2).cast());
            let e4 = _mm256_loadu_si256(GRID_IDX.e4.as_ptr().cast());
            let rep = _mm256_permutexvar_epi8(e4, _mm256_castsi128_si256(_mm_loadl_epi64(p.add(66).cast())));
            let b8 = _mm256_test_epi8_mask(rep, _mm256_set1_epi32(i32::from_le_bytes([1, 4, 16, 64])));
            let b9 = _mm256_test_epi8_mask(rep, _mm256_set1_epi32(i32::from_le_bytes([2, 8, 32, 128])));
            let mut neg = [0u64; 4];
            std::ptr::copy_nonoverlapping(p.add(34), neg.as_mut_ptr().cast::<u8>(), 32);
            GridBlock {
                lo,
                hi: [b8, b9, 0],
                neg,
                s: scales_nib16(p.add(74), d),
            }
        }
        G_IQ1S => {
            // Bits 8..11 of index 4i + l: bits 3l.. of `qh` word i, whose bits 12..15 are the
            // sub-block's scale and the sign of its delta.
            let lo = _mm256_loadu_si256(p.add(2).cast());
            let qh = _mm_loadu_si128(p.add(34).cast());
            let e4 = _mm512_loadu_si512(GRID_IDX.w4.as_ptr().cast());
            let rep = _mm512_permutexvar_epi16(e4, _mm512_castsi128_si512(qh));
            // Word l of each 64 bits: bit 3l + k.
            let mut hi = [0u32; 3];
            for (k, h) in hi.iter_mut().enumerate() {
                let b = (1u64 | 1 << 19 | 1 << 38 | 1 << 57) << k;
                *h = _mm512_test_epi16_mask(rep, _mm512_set1_epi64(b as i64));
            }
            let dn = _mm512_test_epi16_mask(rep, _mm512_set1_epi16(i16::MIN));
            // `d * (2 * ((qh >> 12) & 7) + 1) * 0.125`.
            let f = _mm256_and_si256(_mm256_srli_epi32::<12>(_mm256_cvtepu16_epi32(qh)), _mm256_set1_epi32(7));
            let k = _mm256_fmadd_ps(_mm256_cvtepi32_ps(f), _mm256_set1_ps(0.25), _mm256_set1_ps(0.125));
            let sc = _mm256_mul_ps(_mm256_set1_ps(d), k);
            GridBlock {
                lo,
                hi,
                neg: neg_bytes::<K>(dn, packed),
                s: per16(sc),
            }
        }
        _ => {
            // IQ1_M: index 2i + h's bits 8..11 and its delta's sign in nibble h of `qh` byte i;
            // the scales are 3-bit fields, the f16 multiplier is in their words' top nibbles.
            let lo = _mm256_loadu_si256(p.cast());
            let e2 = _mm256_loadu_si256(GRID_IDX.e2.as_ptr().cast());
            let rep = _mm256_permutexvar_epi8(e2, _mm256_castsi128_si256(_mm_loadu_si128(p.add(32).cast())));
            let mut hi = [0u32; 4];
            for (k, h) in hi.iter_mut().enumerate() {
                *h = _mm256_test_epi8_mask(rep, _mm256_set1_epi16(0x1001 << k));
            }
            let sw = p.add(48).cast::<u64>().read_unaligned();
            let d = f16c_to_f32(_pext_u64(sw, 0xf000_f000_f000_f000) as u16);
            // Scale g: bits 3 (g % 4).. of word g / 4, as `d * (2 * field + 1) * 0.125`.
            let words = _mm512_maskz_permutexvar_epi16(
                0x5555_5555,
                _mm512_loadu_si512(GRID_IDX.w8.as_ptr().cast()),
                _mm512_set1_epi64(sw as i64),
            );
            let f = _mm512_and_si512(
                _mm512_srlv_epi32(words, _mm512_setr_epi32(0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9)),
                _mm512_set1_epi32(7),
            );
            let k = _mm512_fmadd_ps(_mm512_cvtepi32_ps(f), _mm512_set1_ps(0.25), _mm512_set1_ps(0.125));
            let s = _mm512_mul_ps(_mm512_set1_ps(d), k);
            GridBlock {
                lo,
                hi: [hi[0], hi[1], hi[2]],
                neg: neg_bytes::<K>(hi[3], packed),
                s,
            }
        }
    }
}

/// One byte plane of a grid's codes looked up by 64 indices (`idx`: their low 7 bits; `hm`:
/// the byte masks of bits 7, 8, 9 and 10), NT tables of 128 entries.
#[inline(always)]
unsafe fn grid_plane<const NT: usize>(pl: *const u8, idx: __m512i, hm: &[u64; 4]) -> __m512i {
    let mut t = [_mm512_setzero_si512(); NT];
    for (q, t) in t.iter_mut().enumerate() {
        let a = pl.add(128 * q);
        *t = _mm512_permutex2var_epi8(_mm512_loadu_si512(a.cast()), idx, _mm512_loadu_si512(a.add(64).cast()));
    }
    let (mut n, mut level) = (NT, 0);
    while n > 1 {
        for i in 0..n / 2 {
            t[i] = _mm512_mask_blend_epi8(hm[level], t[2 * i], t[2 * i + 1]);
        }
        n /= 2;
        level += 1;
    }
    t[0]
}

/// IQ1 entries at indices 16i..16i+16 share two possible high bytes.
/// Look up the two bytes and the split at i (bits 4..11 of the index).
/// The low byte of the index suffices to choose a side since no group
/// straddles a multiple of 256.
#[inline(always)]
unsafe fn iq1_high(src: *const u8, idx: __m512i, hm: &[u64; 4]) -> __m512i {
    let mut i = _mm512_and_si512(_mm512_srli_epi16::<4>(idx), _mm512_set1_epi8(15));
    for j in 0..3 {
        i = _mm512_mask_add_epi8(i, hm[j + 1], i, _mm512_set1_epi8(16 << j));
    }
    let a = grid_plane::<1>(src, i, hm);
    let b = grid_plane::<1>(src.add(128), i, hm);
    let last = grid_plane::<1>(src.add(256), i, hm);
    _mm512_mask_blend_epi8(_mm512_cmple_epu8_mask(idx, last), b, a)
}

/// The lookup table of [`grid_vals`] for format `K` with `off` added: the weights of each 2-bit
/// code, repeated over the 64 bytes (`vpermb` reads bits 2..6 of the index too); and what turns
/// them into the second set (signs set: `2 off - t`, the negated weights plus `off`; IQ1: `t - 2`,
/// the `- 1` delta in place of `+ 1`).
#[inline(always)]
unsafe fn grid_luts<const K: u8>(off: u8) -> (__m512i, __m512i) {
    let a: [i8; 3] = if K >= G_IQ1S { [-7, 1, 9] } else { [8, 25, 43] };
    let mut w = [0u8; 4];
    for i in 0..3 {
        w[i] = off.wrapping_add(a[i] as u8);
    }
    let second = if K >= G_IQ1S { 2 } else { off.wrapping_mul(2) };
    (_mm512_set1_epi32(i32::from_le_bytes(w)), _mm512_set1_epi8(second as i8))
}

/// The weights (plus the offset of `luts`) of two super-blocks of format `K` at `pa` and `pb`, 64
/// per register, and their scales per 16. For a dot product, produce
/// [`transpose_words`]'s layout directly. For unpacking, use row order.
#[inline(always)]
unsafe fn grid_vals<const K: u8, const PACKED: bool>(
    pa: *const u8,
    pb: *const u8,
    planes: *const [u8; 2048],
    luts: (__m512i, __m512i),
) -> ([[__m512i; 4]; 2], [__m512; 2]) {
    let (a, b) = (grid_block::<K>(pa, PACKED), grid_block::<K>(pb, PACKED));
    let idx = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a.lo), b.lo);
    let mut hm = [_mm512_movepi8_mask(idx), 0, 0, 0];
    for i in 0..3 {
        hm[i + 1] = a.hi[i] as u64 | (b.hi[i] as u64) << 32;
    }
    let mut pl = [_mm512_setzero_si512(); 2];
    for (h, pl) in pl.iter_mut().enumerate() {
        let src = (*planes.add(h)).as_ptr();
        *pl = match grid_tables(K) {
            2 => grid_plane::<2>(src, idx, &hm),
            4 => grid_plane::<4>(src, idx, &hm),
            8 => grid_plane::<8>(src, idx, &hm),
            _ if h == 1 => iq1_high(src, idx, &hm),
            _ => grid_plane::<16>(src, idx, &hm),
        };
    }
    let signs = _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm256_loadu_si256(a.neg.as_ptr().cast())),
        _mm256_loadu_si256(b.neg.as_ptr().cast()),
    );
    let mut w = [[_mm512_setzero_si512(); 4]; 2];
    for (h, neg) in [a.neg, b.neg].iter().enumerate() {
        for j in 0..4 {
            let (c, mask) = if PACKED {
                // Each 32-bit lane takes four fields of one entry. An
                // even word uses the low code byte, an odd word the high.
                let sel = _mm512_loadu_si512(GRID_IDX.words[h][j / 2].as_ptr().cast());
                let ctrl = _mm512_set1_epi64(0x2624_2220_0604_0200);
                let c = _mm512_multishift_epi64_epi8(ctrl, _mm512_permutexvar_epi8(sel, pl[j % 2]));
                let mask = if K >= G_IQ1S { neg[j] } else { word_signs(sel, signs, j) };
                (c, mask)
            } else {
                // Lane l: entry 8j + l of block h, low then high code byte.
                let sel = _mm512_loadu_si512(GRID_IDX.sel[h][j].as_ptr().cast());
                let ctrl = _mm512_set1_epi64(0x0E0C_0A08_0604_0200);
                (
                    _mm512_multishift_epi64_epi8(ctrl, _mm512_permutex2var_epi8(pl[0], sel, pl[1])),
                    neg[j],
                )
            };
            let t = _mm512_permutexvar_epi8(c, luts.0);
            w[h][j] = if K >= G_IQ1S {
                _mm512_mask_sub_epi8(t, mask, t, luts.1)
            } else {
                _mm512_mask_sub_epi8(t, mask, luts.1, t)
            };
        }
    }
    (w, [a.s, b.s])
}

/// IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S and IQ1_M as [`rows_iq3`]: two rows side by side, their grid
/// entries looked up together ([`grid_vals`], with an offset of 64), the offset times each 16
/// activations' sum ([`Act::n32h`]) taken off in integers. The floating-point products and sums
/// are [`dot_row`]'s in its order.
///
/// # Safety
/// As `rows` for plain rows of these formats with a multiple of 256 columns. The CPU also has
/// AVX-512 BW, VL, VNNI and VBMI and BMI2 ([`grid_on`]).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,bmi2,avx2,fma,f16c")]
unsafe fn rows_grid<const TC: usize>(m: &GgufMatrix, x: &Act, y: *mut f32, ys: usize, r0: usize, r1: usize, packed: &[[__m512i; 4]]) {
    match grid_k(m.kind) {
        Some(G_IQ2XXS) => rows_grid_of::<TC, G_IQ2XXS>(m, x, y, ys, r0, r1, packed),
        Some(G_IQ2XS) => rows_grid_of::<TC, G_IQ2XS>(m, x, y, ys, r0, r1, packed),
        Some(G_IQ2S) => rows_grid_of::<TC, G_IQ2S>(m, x, y, ys, r0, r1, packed),
        Some(G_IQ1S) => rows_grid_of::<TC, G_IQ1S>(m, x, y, ys, r0, r1, packed),
        Some(G_IQ1M) => rows_grid_of::<TC, G_IQ1M>(m, x, y, ys, r0, r1, packed),
        _ => unreachable!(),
    }
}

#[inline(always)]
unsafe fn rows_grid_of<const TC: usize, const K: u8>(
    m: &GgufMatrix,
    x: &Act,
    y: *mut f32,
    ys: usize,
    r0: usize,
    r1: usize,
    packed: &[[__m512i; 4]],
) {
    let ts = m.kind.type_size();
    let twice = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    let n = m.n_in;
    let planes = grid_codes(K).as_ptr();
    let luts = grid_luts::<K>(64);
    // Only the single-token path uses PairFolds. Each row pair
    // leaves it empty, so initialize it once.
    let mut folds = [PairFolds::new(); TC];
    let mut r = r0;
    while r < r1 {
        let rr = (r1 - r).min(2);
        let mut acc = [[0f32; TC]; 2];
        // From two tokens on, sum both rows by column.
        let mut accv = [_mm256_setzero_ps(); 2];
        let nsb = n / QK_K;
        for sb in 0..nsb {
            let pa = m.row(r).as_ptr().add(sb * ts);
            // (One row left: its block twice.)
            let pb = m.row(r + rr - 1).as_ptr().add(sb * ts);
            prefetch_rows_ahead(m, r, rr, pa, ts);
            let (w, s) = grid_vals::<K, true>(pa, pb, planes, luts);
            if TC >= 2 {
                pair_products::<TC, 64>(x, packed, n, sb, w, s, &mut accv);
                continue;
            }
            for k in 0..rr {
                let w = w[k];
                for (c, f) in folds.iter_mut().enumerate() {
                    let at = c * n + sb * QK_K;
                    let o = _mm512_slli_epi32::<1>(_mm512_loadu_si512(x.n32h.add(at / 16).cast()));
                    // SAFETY: with_inputs packs every block of these formats, even at TC=1.
                    let sum = packed_dot(w, packed.get_unchecked(at / QK_K), o);
                    let xs = _mm512_permutexvar_ps(twice, _mm512_castps256_ps512(_mm256_loadu_ps(x.s.add(at / 32))));
                    let p = _mm512_mul_ps(_mm512_mul_ps(s[k], xs), _mm512_cvtepi32_ps(sum));
                    f.put(k, p);
                }
            }
            // One token: both rows' sums together, 8 super-blocks at a time.
            let [a0, a1] = &mut acc;
            for (c, f) in folds.iter_mut().enumerate() {
                f.advance(&mut a0[c], &mut a1[c], sb + 1 == nsb);
            }
        }
        if TC == 1 {
            *y.add(r) = acc[0][0];
            if rr == 2 {
                *y.add(r + 1) = acc[1][0];
            }
        } else {
            store_pair::<TC>(accv, y, ys, r, rr);
        }
        r += rr;
    }
}

/// `decode_i8`'s int8 values (at `q`) and scales per 16 (at `s`) of `blocks`, whole super-blocks
/// of a grid format or IQ3 ([`grid_unpack`]), unpacked in registers: [`grid_vals`] two blocks at a
/// time, or [`iq3_block`].
///
/// # Safety
/// [`grid_unpack`] of `kind`; `q` and `s` have room for the blocks.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,bmi2,avx2,fma,f16c")]
unsafe fn unpack_grid(kind: GgmlType, blocks: &[u8], q: *mut i8, s: *mut f32) {
    unpack_grid_with(kind, blocks, |b, w, sc| {
        for (j, w) in w.iter().enumerate() {
            _mm512_storeu_si512(q.add(QK_K * b + 64 * j).cast(), *w);
        }
        _mm512_storeu_ps(s.add(16 * b), sc);
    });
}

/// Expand straight from each tile's signed codes and scales. A float
/// prompt product does not need an intermediate int8 row.
///
/// # Safety
/// [`grid_unpack`] of `kind`; `out` has room for the complete row.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,bmi2,avx2,fma,f16c")]
unsafe fn dequant_grid(kind: GgmlType, row: &[u8], out: *mut f32) {
    unpack_grid_with(kind, row, |b, w, sc| {
        expand_256::<false>(out.add(QK_K * b), w, sc, 0, None);
    });
}

#[inline(always)]
unsafe fn unpack_grid_with(kind: GgmlType, blocks: &[u8], mut emit: impl FnMut(usize, [__m512i; 4], __m512)) {
    match grid_k(kind) {
        Some(G_IQ2XXS) => unpack_grid_of::<G_IQ2XXS>(blocks, emit),
        Some(G_IQ2XS) => unpack_grid_of::<G_IQ2XS>(blocks, emit),
        Some(G_IQ2S) => unpack_grid_of::<G_IQ2S>(blocks, emit),
        Some(G_IQ1S) => unpack_grid_of::<G_IQ1S>(blocks, emit),
        Some(G_IQ1M) => unpack_grid_of::<G_IQ1M>(blocks, emit),
        _ => {
            let xxs = kind == GgmlType::IQ3_XXS;
            let ts = kind.type_size();
            let planes = iq3_planes(!xxs);
            for (b, blk) in blocks.chunks_exact(ts).enumerate() {
                let (w, sc) = iq3_block::<false>(xxs, blk, planes, _mm512_setzero_si512());
                emit(b, w, per16(sc));
            }
        }
    }
}

#[inline(always)]
unsafe fn unpack_grid_of<const K: u8>(blocks: &[u8], mut emit: impl FnMut(usize, [__m512i; 4], __m512)) {
    let ts = match K {
        G_IQ2XXS => 66,
        G_IQ2XS => 74,
        G_IQ2S => 82,
        G_IQ1S => 50,
        _ => 56,
    };
    let nb = blocks.len() / ts;
    let planes = grid_codes(K).as_ptr();
    let luts = grid_luts::<K>(0);
    let p = blocks.as_ptr();
    let mut b = 0;
    while b < nb {
        let b2 = (b + 1).min(nb - 1);
        let (w, sc) = grid_vals::<K, false>(p.add(b * ts), p.add(b2 * ts), planes, luts);
        for (h, bh) in [b, b2].into_iter().enumerate().take(b2 - b + 1) {
            emit(bh, w[h], sc[h]);
        }
        b += 2;
    }
}

/// Two rows' 16 products per super-block. Transpose four super-blocks
/// of both rows per [`add_groups_by_column`] and add each group's terms
/// in order, then add the group sums super-block by super-block. This
/// preserves both scalar chains and avoids a 16-add dependency chain
/// per super-block.
///
///
/// IQ3 rows take this rather than a `Folds` per row: one transposition for both rows (a row
/// of 10 super-blocks: 3 per row pair instead of 4); plain decoding of UD-IQ3_XXS on a
/// Threadripper 9970X 5% faster at 8 threads and 18% at 2, where a `Folds` per row had made the
/// 8-thread decode 3% slower than the scalar sums (December 22, fifth round in
/// docs/performance.md). The grid formats' rows likewise: Qwen3-4B UD-IQ2_XXS, UD-IQ2_M and
/// UD-IQ1_S 5-7% faster at 2 threads, level to 5% at 8 (sixth round).
///
/// Single-token Q6_K pairs two sequential half-ranges in [`rows_scaled`].
/// Pairing adjacent rows put Qwen3-4B Q6_K at half the speed at two threads.
#[derive(Clone, Copy)]
struct PairFolds {
    /// Super-block `j`'s products of row `k` at `2 j + k`.
    t: [__m512; 16],
    n: usize,
}

impl PairFolds {
    #[inline(always)]
    unsafe fn new() -> Self {
        PairFolds {
            t: [_mm512_setzero_ps(); 16],
            n: 0,
        }
    }

    /// Row `k`'s 16 products of the current super-block.
    #[inline(always)]
    unsafe fn put(&mut self, k: usize, p: __m512) {
        self.t[2 * self.n + k] = p;
    }

    /// Ends the super-block; with 8 of them waiting or `last`, adds their sums to `a0` and `a1`.
    /// (One row left, its partner's lanes are stale and summed but not read: lanes do not mix.)
    #[inline(always)]
    unsafe fn advance(&mut self, a0: &mut f32, a1: &mut f32, last: bool) {
        self.n += 1;
        if self.n == 8 || last {
            let (h, _) = self.t.as_chunks::<8>();
            let mut s = [0f32; 16];
            let mut v = _mm256_setzero_ps();
            add_groups_by_column::<8>(&h[0], &mut v);
            _mm256_storeu_ps(s.as_mut_ptr(), v);
            if self.n > 4 {
                let mut v = _mm256_setzero_ps();
                add_groups_by_column::<8>(&h[1], &mut v);
                _mm256_storeu_ps(s.as_mut_ptr().add(8), v);
            }
            for j in 0..self.n {
                *a0 += s[2 * j];
                *a1 += s[2 * j + 1];
            }
            self.n = 0;
        }
    }
}

/// `acc[c] += ((0 + t[c][0]) + t[c][1]) + ... + t[c][15]` for each column `c` (up to 8): the sum
/// of [`rows_scaled`]'s scalar loop in its order, the columns in the lanes of one register (the 8 x
/// 16 terms transposed: 128-bit lanes by `unpack` and `shuffle`, then their halves).
/// (No closures: one that LLVM does not inline is compiled without the caller's target features
/// and takes its registers through memory. [`rows_grid`] with a [`PairFolds`] got such a call per
/// transposition, and one-token decoding of Qwen3-4B UD-IQ1_S went from 35 to 20 tok/s.)
#[inline(always)]
unsafe fn add_groups_by_column<const TC: usize>(t: &[__m512; TC], acc: &mut __m256) {
    *acc = _mm256_add_ps(*acc, sum_groups_by_column(t, _mm256_setzero_ps()));
}

#[inline(always)]
unsafe fn sum_groups_by_column<const TC: usize>(t: &[__m512; TC], mut sum: __m256) -> __m256 {
    #[inline(always)]
    unsafe fn half(x: __m512, h: bool) -> __m256 {
        _mm256_castsi256_ps(if h {
            _mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(x))
        } else {
            _mm512_castsi512_si256(_mm512_castps_si512(x))
        })
    }
    // Exactly four columns fill one 128-bit lane. Add each lane in
    // sequence and skip the interleave with the empty second quad.
    if TC == 4 {
        return add_quad(quad(t, 0), sum);
    }
    let (e0, e1) = (quad(t, 0), quad(t, 1));
    // `v[j][m]`: element 4j + m of the eight columns (columns 0-3 from `e0`, 4-7 from `e1`).
    let mut v = [[_mm256_setzero_ps(); 4]; 4];
    for m in 0..4 {
        // [e0 lane 0, e0 lane 1, e1 lane 0, e1 lane 1] -> [e0 l0, e1 l0, e0 l1, e1 l1].
        let lo = _mm512_shuffle_f32x4::<0b01_00_01_00>(e0[m], e1[m]);
        let lo = _mm512_shuffle_f32x4::<0b11_01_10_00>(lo, lo);
        let hi = _mm512_shuffle_f32x4::<0b11_10_11_10>(e0[m], e1[m]);
        let hi = _mm512_shuffle_f32x4::<0b11_01_10_00>(hi, hi);
        v[0][m] = half(lo, false);
        v[1][m] = half(lo, true);
        v[2][m] = half(hi, false);
        v[3][m] = half(hi, true);
    }
    for vj in &v {
        for vm in vj {
            sum = _mm256_add_ps(sum, *vm);
        }
    }
    sum
}

// ---- Q4_K and Q5_K on activations quantized per 256 (`quant::Q8K`) ----------------------------
//
// The integers and f32 operations of the aarch64 kernels (`neon::q4k_k`): per super-block and
// token, the products of each sub-block of 32 times its weight scale and the activations'
// integer scale, all added in i32 (exact, so in any order), the mins times the activations'
// scaled sums likewise, then `acc += sumi * (d * dx)` and `acc -= summ * (dmin * dx)` as fused
// multiply-adds. So these give the bits of the aarch64 kernels, whatever the token count.

/// Whether `kind` has kernels on [`crate::quant::Q8K`] activations here.
pub(super) fn q8k_kind(kind: GgmlType) -> bool {
    matches!(kind, GgmlType::Q4_K | GgmlType::Q5_K)
}

/// Four interleaved pairs of partial integer sums (scaled products,
/// minima). Finish both reductions together before converting to f32.
#[inline(always)]
unsafe fn k_sum_pair(v: __m256i) -> (f32, f32) {
    let p = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let sums = _mm_cvtepi32_ps(_mm_add_epi32(p, _mm_shuffle_epi32::<0x4e>(p)));
    (_mm_cvtss_f32(sums), _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(sums, sums)))
}

/// Rows `r0..r1` of `m` (Q4_K or Q5_K) against TC activation rows in their [`crate::quant::Q8K`]
/// form, into `y[c * ys + r]`.
///
/// # Safety
/// The CPU has AVX2, FMA and F16C; `x` has the per-256 form (`x.k`) for TC rows of `m.n_in`, and
/// `y` covers the outputs written.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn rows_k<const TC: usize>(m: &GgufMatrix, x: &Act, y: *mut f32, ys: usize, r0: usize, r1: usize) {
    if crate::kernels::i8gemm::available() {
        rows_k_wide::<TC>(m, x, y, ys, r0, r1);
    } else if is_x86_feature_detected!("avxvnni") {
        rows_k_vnni256::<TC>(m, x, y, ys, r0, r1);
    } else {
        rows_k_inner::<TC, false, false>(m, x, y, ys, r0, r1);
    }
}

#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn rows_k_vnni256<const TC: usize>(m: &GgufMatrix, x: &Act, y: *mut f32, ys: usize, r0: usize, r1: usize) {
    rows_k_inner::<TC, false, true>(m, x, y, ys, r0, r1);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma,f16c")]
unsafe fn rows_k_wide<const TC: usize>(m: &GgufMatrix, x: &Act, y: *mut f32, ys: usize, r0: usize, r1: usize) {
    rows_k_inner::<TC, true, false>(m, x, y, ys, r0, r1);
}

#[inline(always)]
unsafe fn rows_k_inner<const TC: usize, const WIDE: bool, const VNNI256: bool>(
    m: &GgufMatrix,
    x: &Act,
    y: *mut f32,
    ys: usize,
    r0: usize,
    r1: usize,
) {
    debug_assert!(x.k && q8k_kind(m.kind));
    let five = m.kind == GgmlType::Q5_K;
    let ahead = stream_ahead(m);
    let mut start = r0;
    if WIDE && TC == 1 && !m.x4 {
        // One column can share the paired reduction across weight rows instead.
        // Split the range in half so both input streams stay sequential from
        // one pair to the next. Pairing neighbors would skip a row every time.
        let half = (r1 - r0) / 2;
        for r in r0..r0 + half {
            let (a, b) = (m.row(r).as_ptr(), m.row(r + half).as_ptr());
            let next = (r + ahead < r0 + half).then(|| (m.row(r + ahead).as_ptr(), m.row(r + half + ahead).as_ptr()));
            let pair = if five {
                q4k_two_rows::<true>(a, b, m.n_in, x, next)
            } else {
                q4k_two_rows::<false>(a, b, m.n_in, x, next)
            };
            *y.add(r) = _mm_cvtss_f32(pair);
            *y.add(r + half) = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(pair, pair));
        }
        start += 2 * half;
    }
    // Ordinary GGUF files can use a fixed stride for the whole range.
    // For a file interleaved on another machine, undo the layout into
    // one reusable row, avoiding a fresh allocation per output.
    let stride = m.row_bytes();
    let mut plain = if m.x4 { vec![0; stride] } else { Vec::new() };
    for r in start..r1 {
        let row = if m.x4 {
            super::repack::plain_blocks(m.kind, &m.data, stride, r, 0, m.n_in / QK_K, &mut plain);
            plain.as_ptr()
        } else {
            m.data[r * stride..(r + 1) * stride].as_ptr()
        };
        // Keep the prefetch out of the short-row loop. As we consume
        // wide rows, fetch the corresponding groups of a later row.
        let stream = TC > 1 && !m.x4 && m.n_in >= 4096;
        let future = || (r + ahead < r1).then(|| m.row(r + ahead).as_ptr());
        let o = match (WIDE, five) {
            (false, false) => q4k_k::<TC, false, VNNI256>(row, m.n_in, x),
            (false, true) => q4k_k::<TC, true, VNNI256>(row, m.n_in, x),
            (true, false) if stream => q4k_wide::<TC, false>(row, m.n_in, x, future()),
            (true, false) => q4k_wide::<TC, false>(row, m.n_in, x, None),
            (true, true) if stream => q4k_wide::<TC, true>(row, m.n_in, x, future()),
            (true, true) => q4k_wide::<TC, true>(row, m.n_in, x, None),
        };
        for c in 0..TC {
            *y.add(c * ys + r) = o[c];
        }
    }
}

/// The two f16 multipliers and both sets of eight 6-bit sub-block factors in a Q4_K or
/// Q5_K header. In each u64 the first factor is the low byte. The low six bits of
/// bytes 4..12 hold the first four scales and mins. Their high two bits and the
/// nibbles of the last four bytes hold the rest.
#[inline(always)]
unsafe fn k_factors(b: *const u8) -> (f32, f32, u64, u64) {
    let rd = |i: usize| u32::from_le_bytes(std::ptr::read_unaligned(b.add(i) as *const [u8; 4]));
    let (d, dmin) = (f16c_to_f32(rd(0) as u16), f16c_to_f32((rd(0) >> 16) as u16));
    const KM1: u32 = 0x3f3f_3f3f;
    const KM2: u32 = 0x0f0f_0f0f;
    const KM3: u32 = 0x0303_0303;
    let u = [rd(4), rd(8), rd(12)];
    let sc = (u[0] & KM1) as u64 | ((((u[2] & KM2) | (((u[0] >> 6) & KM3) << 4)) as u64) << 32);
    let mn = (u[1] & KM1) as u64 | (((((u[2] >> 4) & KM2) | (((u[1] >> 6) & KM3) << 4)) as u64) << 32);
    (d, dmin, sc, mn)
}

/// One row of Q4_K (Q5_K with `FIVE`) against TC tokens of [`crate::quant::Q8K`] activations.
#[inline(always)]
unsafe fn q4k_k<const TC: usize, const FIVE: bool, const VNNI256: bool>(row: *const u8, n_in: usize, x: &Act) -> [f32; TC] {
    let tsz = if FIVE { 176 } else { 144 };
    let m4 = _mm256_set1_epi8(0x0F);
    let mut acc = [0f32; TC];
    for sb in 0..n_in / QK_K {
        let b = row.add(sb * tsz);
        let (d, dmin, sc, mn) = k_factors(b);
        // The mins once per 16 activations (each sub-block's twice), for the per-16 sums.
        let mn16 = _mm_unpacklo_epi8(_mm_cvtsi64_si128(mn as i64), _mm_cvtsi64_si128(mn as i64));
        let (mlo, mhi) = (_mm256_cvtepu8_epi32(mn16), _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(mn16)));
        // The eight sub-blocks' weights (0..15, or 0..31 for Q5_K), as unsigned bytes.
        let qs = b.add(if FIVE { 48 } else { 16 });
        let hb = if FIVE {
            _mm256_loadu_si256(b.add(16) as *const __m256i)
        } else {
            _mm256_setzero_si256()
        };
        let mut w = [_mm256_setzero_si256(); 8];
        for j in 0..4 {
            let v = _mm256_loadu_si256(qs.add(32 * j) as *const __m256i);
            let mut lo = _mm256_and_si256(v, m4);
            let mut hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v), m4);
            if FIVE {
                let sixteen = _mm256_set1_epi8(16);
                let (u1, u2) = (_mm256_set1_epi8((1u8 << (2 * j)) as i8), _mm256_set1_epi8((2u8 << (2 * j)) as i8));
                lo = _mm256_or_si256(lo, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb, u1), u1), sixteen));
                hi = _mm256_or_si256(hi, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb, u2), u2), sixteen));
            }
            w[2 * j] = lo;
            w[2 * j + 1] = hi;
        }
        let sc = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(sc as i64));
        for c in 0..TC {
            let xq = x.kq.add(c * n_in + sb * QK_K);
            let ks = x.ks.add(c * n_in / 32 + sb * 8);
            // The scales (0..63 and 1..31) fit in the low half-word
            // of each i32. Duplicate their product for both input pairs
            // of madd within a sub-block.
            let f = _mm256_mullo_epi16(sc, _mm256_loadu_si256(ks.cast()));
            let dup = _mm_setr_epi8(0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13);
            let fs = _mm256_shuffle_epi8(f, _mm256_broadcastsi128_si256(dup));
            let s = if VNNI256 {
                // Four products per i32. Pack two sub-blocks into one
                // vector and reduce pairs. Even eight Q5_K products fit
                // in i16 (8 * 31 * 127 = 31496). Each 128-bit lane now
                // needs the same four factors, in sub-block order.
                let dot = |k: usize| _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w[k], _mm256_loadu_si256(xq.add(32 * k).cast()));
                let p: [__m256i; 4] = std::array::from_fn(|j| _mm256_packs_epi32(dot(2 * j), dot(2 * j + 1)));
                let lo = _mm256_hadd_epi16(p[0], p[1]);
                let hi = _mm256_hadd_epi16(p[2], p[3]);
                _mm256_add_epi32(
                    _mm256_madd_epi16(lo, _mm256_permute2x128_si256::<0x00>(fs, fs)),
                    _mm256_madd_epi16(hi, _mm256_permute2x128_si256::<0x11>(fs, fs)),
                )
            } else {
                let mut s = _mm256_setzero_si256();
                for k in 0..8 {
                    // |w * x| pairs stay below 2 * 31 * 127 and the factors `sc * ks` below 63 * 31:
                    // no saturation, and each sub-block's sum fits i32 (see `quant::Q8K`).
                    let p = _mm256_maddubs_epi16(w[k], _mm256_loadu_si256(xq.add(32 * k) as *const __m256i));
                    let f = _mm256_permutevar8x32_epi32(fs, _mm256_set1_epi32(k as i32));
                    s = _mm256_add_epi32(s, _mm256_madd_epi16(p, f));
                }
                s
            };
            let kb = x.kbs.add(c * n_in / 16 + sb * 16);
            let m = _mm256_add_epi32(
                _mm256_mullo_epi32(mlo, _mm256_loadu_si256(kb as *const __m256i)),
                _mm256_mullo_epi32(mhi, _mm256_loadu_si256(kb.add(8) as *const __m256i)),
            );
            let v = _mm256_add_epi32(_mm256_unpacklo_epi32(s, m), _mm256_unpackhi_epi32(s, m));
            let (si, sm) = k_sum_pair(v);
            let dx = *x.kd.add(c * n_in / QK_K + sb);
            acc[c] = si.mul_add(d * dx, acc[c]);
            acc[c] = (-sm).mul_add(dmin * dx, acc[c]);
        }
    }
    acc
}

/// The 256 unsigned codes in a Q4_K or Q5_K block.
#[inline(always)]
unsafe fn q4k_codes<const FIVE: bool>(b: *const u8) -> [__m512i; 4] {
    let m4 = _mm512_set1_epi8(0x0f);
    // Low nibbles in the first half, high in the second. Each Q5_K high-bit byte
    // contributes bit 2j to the first half and bit 2j+1 to the second.
    let qs = b.add(if FIVE { 48 } else { 16 });
    let mut w = [_mm512_setzero_si512(); 4];
    let hb = if FIVE {
        _mm512_broadcast_i64x4(_mm256_loadu_si256(b.add(16).cast()))
    } else {
        _mm512_setzero_si512()
    };
    for j in 0..4 {
        let v = _mm512_broadcast_i64x4(_mm256_loadu_si256(qs.add(32 * j).cast()));
        w[j] = _mm512_and_si512(_mm512_mask_srli_epi16::<4>(v, 0xffff0000, v), m4);
        if FIVE {
            let bit = _mm512_mask_blend_epi8(
                0xffff_ffff_0000_0000,
                _mm512_set1_epi8((1u8 << (2 * j)) as i8),
                _mm512_set1_epi8((2u8 << (2 * j)) as i8),
            );
            w[j] = _mm512_mask_add_epi8(w[j], _mm512_test_epi8_mask(hb, bit), w[j], _mm512_set1_epi8(16));
        }
    }
    w
}

/// Unsigned codes with float scales and minima, duplicated per 16 weights.
#[inline(always)]
unsafe fn q4k_block<const FIVE: bool>(b: *const u8) -> ([__m512i; 4], __m512, __m512) {
    let (d, min, sc, mn) = k_factors(b);
    let sc = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(sc as i64)));
    let mn = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(mn as i64)));
    let s = per16(_mm256_mul_ps(_mm256_set1_ps(d), sc));
    let m = per16(_mm256_mul_ps(_mm256_set1_ps(min), mn));
    (q4k_codes::<FIVE>(b), s, m)
}

/// Add adjacent i32 pairs within each 128-bit lane, returning two sums from a then two from b.
#[inline(always)]
unsafe fn k_pairs(a: __m512i, b: __m512i) -> __m512i {
    let (a, b) = (_mm512_castsi512_ps(a), _mm512_castsi512_ps(b));
    let even = _mm512_shuffle_ps::<0x88>(a, b);
    let odd = _mm512_shuffle_ps::<0xdd>(a, b);
    _mm512_add_epi32(_mm512_castps_si512(even), _mm512_castps_si512(odd))
}

/// A pair of Q4_K or Q5_K products sharing a weight row or input column. Pack four
/// VNNI dots from each product per 128-bit lane so the scale multiplication and the
/// reduction work on both together. Return [dot_a, dot_b, min_a, min_b] for the FMAs.
#[inline(always)]
unsafe fn q4k_pair_terms(w: [[__m512i; 4]; 2], sc: __m512i, mins: __m512i, x: &Act, a: usize, b: usize) -> __m128 {
    let sa = _mm256_loadu_si256(x.ks.add(a / 32).cast());
    let sb = _mm256_loadu_si256(x.ks.add(b / 32).cast());
    let sx = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(sa), sb);
    let factor = _mm512_mullo_epi16(sc, sx);
    // Each minimum applies to two adjacent 16-value sums. The
    // integer sums already include the activation scale.
    let ma = _mm512_loadu_si512(x.kbs.add(a / 16).cast());
    let mb = _mm512_loadu_si512(x.kbs.add(b / 16).cast());
    let m = _mm512_mullo_epi32(k_pairs(ma, mb), mins);

    // Each scale is in the low half of one i32. The packed dots
    // take four from each product, with two lanes per scale.
    let order = _mm512_set_epi16(
        18, 18, 18, 18, 2, 2, 2, 2, 18, 18, 18, 18, 2, 2, 2, 2, 16, 16, 16, 16, 0, 0, 0, 0, 16, 16, 16, 16, 0, 0, 0, 0,
    );
    let mut s = _mm512_setzero_si512();
    for k in 0..4 {
        let u = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w[0][k], _mm512_loadu_si512(x.kq.add(a + 64 * k).cast()));
        let v = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w[1][k], _mm512_loadu_si512(x.kq.add(b + 64 * k).cast()));
        // Even Q5_K's four products fit i16 (4 * 31 * 127).
        let dots = _mm512_packs_epi32(u, v);
        let idx = _mm512_add_epi16(order, _mm512_set1_epi16((4 * k) as i16));
        let f = _mm512_permutexvar_epi16(idx, factor);
        s = _mm512_add_epi32(s, _mm512_madd_epi16(dots, f));
    }
    // Each lane now holds two scaled dot sums and two minimum
    // sums, converted to f32 only after the integer reduction.
    let t = k_pairs(s, m);
    let u = _mm256_add_epi32(_mm512_castsi512_si256(t), _mm512_extracti64x4_epi64::<1>(t));
    _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(u), _mm256_extracti128_si256::<1>(u)))
}

/// Two plain weight rows and one input column. The two results are in the low lanes.
#[inline(always)]
unsafe fn q4k_two_rows<const FIVE: bool>(a: *const u8, b: *const u8, n_in: usize, x: &Act, next: Option<(*const u8, *const u8)>) -> __m128 {
    let tsz = if FIVE { 176 } else { 144 };
    let mut acc = _mm_setzero_ps();
    for sb in 0..n_in / QK_K {
        if let Some((pa, pb)) = next {
            prefetch_step(Some(pa), sb, tsz);
            prefetch_step(Some(pb), sb, tsz);
        }
        let (a, b) = (a.add(sb * tsz), b.add(sb * tsz));
        // Decode both 16-byte headers together. After the f16 scale
        // and minimum of each row, the next four words hold the low
        // factors for A and B, then their minima. The final two words
        // hold the low nibbles for sub-blocks 4..8.
        let ha = _mm_loadu_si128(a.cast());
        let hb = _mm_loadu_si128(b.cast());
        let first = _mm_unpacklo_epi32(ha, hb);
        let last = _mm_unpackhi_epi32(ha, hb);
        let dm = _mm_cvtph_ps(first);
        let sm = _mm_alignr_epi8::<8>(last, first);
        let lo = _mm_and_si128(sm, _mm_set1_epi8(63));
        let high = _mm_and_si128(_mm_srli_epi16::<2>(sm), _mm_set1_epi8(48));
        let nibbles = _mm_unpackhi_epi64(last, _mm_srli_epi16::<4>(last));
        let hi = _mm_or_si128(high, _mm_and_si128(nibbles, _mm_set1_epi8(15)));
        let scales = _mm512_cvtepu8_epi32(_mm_unpacklo_epi32(lo, hi));
        // k_pairs interleaves the two rows' sums in groups of two.
        let order = _mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15);
        let mins = _mm512_cvtepu8_epi32(_mm_shuffle_epi8(_mm_unpackhi_epi32(lo, hi), order));
        let w = [q4k_codes::<FIVE>(a), q4k_codes::<FIVE>(b)];
        let t = q4k_pair_terms(w, scales, mins, x, sb * QK_K, sb * QK_K);
        let dx = _mm_set1_ps(*x.kd.add(sb));
        let add = _mm_mul_ps(_mm_shuffle_ps::<0x88>(dm, dm), dx);
        let sub = _mm_mul_ps(_mm_shuffle_ps::<0xdd>(dm, dm), dx);
        let s = _mm_fmadd_ps(t, add, acc);
        acc = _mm_fnmadd_ps(_mm_movehl_ps(t, t), sub, s);
    }
    acc
}

/// [`q4k_k`] with AVX-512 VNNI. Pairs of input columns share the reductions. An odd
/// last column packs dots from two consecutive registers instead. The integer sums fit
/// i32 even for Q5_K (256 * 31 * 127 * 63 * 31), and each column still uses two fused
/// multiply-adds per super-block in the same order.
#[inline(always)]
unsafe fn q4k_wide<const TC: usize, const FIVE: bool>(row: *const u8, n_in: usize, x: &Act, next: Option<*const u8>) -> [f32; TC] {
    let tsz = if FIVE { 176 } else { 144 };
    let mut acc = [0f32; TC];
    let mut sums = [_mm_setzero_ps(); crate::kernels::COLS_MAX / 2];
    for sb in 0..n_in / QK_K {
        prefetch_step(next, sb, tsz);
        let p = row.add(sb * tsz);
        // Expand the header once for every token sharing this row.
        // As in k_factors, the low six bits give factors 0..4.
        // Pair their high bits with the final nibbles for 4..8.
        let head = _mm_loadu_si128(p.cast());
        let dm = _mm_cvtph_ps(_mm_unpacklo_epi32(head, head));
        let d = _mm_cvtss_f32(dm);
        let dmin = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(dm, dm));
        let sm = _mm_srli_si128::<4>(head);
        let lo = _mm_and_si128(sm, _mm_set1_epi8(63));
        let high = _mm_and_si128(_mm_srli_epi16::<2>(sm), _mm_set1_epi8(48));
        let nibbles = _mm_unpackhi_epi32(sm, _mm_srli_epi16::<4>(sm));
        let hi = _mm_or_si128(high, _mm_and_si128(nibbles, _mm_set1_epi8(15)));
        let sc = _mm_unpacklo_epi32(lo, hi);
        let mn = _mm_srli_si128::<8>(sc);
        let scales = _mm512_cvtepu8_epi32(_mm_unpacklo_epi64(sc, sc));
        let mins = _mm512_cvtepu8_epi32(_mm_unpacklo_epi16(mn, mn));
        let w = q4k_codes::<FIVE>(p);
        for i in 0..TC / 2 {
            let a = 2 * i * n_in + sb * QK_K;
            let b = a + n_in;
            let t = q4k_pair_terms([w, w], scales, mins, x, a, b);
            let dx = _mm_setr_ps(*x.kd.add(a / QK_K), *x.kd.add(b / QK_K), 0., 0.);
            let add = _mm_mul_ps(_mm_set1_ps(d), dx);
            let sub = _mm_mul_ps(_mm_set1_ps(dmin), dx);
            let s = _mm_fmadd_ps(t, add, sums[i]);
            sums[i] = _mm_fnmadd_ps(_mm_movehl_ps(t, t), sub, s);
        }
        if TC % 2 == 1 {
            let c = TC - 1;
            let sc = _mm256_cvtepu8_epi32(sc);
            let mins = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(mn, mn));
            let xq = x.kq.add(c * n_in + sb * QK_K);
            let ks = x.ks.add(c * n_in / 32 + sb * 8);
            let f = _mm512_castsi256_si512(_mm256_mullo_epi16(sc, _mm256_loadu_si256(ks.cast())));
            // A dot of four products fits in i16 even for Q5_K
            // (4 * 31 * 127), so packing never saturates.
            let mut p = [_mm512_setzero_si512(); 4];
            for k in 0..4 {
                p[k] = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w[k], _mm512_loadu_si512(xq.add(64 * k).cast()));
            }
            // Within each 128-bit lane, packs takes four dots from
            // each register. This puts the sub-blocks in the order
            // 0,2,0,2,1,3,1,3. Factor i occupies half-word 2i of f.
            let order = _mm512_set_epi16(
                6, 6, 6, 6, 2, 2, 2, 2, 6, 6, 6, 6, 2, 2, 2, 2, 4, 4, 4, 4, 0, 0, 0, 0, 4, 4, 4, 4, 0, 0, 0, 0,
            );
            let mut s = _mm512_setzero_si512();
            for i in 0..2 {
                let idx = _mm512_add_epi16(order, _mm512_set1_epi16((8 * i) as i16));
                let dots = _mm512_packs_epi32(p[2 * i], p[2 * i + 1]);
                s = _mm512_add_epi32(s, _mm512_madd_epi16(dots, _mm512_permutexvar_epi16(idx, f)));
            }
            let kb = x.kbs.add(c * n_in / 16 + sb * 16);
            let m = _mm512_mullo_epi32(mins, _mm512_loadu_si512(kb.cast()));
            let v = _mm512_add_epi32(_mm512_unpacklo_epi32(s, m), _mm512_unpackhi_epi32(s, m));
            let (si, sm) = k_sum_pair(_mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v)));
            let dx = *x.kd.add(c * n_in / QK_K + sb);
            acc[c] = si.mul_add(d * dx, acc[c]);
            acc[c] = (-sm).mul_add(dmin * dx, acc[c]);
        }
    }
    for (out, v) in acc.as_chunks_mut::<2>().0.iter_mut().zip(sums) {
        *out = [_mm_cvtss_f32(v), _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(v, v))];
    }
    acc
}

/// Whether the token-lane decode kernels ([`rows_lanes`]) are in use: the CPU has AVX-512 VNNI
/// with the 256-bit forms and `OXINFER_SIMD` leaves the AVX-512 kernels on (`OXINFER_LANES=0`
/// keeps the kernels that take one token at a time, to compare).
pub(super) fn lanes_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::kernels::simd::avx512()
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni")
            && std::env::var("OXINFER_LANES").map_or(true, |v| v != "0")
    })
}

/// Whether two tokens go side by side too ([`rows_lanes`]) rather than through the pair
/// kernels ([`rows`] with two tokens): no (`OXINFER_LANES2=all`: yes, to compare). The pair
/// kernels are level or ahead for every format. (One thread, 4096 x 4096, ns per 256 weights and
/// token, pairs against lanes: Q8_0 4.3 / 9.7, Q2_K 7.1 / 10.5, MXFP4 7.8 / 10.6, Q4_0 4.8 /
/// 10.6; Q6_K, Q3_K, IQ4_XS and the i-quants within 1%.)
fn lanes_pair() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_LANES2").is_ok_and(|v| v == "all"))
}

/// Rows `r0..r1` of `m` against the tokens of group `gi` of `la`, into `y[c * ys + r]` (`c` the
/// token's index in the whole input): [`rows`] with the tokens in the lanes of a register
/// instead of one after the other.
///
/// Each block is unpacked once. Per 16 weights, four `vpdpbusd` multiply four weights each,
/// broadcast, with those inputs of every token (stored unsigned, plus 128: the sum starts at
/// `-128` times the 16 weights' sum), which is the integer sum [`dot32`] gives each token. The
/// f32 operations then are [`dot_row`]'s in its order, a token per lane, so every output has the
/// bits of the one-token kernel. A block's sum is one chain of up to 32 additions, which is
/// what bounds a row on its own: four rows go side by side, their chains independent.
///
/// # Safety
/// [`lanes_on`]; `la` was made from activations of `m.n_in` inputs and `y` covers the outputs
/// written.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
pub(super) unsafe fn rows_lanes(m: &GgufMatrix, la: &crate::quant::LaneAct, gi: usize, y: *mut f32, ys: usize, r0: usize, r1: usize) {
    // (Made once: zeroing them for every four rows cost a quarter of a 2048-wide pass.)
    let mut u = LaneRow::four();
    let mut r = r0;
    while r + 4 <= r1 {
        rows_lanes_n::<4>(m, la, gi, y, ys, r, &mut u);
        r += 4;
    }
    while r < r1 {
        rows_lanes_n::<1>(m, la, gi, y, ys, r, &mut u);
        r += 1;
    }
}

/// `-128` times the sum of each 16 of the `bs` weights at `q` (see [`rows_lanes`]), 32 at a
/// time, as the unpackers store them.
#[inline(always)]
unsafe fn lane_starts(q: *const i8, bs: usize, out: *mut i32) {
    let flip = _mm256_set1_epi8(-128);
    let bias = _mm256_set1_epi64x(16 * 128);
    for h in 0..bs / 32 {
        // The sums of `w + 128` over each 8 weights, then over each 16, less 16 * 128.
        let sad = _mm256_sad_epu8(
            _mm256_xor_si256(_mm256_load_si256(q.add(32 * h) as *const __m256i), flip),
            _mm256_setzero_si256(),
        );
        let tot = _mm256_add_epi64(sad, _mm256_shuffle_epi32::<0b0100_1110>(sad));
        let v = _mm256_slli_epi32::<7>(_mm256_sub_epi32(bias, tot));
        *out.add(2 * h) = _mm256_cvtsi256_si32(v);
        *out.add(2 * h + 1) = _mm256_extract_epi32::<4>(v);
    }
}

/// Weights [`rows_lanes`] unpacks before it multiplies them (whole blocks of every format).
const LANE_CHUNK: usize = 2048;

/// A row's unpacked chunk: the int8 values (aligned for whole-register loads), and per 16 of
/// them the scale, the offset and what their integer sum starts from. One block of slack: the
/// unpackers take a whole super-block's arrays.
#[repr(C, align(32))]
struct LaneRow {
    q: [i8; LANE_CHUNK + QK_K],
    s: [f32; LANE_CHUNK / 16 + 16],
    m: [f32; LANE_CHUNK / 16 + 16],
    st: [i32; LANE_CHUNK / 16 + 16],
}

impl LaneRow {
    /// Four rows' worth, zeroed.
    fn four() -> [LaneRow; 4] {
        std::array::from_fn(|_| LaneRow {
            q: [0; LANE_CHUNK + QK_K],
            s: [0.0; LANE_CHUNK / 16 + 16],
            m: [0.0; LANE_CHUNK / 16 + 16],
            st: [0; LANE_CHUNK / 16 + 16],
        })
    }
}

/// Unpacks `blocks` (whole blocks of `kind`, [`LANE_CHUNK`] weights at most) into `u`: the int8
/// values, the scales and offsets per 16 and, with `starts`, what each 16's integer sum starts
/// from ([`lane_starts`]). Whether the format has offsets.
///
/// The usual formats each get a loop of their own, compiled for that format alone: the
/// unpacker's choice of a format, taken per block, cost more than a block of 32 does (Q8_0: 15
/// ns per 256 weights against 6).
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn unpack_blocks(kind: GgmlType, blocks: &[u8], u: &mut LaneRow, starts: bool) -> bool {
    use GgmlType::*;
    let wide = wide_unpack(kind, blocks);
    if wide || grid_unpack(kind) {
        if wide {
            unpack_wide(kind, blocks, u.q.as_mut_ptr(), u.s.as_mut_ptr(), u.m.as_mut_ptr());
        } else {
            unpack_grid(kind, blocks, u.q.as_mut_ptr(), u.s.as_mut_ptr());
        }
        if starts {
            let n = blocks.len() / kind.type_size() * kind.block_size();
            for b in 0..n / QK_K {
                lane_starts(u.q.as_ptr().add(b * QK_K), QK_K, u.st.as_mut_ptr().add(b * 16));
            }
        }
        return matches!(kind, Q4_1 | Q5_1);
    }
    macro_rules! of {
        ($($k:ident)*) => {
            match kind {
                $($k => unpack_blocks_of($k, blocks, u, starts),)*
                k => unpack_blocks_of(k, blocks, u, starts),
            }
        };
    }
    of!(Q8_0 Q4_0 Q4_1 Q5_0 Q5_1 Q2_K Q3_K Q4_K Q5_K Q6_K IQ4_XS IQ4_NL IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ1_S IQ1_M MXFP4 NVFP4)
}

#[inline(always)]
unsafe fn unpack_blocks_of(kind: GgmlType, blocks: &[u8], u: &mut LaneRow, starts: bool) -> bool {
    let (bs, ts) = (kind.block_size(), kind.type_size());
    let mut has_min = false;
    for (b, blk) in blocks.chunks_exact(ts).enumerate() {
        let qp = u.q.as_mut_ptr().add(b * bs);
        has_min = unpack(
            kind,
            blk,
            &mut *(qp as *mut [i8; QK_K]),
            &mut *(u.s.as_mut_ptr().add(b * bs / 16) as *mut [f32; 16]),
            &mut *(u.m.as_mut_ptr().add(b * bs / 16) as *mut [f32; 16]),
        );
        if starts {
            lane_starts(qp, bs, u.st.as_mut_ptr().add(b * bs / 16));
        }
    }
    has_min
}

/// Rows `r..r + R` of [`rows_lanes`]. A chunk of every row is unpacked first and multiplied
/// after: the kernel reads the weights four at a time (to broadcast them) out of what the
/// unpackers stored 32 at a time, which the CPU cannot forward from a store still in flight.
#[inline(always)]
unsafe fn rows_lanes_n<const R: usize>(
    m: &GgufMatrix,
    la: &crate::quant::LaneAct,
    gi: usize,
    y: *mut f32,
    ys: usize,
    r: usize,
    u: &mut [LaneRow; 4],
) {
    const L: usize = crate::quant::LANES;
    let kind = m.kind;
    let (bs, ts) = (kind.block_size(), kind.type_size());
    let n = m.n_in;
    let (c0, c1) = la.groups[gi];
    let xq = la.q.as_ptr().add(gi * n * L);
    let xs = la.s.as_ptr().add(gi * (n / QBLOCK) * L);
    let xh = la.h.as_ptr().add(gi * (n / 16) * L);
    let u = &mut u[..R];
    let mut acc = [_mm256_setzero_ps(); R];
    let rows: [&[u8]; R] = std::array::from_fn(|k| m.row(r + k));
    let mut e0 = 0;
    while e0 < n {
        let nb = (n - e0).min(LANE_CHUNK) / bs;
        let mut has_min = false;
        for (k, u) in u.iter_mut().enumerate() {
            // (Whether a format has offsets does not depend on the row.)
            has_min = unpack_blocks(kind, &rows[k][e0 / bs * ts..(e0 / bs + nb) * ts], u, true);
        }
        for b in 0..nb {
            let mut sum = [_mm256_setzero_ps(); R];
            for g in b * bs / 16..(b + 1) * bs / 16 {
                let e = e0 + 16 * g;
                let xp = xq.add(e * L) as *const __m256i;
                let x = [
                    _mm256_loadu_si256(xp),
                    _mm256_loadu_si256(xp.add(1)),
                    _mm256_loadu_si256(xp.add(2)),
                    _mm256_loadu_si256(xp.add(3)),
                ];
                let xsv = _mm256_loadu_ps(xs.add((e / QBLOCK) * L));
                for k in 0..R {
                    let wp = u[k].q.as_ptr().add(16 * g) as *const i32;
                    let mut a = _mm256_set1_epi32(u[k].st[g]);
                    for (i, xv) in x.iter().enumerate() {
                        a = _mm256_dpbusd_epi32(a, *xv, _mm256_set1_epi32(wp.add(i).read()));
                    }
                    let sx = _mm256_mul_ps(_mm256_set1_ps(u[k].s[g]), xsv);
                    sum[k] = _mm256_add_ps(sum[k], _mm256_mul_ps(sx, _mm256_cvtepi32_ps(a)));
                }
            }
            if has_min {
                for g in b * bs / 16..(b + 1) * bs / 16 {
                    let xhv = _mm256_loadu_ps(xh.add((e0 / 16 + g) * L));
                    for k in 0..R {
                        sum[k] = _mm256_add_ps(sum[k], _mm256_mul_ps(_mm256_set1_ps(u[k].m[g]), xhv));
                    }
                }
            }
            for k in 0..R {
                acc[k] = _mm256_add_ps(acc[k], sum[k]);
            }
        }
        e0 += nb * bs;
    }
    for k in 0..R {
        let mut o = [0f32; L];
        _mm256_storeu_ps(o.as_mut_ptr(), acc[k]);
        for (j, c) in (c0..c1).enumerate() {
            *y.add(c * ys + r + k) = o[j];
        }
    }
}

/// Stores `q[i] as f32 * s` for 16 int8 values.
#[inline(always)]
unsafe fn st16(o: *mut f32, q: *const i8, s: __m256) {
    for k in 0..2 {
        let v = _mm256_cvtepi8_epi32(_mm_loadl_epi64(q.add(8 * k) as *const __m128i));
        _mm256_storeu_ps(o.add(8 * k), _mm256_mul_ps(s, _mm256_cvtepi32_ps(v)));
    }
}

/// Expand a tile of 256 signed codes or unsigned codes centered at
/// `center`. Scales and optional affine offsets repeat every 16 weights.
#[inline(always)]
unsafe fn expand_256<const MIN: bool>(out: *mut f32, w: [__m512i; 4], sc: __m512, center: i8, bias: Option<__m512>) {
    let center = _mm512_set1_epi8(center);
    let mut scales = [0f32; 16];
    let mut offsets = [0f32; 16];
    _mm512_storeu_ps(scales.as_mut_ptr(), sc);
    if let Some(mn) = bias {
        _mm512_storeu_ps(offsets.as_mut_ptr(), mn);
    }
    for (j, pair) in w.iter().enumerate() {
        let v = _mm512_sub_epi8(*pair, center);
        let groups = [
            _mm512_castsi512_si128(v),
            _mm512_extracti32x4_epi32::<1>(v),
            _mm512_extracti32x4_epi32::<2>(v),
            _mm512_extracti32x4_epi32::<3>(v),
        ];
        for (k, g) in groups.into_iter().enumerate() {
            let group = 4 * j + k;
            let codes = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(g));
            let mut y = _mm512_mul_ps(codes, _mm512_set1_ps(scales[group]));
            if bias.is_some() {
                let m = _mm512_set1_ps(offsets[group]);
                y = if MIN { _mm512_sub_ps(y, m) } else { _mm512_add_ps(y, m) };
            }
            _mm512_storeu_ps(out.add(16 * group), y);
        }
    }
}

/// Look up the sixteen low codes as floats. For the five-bit types
/// the packed high bits are already two masks in output order. Add
/// their contribution before applying each block's scale and bias.
#[inline(always)]
unsafe fn expand_b32<const BYTES: usize, const AFFINE: bool>(row: &[u8], out: *mut f32, levels: __m512) {
    for (i, b) in row.as_chunks::<BYTES>().0.iter().enumerate() {
        let d = _mm512_set1_ps(f16at(b, 0));
        let m = if AFFINE { _mm512_set1_ps(f16at(b, 2)) } else { _mm512_setzero_ps() };
        let packed = _mm_loadu_si128(b.as_ptr().add(BYTES - 16).cast());
        let v = _mm512_cvtepu8_epi32(packed);
        for (j, ix) in [(0, v), (16, _mm512_srli_epi32::<4>(v))] {
            let mut q = _mm512_permutexvar_ps(ix, levels);
            if BYTES >= 22 {
                let h = BYTES - 20 + j / 8;
                let high = u16::from_le_bytes([b[h], b[h + 1]]);
                q = _mm512_mask_add_ps(q, high, q, _mm512_set1_ps(16.0));
            }
            let y = _mm512_mul_ps(q, d);
            _mm512_storeu_ps(out.add(32 * i + j), if AFFINE { _mm512_add_ps(y, m) } else { y });
        }
    }
}

/// # Safety
/// AVX-512F, AVX2 and F16C. Whole 32-weight blocks of a format
/// accepted by b32_kind, with room in out for every weight.
#[target_feature(enable = "avx512f,avx2,f16c")]
unsafe fn dequant_b32(kind: GgmlType, row: &[u8], out: *mut f32) {
    use GgmlType::*;
    let unsigned = _mm512_setr_ps(0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15.);
    match kind {
        Q4_0 => expand_b32::<18, false>(row, out, _mm512_sub_ps(unsigned, _mm512_set1_ps(8.))),
        Q4_1 => expand_b32::<20, true>(row, out, unsigned),
        Q5_0 => expand_b32::<22, false>(row, out, _mm512_sub_ps(unsigned, _mm512_set1_ps(16.))),
        Q5_1 => expand_b32::<24, true>(row, out, unsigned),
        IQ4_NL => {
            let table = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr().cast());
            expand_b32::<18, false>(row, out, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(table)));
        }
        _ => unreachable!(),
    }
}

/// Unpack 256 weights at a time for the float prompt kernel.
/// # Safety
/// AVX-512F and BW, AVX2 and F16C. Whole tiles of a supported
/// format, with room in out for every weight.
#[target_feature(enable = "avx512f,avx512bw,avx2,f16c")]
unsafe fn dequant_wide(kind: GgmlType, row: &[u8], out: *mut f32) {
    use GgmlType::*;
    // Keep each unpacker within this target-feature function.
    macro_rules! tiles {
        ($n:expr,$center:expr, |$b:ident| $unpack:expr) => {
            for (i, $b) in row.as_chunks::<$n>().0.iter().enumerate() {
                let (w, s) = $unpack;
                expand_256::<false>(out.add(i * QK_K), w, s, $center, None);
            }
        };
    }
    macro_rules! affine {
        ($n:expr, |$b:ident| $unpack:expr) => {
            for (i, $b) in row.as_chunks::<$n>().0.iter().enumerate() {
                let (w, s, mn) = $unpack;
                expand_256::<true>(out.add(i * QK_K), w, s, 0, Some(mn));
            }
        };
    }
    match kind {
        Q2_K => affine!(84, |b| q2_block(b, false)),
        Q4_K => affine!(144, |b| q4k_block::<false>(b.as_ptr())),
        Q5_K => affine!(176, |b| q4k_block::<true>(b.as_ptr())),
        Q8_0 => {
            for (i, b) in row.as_chunks::<34>().0.iter().enumerate() {
                let d = _mm512_set1_ps(f16at(b, 0));
                for j in [0, 16] {
                    let v = _mm_loadu_si128(b.as_ptr().add(2 + j).cast());
                    let c = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v));
                    _mm512_storeu_ps(out.add(i * 32 + j), _mm512_mul_ps(c, d));
                }
            }
        }
        Q3_K => tiles!(110, 4, |b| q3_block(b, false)),
        Q6_K => tiles!(210, 32, |b| q6_block(b, false)),
        IQ4_XS => tiles!(136, -128, |b| iq4xs_block::<1>(b)),
        MXFP4 => tiles!(136, 0, |b| {
            let (w, s) = mx_block(b.as_ptr(), 0);
            (w, per16(s))
        }),
        NVFP4 => tiles!(144, 0, |b| nvfp4_block(b)),
        _ => unreachable!(),
    }
}

/// Whether [`dequant_row`] handles `kind`.
fn dequant_kind(kind: GgmlType) -> bool {
    use GgmlType::*;
    matches!(
        kind,
        Q4_0 | Q4_1
            | Q5_0
            | Q5_1
            | Q8_0
            | IQ4_NL
            | MXFP4
            | NVFP4
            | Q2_K
            | Q3_K
            | Q4_K
            | Q5_K
            | Q6_K
            | IQ4_XS
            | IQ2_XXS
            | IQ2_XS
            | IQ2_S
            | IQ3_XXS
            | IQ3_S
            | IQ1_S
            | IQ1_M
            | Q1_0
            | Q2_0
            | PQ2_0
            | TQ1_0
            | TQ2_0
            | PTQ1_0
    )
}

/// Dequantizes one row of `n` elements into `out`, bit-identical to `dequantize_row`; false if
/// `kind` has no AVX2 version (nothing is written).
///
/// # Safety
/// The CPU has AVX2, FMA and F16C (`simd::avx2()`); `row` holds `n` elements of `kind` and `out` has room for them.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dequant_row(kind: GgmlType, row: &[u8], n: usize, out: *mut f32) -> bool {
    if !dequant_kind(kind) {
        return false;
    }
    let (bs, ts) = (kind.block_size(), kind.type_size());
    debug_assert_eq!(row.len(), n / bs * ts);
    // The direct float lookup needs only AVX-512F, even for a single
    // 32-weight block. Keep the AVX2 fallback for OXINFER_B32=0.
    if b32_kind(kind) && b32_on() && crate::kernels::simd::avx512() {
        dequant_b32(kind, row, out);
        return true;
    }
    // These extra formats benefit from wider float expansion.
    // The shorter AVX2 sequence is already efficient for int8 output.
    let float_only = matches!(
        kind,
        GgmlType::Q8_0 | GgmlType::Q2_K | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K
    );
    if wide_unpack(kind, row) || (float_only && crate::kernels::i8gemm::available()) {
        dequant_wide(kind, row, out);
        return true;
    }
    if grid_unpack(kind) {
        dequant_grid(kind, row, out);
        return true;
    }
    let mut q = Q([0i8; QK_K]);
    let mut s = [0f32; 16];
    let mut m = [0f32; 16];
    for (bi, blk) in row.chunks_exact(ts).enumerate() {
        unpack(kind, blk, &mut q.0, &mut s, &mut m);
        let o = out.add(bi * bs);
        if matches!(kind, GgmlType::Q4_1 | GgmlType::Q5_1) {
            // Restore the unsigned code, keeping the raw F16 bias.
            let center = _mm256_set1_epi32(if kind == GgmlType::Q4_1 { 8 } else { 16 });
            let scale = _mm256_set1_ps(s[0]);
            let bias = _mm256_set1_ps(f16at(blk, 2));
            for i in [0, 8, 16, 24] {
                let v = _mm256_cvtepi8_epi32(_mm_loadl_epi64(q.0.as_ptr().add(i).cast()));
                let code = _mm256_cvtepi32_ps(_mm256_add_epi32(v, center));
                _mm256_storeu_ps(o.add(i), _mm256_add_ps(_mm256_mul_ps(code, scale), bias));
            }
        } else if kind == GgmlType::Q2_K {
            let min = f16at(blk, 82);
            for g in 0..16 {
                let d = _mm256_set1_ps(s[g]);
                let m = _mm256_set1_ps(min * (blk[g] >> 4) as f32);
                for at in [16 * g, 16 * g + 8] {
                    let v = _mm256_cvtepi8_epi32(_mm_loadl_epi64(q.0.as_ptr().add(at).cast()));
                    let f = _mm256_cvtepi32_ps(_mm256_add_epi32(v, _mm256_set1_epi32(2)));
                    _mm256_storeu_ps(o.add(at), _mm256_sub_ps(_mm256_mul_ps(d, f), m));
                }
            }
        } else if matches!(kind, GgmlType::Q4_K | GgmlType::Q5_K) {
            // The reference formula is `d * sc * v - min * mn` on the unsigned value `v`.
            let min = f16at(blk, 2);
            let off = _mm256_set1_epi32(if kind == GgmlType::Q5_K { 16 } else { 8 });
            for g in 0..8 {
                let (d1, m1) = (
                    _mm256_set1_ps(s[2 * g]),
                    _mm256_set1_ps(min * scale_min_k4(g, &blk[4..16]).1 as f32),
                );
                for k in 0..4 {
                    let at = 32 * g + 8 * k;
                    let v = _mm256_cvtepi8_epi32(_mm_loadl_epi64(q.0.as_ptr().add(at) as *const __m128i));
                    let f = _mm256_cvtepi32_ps(_mm256_add_epi32(v, off));
                    _mm256_storeu_ps(o.add(at), _mm256_sub_ps(_mm256_mul_ps(d1, f), m1));
                }
            }
        } else {
            for g in 0..bs / 16 {
                st16(o.add(16 * g), q.0.as_ptr().add(16 * g), _mm256_set1_ps(s[g]));
            }
        }
    }
    true
}

/// `(sc16, min32)` of `kind`'s rows for the int8 prefill GEMM (`kernels::I8Layout` as x86-64
/// reads it: whether the f32 scales differ within a block of 32, and whether the rows have
/// offsets, per 16 inputs when both are set: Q2_K); None if `kind` has none there.
pub(super) fn i8_layout(kind: GgmlType) -> Option<(bool, bool)> {
    use GgmlType::*;
    Some(match kind {
        Q8_0 | Q4_0 | IQ4_NL | MXFP4 | Q5_0 | IQ4_XS | IQ2_XXS | IQ3_XXS | IQ3_S | IQ1_S | Q1_0 | Q2_0 | PQ2_0 | TQ1_0 | TQ2_0 | PTQ1_0 => {
            (false, false)
        }
        Q4_1 | Q5_1 | Q4_K | Q5_K => (false, true),
        Q6_K | Q3_K | IQ2_XS | IQ2_S | IQ1_M | NVFP4 => (true, false),
        Q2_K => (true, true),
        _ => return None,
    })
}

/// Whole blocks of one row of `kind` (`blocks`) for the int8 prefill GEMM: their int8 values at
/// `q`, one scale per 16 inputs at `s` and, for the kinds with offsets, one offset per 16 at `m`
/// (`decode_i8`'s values).
///
/// # Safety
/// The CPU has AVX2, FMA and F16C; `kind` has an [`i8_layout`]; the pointers have room.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn unpack_cols_i8(kind: GgmlType, blocks: &[u8], q: *mut i8, s: *mut f32, m: *mut f32) {
    use GgmlType::*;
    if wide_unpack(kind, blocks) {
        return unpack_wide(kind, blocks, q, s, m);
    }
    if grid_unpack(kind) {
        return unpack_grid(kind, blocks, q, s);
    }
    // A loop per usual format, as [`unpack_blocks`]: a short prompt's GEMM spends more time
    // unpacking the rows than multiplying them.
    macro_rules! of {
        ($($k:ident)*) => {
            match kind {
                $($k => unpack_cols_of($k, blocks, q, s, m),)*
                k => unpack_cols_of(k, blocks, q, s, m),
            }
        };
    }
    of!(Q8_0 Q4_0 Q4_1 Q5_0 Q5_1 Q2_K Q3_K Q4_K Q5_K Q6_K IQ4_XS IQ4_NL IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ1_S IQ1_M MXFP4 NVFP4)
}

#[inline(always)]
unsafe fn unpack_cols_of(kind: GgmlType, blocks: &[u8], q: *mut i8, s: *mut f32, m: *mut f32) {
    let (bs, ts) = (kind.block_size(), kind.type_size());
    let nb = blocks.len() / ts;
    let mut bq = Q([0i8; QK_K]);
    let mut bsc = [0f32; 16];
    let mut bm = [0f32; 16];
    for (bi, blk) in blocks.chunks_exact(ts).enumerate() {
        // Straight into the destination while a whole super-block's arrays fit there (the
        // unpackers take them whole; what they write past the block, later blocks overwrite).
        let has_min = if bi * bs + QK_K <= nb * bs {
            unpack(
                kind,
                blk,
                &mut *(q.add(bi * bs) as *mut [i8; QK_K]),
                &mut *(s.add(bi * bs / 16) as *mut [f32; 16]),
                &mut bm,
            )
        } else {
            let has_min = unpack(kind, blk, &mut bq.0, &mut bsc, &mut bm);
            std::ptr::copy_nonoverlapping(bq.0.as_ptr(), q.add(bi * bs), bs);
            std::ptr::copy_nonoverlapping(bsc.as_ptr(), s.add(bi * bs / 16), bs / 16);
            has_min
        };
        if has_min {
            std::ptr::copy_nonoverlapping(bm.as_ptr(), m.add(bi * bs / 16), bs / 16);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{dequantize_row, dot_row_generic, random_blocks};
    use super::*;
    use crate::kernels::simd::cpu_has_avx2;

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed >> 33
    }

    fn skip() -> bool {
        if !cpu_has_avx2() {
            eprintln!("skipped: this CPU has no AVX2 + FMA");
        }
        !cpu_has_avx2()
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn unpack_avx2(kind: GgmlType, b: &[u8], q: &mut [i8; QK_K], s: &mut [f32; 16], m: &mut [f32; 16]) -> bool {
        unpack(kind, b, q, s, m)
    }

    /// Random blocks plus blocks of all-zero and all-one payload bits (every nibble, 2-bit field
    /// and high bit at its extremes), with the fields `random_blocks` keeps sane left alone.
    fn blocks(kind: GgmlType, seed: &mut u64) -> Vec<u8> {
        let ts = kind.type_size();
        let mut v = random_blocks(kind, 24, seed);
        for (i, fill) in [(0usize, 0x00u8), (1, 0xFF), (2, 0x0F), (3, 0xF0), (4, 0x55), (5, 0xAA)] {
            let sane = random_blocks(kind, 1, seed);
            let b = &mut v[i * ts..(i + 1) * ts];
            b.fill(fill);
            // Restore the f16 / exponent scale fields from a sane block.
            let r = match kind {
                GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q4_K | GgmlType::Q5_K => 0..4,
                GgmlType::Q2_K => 80..84,
                GgmlType::Q3_K => 108..110,
                GgmlType::Q6_K => 208..210,
                GgmlType::IQ1_M => 48..56,
                GgmlType::MXFP4 => 0..1,
                GgmlType::TQ1_0 => 52..54,
                GgmlType::TQ2_0 => 64..66,
                GgmlType::PTQ1_0 => 26..28,
                _ => 0..2,
            };
            b[r.clone()].copy_from_slice(&sane[r]);
        }
        v
    }

    #[test]
    fn avx2_mxfp4_exponents_match_decode() {
        if skip() {
            return;
        }
        let (mut q, mut s, mut m) = ([0i8; QK_K], [0f32; 16], [0f32; 16]);
        for e in 0..=255u8 {
            let mut b = [0u8; 17];
            b[0] = e;
            // SAFETY: checked AVX2, one complete MXFP4 block.
            unsafe { unpack_avx2(GgmlType::MXFP4, &b, &mut q, &mut s, &mut m) };
            assert_eq!([s[0].to_bits(), s[1].to_bits()], [e8m0_half(e).to_bits(); 2]);
        }
    }

    /// The vector unpackers give `decode_i8`'s int8 values, scales and offsets bit for bit.
    #[test]
    fn avx2_unpack_matches_decode_i8() {
        if skip() {
            return;
        }
        for kind in GgmlType::ALL.into_iter().chain([GgmlType::NVFP4]).filter(|k| !k.is_float()) {
            let mut seed = 400 + kind.id() as u64;
            let bs = kind.block_size();
            for (bi, blk) in blocks(kind, &mut seed).chunks_exact(kind.type_size()).enumerate() {
                let (mut q, mut s, mut m) = ([0i8; QK_K], [0f32; 16], [0f32; 16]);
                let (mut qa, mut sa, mut ma) = ([0i8; QK_K], [0f32; 16], [0f32; 16]);
                let want = decode_i8(kind, blk, &mut q[..bs], &mut s[..bs / 16], &mut m[..bs / 16]);
                let got = unsafe { unpack_avx2(kind, blk, &mut qa, &mut sa, &mut ma) };
                assert_eq!(got, want, "{kind}");
                assert_eq!(qa[..bs], q[..bs], "{kind} block {bi}: values");
                let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&sa[..bs / 16]), bits(&s[..bs / 16]), "{kind} block {bi}: scales");
                if want {
                    assert_eq!(bits(&ma[..bs / 16]), bits(&m[..bs / 16]), "{kind} block {bi}: offsets");
                }
                // Nothing beyond the block is touched.
                assert!(
                    qa[bs..].iter().all(|&v| v == 0) && sa[bs / 16..].iter().all(|&v| v == 0.0),
                    "{kind}"
                );
            }
        }
    }

    /// Every quantized type, 1..=8 tokens (the column groups of multi-token passes), odd row
    /// ranges and block counts: the AVX2 rows are bit-identical to the portable kernel's.
    #[test]
    fn avx2_rows_match_portable_bit_for_bit() {
        if skip() {
            return;
        }
        let n_out = 9usize;
        for kind in GgmlType::ALL.into_iter().chain([GgmlType::NVFP4]).filter(|k| !k.is_float()) {
            // Block-of-32 formats get a block count that is not a multiple of 4 or 8.
            let n_in = if kind.block_size() != 32 { 3 * QK_K } else { 2 * QK_K + 96 };
            let mut seed = 500 + kind.id() as u64;
            let mut raw = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
            let ext = blocks(kind, &mut seed);
            raw[..ext.len()].copy_from_slice(&ext);
            let m = GgufMatrix::from_bytes(kind, &raw, n_out, n_in).unwrap();
            let t = 8usize;
            // Activations with whole blocks at +-full scale (int8 +-127: the largest products).
            let x: Vec<f32> = (0..t * n_in)
                .map(|i| match (i / 32) % 5 {
                    0 => 1.0,
                    1 => -1.0,
                    _ => (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0,
                })
                .collect();
            let xa = crate::quant::quantize_act(&x, t, n_in);
            macro_rules! go {
                ($($TC:literal),*) => {$(
                    for c0 in [0usize, t - $TC] {
                        let act = Act::new(&xa, c0);
                        let mut want = vec![0f32; $TC * n_out];
                        for r in 0..n_out {
                            let o = unsafe { dot_row_generic::<$TC>(kind, m.row(r), &act) };
                            for c in 0..$TC {
                                want[c * n_out + r] = o[c];
                            }
                        }
                        let mut got = vec![0f32; $TC * n_out];
                        unsafe {
                            rows::<$TC>(&m, &act, got.as_mut_ptr(), n_out, 0, 3);
                            rows::<$TC>(&m, &act, got.as_mut_ptr(), n_out, 3, n_out);
                        }
                        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                        assert_eq!(bits(&got), bits(&want), "{kind} TC={} c0={c0}", $TC);
                        // Exercise both four-row kernels even if dispatch
                        // chose a wider one. Reuse the scratch across formats.
                        FOUR_ROWS.with(|scratch| {
                            let mut scratch = scratch.borrow_mut();
                            for vnni in [false, true] {
                                if vnni && !is_x86_feature_detected!("avxvnni") {
                                    continue;
                                }
                                let run = if vnni { batch4_vnni::<$TC> } else { batch4_avx2::<$TC> };
                                got.fill(-1.);
                                let end = unsafe { run(&m, &act, got.as_mut_ptr(), n_out, 1, n_out, &mut scratch) };
                                assert_eq!(end, n_out);
                                for c in 0..$TC {
                                    let first = c * n_out;
                                    assert_eq!(got[first], -1.);
                                    let cols = first + 1..first + n_out;
                                    assert_eq!(bits(&got[cols.clone()]), bits(&want[cols]), "{kind} TC={} c0={c0} vnni={vnni}", $TC);
                                }
                            }
                        });
                        assert!(want.iter().any(|v| *v != 0.0), "{kind}: all-zero fixture");
                    }
                )*};
            }
            go!(1, 2, 3, 4, 5, 6, 7, 8);
        }
    }

    #[test]
    fn wide_q6_rows_match_portable_bit_for_bit() {
        check_wide_rows(GgmlType::Q6_K);
        check_wide_groups(GgmlType::Q6_K);
    }

    #[test]
    fn wide_q2_q3_iq4xs_rows_match_portable_bit_for_bit() {
        for kind in [GgmlType::Q2_K, GgmlType::Q3_K, GgmlType::IQ4_XS] {
            check_wide_rows(kind);
            check_wide_groups(kind);
        }
    }

    /// The prefill unpackers and their partial-group fallback, with
    /// guards on all outputs. Include every FP4 scale byte.
    #[test]
    fn wide_unpack_matches_decode_i8() {
        use GgmlType::*;
        if !crate::kernels::i8gemm::available() {
            return;
        }
        for kind in [NVFP4, MXFP4, Q2_K, Q3_K, Q6_K, IQ4_XS, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL] {
            let (bs, ts) = (kind.block_size(), kind.type_size());
            let n = if kind == MXFP4 { 256 } else { 64 };
            let mut seed = 0x1752;
            let mut raw = random_blocks(kind, n, &mut seed);
            let mut want_q = vec![0i8; bs * n];
            let mut want_s = vec![0f32; bs * n / 16];
            let mut want_m = vec![0f32; bs * n / 16];
            for (i, blk) in raw.chunks_exact_mut(ts).enumerate() {
                if matches!(kind, NVFP4 | MXFP4) {
                    let count = if kind == NVFP4 { 4 } else { 1 };
                    for (j, x) in blk[..count].iter_mut().enumerate() {
                        *x = (count * i + j) as u8;
                    }
                }
                let has_min = decode_i8(
                    kind,
                    blk,
                    &mut want_q[i * bs..][..bs],
                    &mut want_s[i * bs / 16..][..bs / 16],
                    &mut want_m[i * bs / 16..][..bs / 16],
                );
                assert_eq!(has_min, matches!(kind, Q2_K | Q4_1 | Q5_1));
            }
            for nb in [1, 3, 4, 5, 8, 9, n] {
                let k = nb * bs;
                let mut q = vec![0x55i8; k + 256];
                let mut s = vec![f32::NAN; k / 16 + 16];
                let mut m = s.clone();
                // SAFETY: feature check above and room for all outputs.
                unsafe { unpack_cols_i8(kind, &raw[..nb * ts], q.as_mut_ptr(), s.as_mut_ptr(), m.as_mut_ptr()) };
                let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                assert_eq!(q[..k], want_q[..k], "{kind}: values");
                assert_eq!(bits(&s[..k / 16]), bits(&want_s[..k / 16]), "{kind}: scales");
                let end = if matches!(kind, Q2_K | Q4_1 | Q5_1) { k / 16 } else { 0 };
                assert_eq!(bits(&m[..end]), bits(&want_m[..end]), "{kind}: offsets");
                assert!(q[k..].iter().all(|&v| v == 0x55));
                assert!(s[k / 16..].iter().chain(&m[end..]).all(|v| v.is_nan()));
            }
        }
    }

    #[test]
    fn wide_nvfp4_rows_match_portable_bit_for_bit() {
        check_wide_rows(GgmlType::NVFP4);
        check_wide_groups(GgmlType::NVFP4);
        if !crate::kernels::i8gemm::available() {
            return;
        }
        // Exercise every scale byte in both layouts, including the
        // special zero, subnormals and codes with the high bit set.
        for i in 0..16 {
            let mut raw = [0u8; 4 * 36];
            let expected = std::array::from_fn(|j| {
                let value = 16 * i + j;
                raw[36 * (j / 4) + j % 4] = value as u8;
                ue4m3_half_table()[value].to_bits()
            });
            let mut have = [[0f32; 16]; 2];
            // SAFETY: available checked above and four complete blocks.
            unsafe { read_scales(&raw, &mut have) };
            for scales in have {
                assert_eq!(scales.map(f32::to_bits), expected);
            }
        }
        #[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
        unsafe fn read_scales(b: &[u8; 4 * 36], v: &mut [[f32; 16]; 2]) {
            _mm512_storeu_ps(v[0].as_mut_ptr(), nvfp4_block(b).1);
            _mm512_storeu_ps(v[1].as_mut_ptr(), nvfp4_columns(b).1);
        }
    }

    #[test]
    fn wide_mxfp4_rows_match_portable_bit_for_bit() {
        check_wide_rows(GgmlType::MXFP4);
        check_wide_groups(GgmlType::MXFP4);
        if !crate::kernels::i8gemm::available() {
            return;
        }
        let mut raw = [0u8; 8 * 17];
        for i in 0..32 {
            let expected = std::array::from_fn(|j| {
                let e = (8 * i + j) as u8;
                raw[j * 17] = e;
                e8m0_half(e).to_bits()
            });
            // SAFETY: AVX2 checked by `available`. Eight whole blocks.
            let mut have = [0f32; 8];
            unsafe { read_scales(&raw, &mut have) };
            assert_eq!(have.map(f32::to_bits), expected);
        }
        #[target_feature(enable = "avx2")]
        unsafe fn read_scales(b: &[u8; 8 * 17], v: &mut [f32; 8]) {
            _mm256_storeu_ps(v.as_mut_ptr(), mx_scales(b.as_ptr()));
        }
    }

    #[test]
    fn q8_single_group_handles_every_row_remainder() {
        if !crate::kernels::i8gemm::available() {
            return;
        }
        // Exercise a full prefetch distance, all four remainders and
        // untouched output rows on both sides of the assigned range.
        const ROWS: usize = 4 * (PF_ROWS + 2) + 1;
        let kind = GgmlType::Q8_0;
        let raw = random_blocks(kind, ROWS * 8, &mut 733);
        let m = GgufMatrix::from_bytes(kind, &raw, ROWS, QK_K).unwrap();
        let input: Vec<f32> = (0..QK_K).map(|i| (i % 31) as f32 - 15.0).collect();
        let xa = crate::quant::quantize_act_with(&input, 1, QK_K, true, false);
        let x = Act::new(&xa, 0);
        for start in 1..=4 {
            let mut got = [f32::NAN; ROWS];
            // SAFETY: one complete activation, all outputs and VNNI checked above.
            unsafe { rows::<1>(&m, &x, got.as_mut_ptr(), 0, start, ROWS - 1) };
            for (r, v) in got.into_iter().enumerate() {
                if (start..ROWS - 1).contains(&r) {
                    // SAFETY: the same complete activation and a full Q8_0 row.
                    let [expected] = unsafe { dot_row_generic::<1>(kind, m.row(r), &x) };
                    assert_eq!(v.to_bits(), expected.to_bits(), "start {start}, row {r}");
                } else {
                    assert!(v.is_nan());
                }
            }
        }
    }

    #[test]
    fn wide_q8_rows_match_portable_bit_for_bit() {
        check_wide_rows(GgmlType::Q8_0);
        check_wide_groups(GgmlType::Q8_0);
        if !crate::kernels::i8gemm::available() {
            return;
        }
        // Visit every signed byte and make each scale distinguishable.
        let mut raw = [0u8; 8 * 34 + 1];
        let mut expected = [[0u8; 64]; 4];
        for (j, block) in raw[1..].as_chunks_mut::<34>().0.iter_mut().enumerate() {
            block[..2].copy_from_slice(&(0x3800 + j as u16).to_le_bytes());
            for (k, byte) in block[2..].iter_mut().enumerate() {
                let i = 32 * j + k;
                *byte = i as u8;
                expected[i / 64][i % 64] = *byte ^ 128;
            }
        }
        let mut actual = [[0u8; 64]; 4];
        let mut scales = [0f32; 8];
        // SAFETY: available checked above, with eight complete blocks.
        unsafe { read(&raw[1..], &mut actual, &mut scales) };
        assert_eq!(actual, expected);
        assert_eq!(scales, std::array::from_fn(|i| 0.5 + i as f32 / 2048.0));

        #[target_feature(enable = "avx512f,avx512bw,avx2,f16c")]
        unsafe fn read(raw: &[u8], dst: &mut [[u8; 64]; 4], scales: &mut [f32; 8]) {
            let (w, s) = q8_block(raw.as_ptr());
            for (v, out) in w.into_iter().zip(dst) {
                _mm512_storeu_si512(out.as_mut_ptr().cast(), v);
            }
            _mm256_storeu_ps(scales.as_mut_ptr(), s);
        }
    }

    #[test]
    fn block32_permutations_pick_each_header_and_code() {
        for h in 1..=4 {
            let idx = b32_indices(h);
            let words = 8 + h;
            let middle = b32_middle(h);
            let last = 8 * words - 32;
            let pick = |i: u16, a, b| if i < 32 { a + i as usize } else { b + i as usize - 32 };
            for (pair, (a, b)) in [(0, 0), (0, middle), (middle, last), (last, last)].into_iter().enumerate() {
                for (lane, &i) in idx[pair].iter().enumerate() {
                    let block = 2 * pair + lane / 16;
                    assert_eq!(pick(i, a, b), block * words + h + lane % 8);
                }
            }
            if h == 1 {
                assert_eq!(&idx[4][..8], &[0, 9, 18, 27, 36, 45, 54, 63]);
                assert!(idx[2].iter().all(|&i| i < 32));
            }
            let header = |lane| {
                if h != 1 && (0xf000_c0c0u32 >> lane) & 1 != 0 {
                    last + idx[5][lane] as usize
                } else {
                    pick(idx[4][lane], 0, middle)
                }
            };
            for row in 0..8 {
                assert_eq!(header(row), row * words);
                if h == 2 || h == 4 {
                    assert_eq!(header(8 + row), row * words + 1);
                }
                if h >= 3 {
                    assert_eq!(header(16 + 2 * row), row * words + h - 2);
                    assert_eq!(header(17 + 2 * row), row * words + h - 1);
                }
            }
        }
    }

    #[test]
    fn wide_block32_rows_match_portable_bit_for_bit() {
        use GgmlType::*;
        for kind in [Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL] {
            check_wide_rows(kind);
            check_wide_groups(kind);
        }
    }

    #[test]
    fn wide_iq3_rows_match_portable_bit_for_bit() {
        for kind in [GgmlType::IQ3_XXS, GgmlType::IQ3_S] {
            check_wide_rows(kind);
            check_wide_groups(kind);
        }
    }

    #[test]
    fn wide_grid_rows_match_portable_bit_for_bit() {
        use GgmlType::*;
        for kind in [IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M] {
            check_wide_rows(kind);
            check_wide_groups(kind);
        }
    }

    /// The unpackers of the grid formats and IQ3 in registers ([`unpack_grid`]: the lanes of
    /// several tokens, the int8 prompt GEMM) give `decode_i8`'s values and scales bit for bit,
    /// for odd and even block counts (two blocks per lookup).
    #[test]
    fn grid_unpack_matches_decode_i8() {
        use GgmlType::*;
        for kind in [IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M, IQ3_XXS, IQ3_S] {
            if !grid_unpack(kind) {
                eprintln!("skipped: no AVX-512 VBMI");
                return;
            }
            let ts = kind.type_size();
            let mut seed = 900 + kind.id() as u64;
            let mut raw = blocks(kind, &mut seed);
            if matches!(kind, IQ3_XXS | IQ3_S) {
                // Every IQ3 entry, including both halves of the IQ3_S
                // grid and its separate high bits. Keep the random signs.
                let mut all = random_blocks(kind, 8, &mut seed);
                for (b, block) in all.chunks_exact_mut(ts).enumerate() {
                    for j in 0..64 {
                        let index = (64 * b + j) * 173 % 512;
                        block[2 + j] = index as u8;
                        if kind == IQ3_S {
                            let high = &mut block[66 + j / 8];
                            *high = (*high & !(1 << (j % 8))) | ((index >> 8) as u8) << (j % 8);
                        }
                    }
                }
                raw.extend_from_slice(&all);
            }
            if kind == IQ1_M {
                // Exercise every split in the compressed IQ1 high plane.
                // An odd stride permutes all 2048 indices across lanes.
                let mut all = random_blocks(kind, 64, &mut seed);
                for (b, block) in all.chunks_exact_mut(ts).enumerate() {
                    for j in 0..32 {
                        let index = (32 * b + j) * 173 % 2048;
                        block[j] = index as u8;
                        let high = &mut block[32 + j / 2];
                        let shift = 4 * (j % 2);
                        *high = (*high & !(7 << shift)) | ((index >> 8) as u8) << shift;
                    }
                }
                raw.extend_from_slice(&all);
            }
            for nb in [1, 2, 7, raw.len() / ts] {
                let mut want_q = vec![0i8; nb * QK_K];
                let mut want_s = vec![0f32; nb * 16];
                let mut mn = [0f32; 16];
                for b in 0..nb {
                    let has_min = decode_i8(
                        kind,
                        &raw[b * ts..(b + 1) * ts],
                        &mut want_q[b * QK_K..(b + 1) * QK_K],
                        &mut want_s[b * 16..(b + 1) * 16],
                        &mut mn,
                    );
                    assert!(!has_min);
                }
                let mut q = vec![0x55i8; nb * QK_K];
                let mut s = vec![f32::NAN; nb * 16];
                // SAFETY: `grid_unpack` above; the outputs have room for `nb` blocks.
                unsafe { unpack_grid(kind, &raw[..nb * ts], q.as_mut_ptr(), s.as_mut_ptr()) };
                assert_eq!(q, want_q, "{kind} {nb} blocks: values");
                let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&s), bits(&want_s), "{kind} {nb} blocks: scales");
            }
        }
    }

    /// The VNNI row kernels ([`rows_b32`], [`rows_scaled`], [`rows_q2`], [`rows_iq3`], [`rows_grid`]) on column groups of 2 to 8
    /// tokens (several tokens' decoding).
    fn check_wide_groups(kind: GgmlType) {
        if !crate::kernels::i8gemm::available()
            || (b32_kind(kind) && !b32_on())
            || (matches!(kind, GgmlType::IQ3_XXS | GgmlType::IQ3_S) && !iq3_on())
            || (grid_k(kind).is_some() && !grid_on())
        {
            return;
        }
        check_width(kind, 3 * QK_K);
    }

    #[test]
    fn wide_groups_with_partial_last_group() {
        use GgmlType::*;
        if !crate::kernels::i8gemm::available() {
            return;
        }
        for kind in [Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, Q8_0, MXFP4] {
            for blocks in 1..8 {
                check_width(kind, QK_K + blocks * QBLOCK);
            }
            check_width(kind, 1152);
        }
    }

    fn check_width(kind: GgmlType, n: usize) {
        let mut seed = 211;
        let raw = random_blocks(kind, 11 * n / kind.block_size(), &mut seed);
        let m = GgufMatrix::from_bytes(kind, &raw, 11, n).unwrap();
        let input: Vec<f32> = (0..9 * n)
            .map(|i| match (i / 16) % 5 {
                0 => 1.0,
                1 => -1.0,
                _ => (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0,
            })
            .collect();
        let xa = crate::quant::quantize_act_with(&input, 9, n, true, false);
        let x = Act::new(&xa, 1);
        let mut want = [0f32; 8 * 11];
        // SAFETY: feature check above; eight activation rows from row 1 of nine.
        unsafe {
            for r in 0..11 {
                for (c, v) in dot_row_generic::<8>(kind, m.row(r), &x).into_iter().enumerate() {
                    want[c * 11 + r] = v;
                }
            }
        }
        macro_rules! check {
            ($TC:literal) => {{
                let mut got = [f32::NAN; 8 * 11];
                // The odd last row of the first task must not write
                // into the second task's range.
                // SAFETY: as above; `got` holds TC rows of 11 outputs.
                unsafe { rows::<$TC>(&m, &x, got.as_mut_ptr(), 11, 0, 5) };
                for row in got.chunks_exact(11) {
                    assert!(row[5..].iter().all(|x| x.is_nan()));
                }
                // SAFETY: as above for rows 5..11.
                unsafe { rows::<$TC>(&m, &x, got.as_mut_ptr(), 11, 5, 11) };
                let k = $TC * 11;
                assert_eq!(
                    got[..k].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want[..k].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{kind} width {n} x {}",
                    $TC
                );
            }};
        }
        check!(1);
        check!(2);
        check!(3);
        check!(4);
        check!(5);
        check!(6);
        check!(7);
        check!(8);
    }

    /// The wide kernels correct unsigned dot products with a multiple
    /// of the 16-value sums. Exercise both extremes and mixed signs.
    fn check_wide_rows(kind: GgmlType) {
        if !crate::kernels::i8gemm::available() {
            return;
        }
        let mut seed = 127;
        for n in [QK_K, 3 * QK_K, 10 * QK_K, 4096] {
            let mut raw = random_blocks(kind, 13 * n / kind.block_size(), &mut seed);
            let ext = blocks(kind, &mut seed);
            let len = ext.len().min(raw.len());
            raw[..len].copy_from_slice(&ext[..len]);
            if kind == GgmlType::Q8_0 {
                // Full-scale signed weights, preserving the f16 scales.
                raw[2..34].fill(0x80);
                raw[36..68].fill(0x7f);
            }
            let m = GgufMatrix::from_bytes(kind, &raw, 13, n).unwrap();
            let input: Vec<f32> = (0..7 * n)
                .map(|i| match (i / 16) % 7 {
                    0 => 1.0,
                    1 => -1.0,
                    2 => 0.0,
                    _ => (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0,
                })
                .collect();
            let xa = crate::quant::quantize_act_with(&input, 7, n, true, false);
            let x = Act::new(&xa, 1);
            let mut want = [0f32; 6 * 15];
            let mut got = want;
            // SAFETY: feature check above, six activation rows remain. Each
            // output has room for all 13 rows with two untouched guard values.
            unsafe {
                for r in 0..13 {
                    for (c, v) in dot_row_generic::<6>(kind, m.row(r), &x).into_iter().enumerate() {
                        want[c * 15 + r] = v;
                    }
                }
                rows::<1>(&m, &x, got.as_mut_ptr(), 0, 0, 13);
                rows::<2>(&m, &x.at(1), got.as_mut_ptr().add(15), 15, 0, 13);
                rows::<3>(&m, &x.at(3), got.as_mut_ptr().add(45), 15, 0, 5);
                rows::<3>(&m, &x.at(3), got.as_mut_ptr().add(45), 15, 5, 13);
            }
            assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits), "{kind} width {n}");

            // Exercise a nonzero start, an even range and a lone row.
            // SAFETY: activation 4 is one of the six checked above.
            let mut window = [f32::NAN; 15];
            unsafe {
                rows::<1>(&m, &x.at(4), window.as_mut_ptr(), 0, 1, 11);
                rows::<1>(&m, &x.at(4), window.as_mut_ptr(), 0, 11, 12);
            }
            for (r, v) in window.into_iter().enumerate() {
                let expected = if (1..12).contains(&r) { want[4 * 15 + r] } else { f32::NAN };
                assert_eq!(v.to_bits(), expected.to_bits(), "{kind} width {n}, row {r}");
            }
        }
    }

    // Exercise the same target features as rows_k even when the test
    // binary itself uses the baseline target (in particular MinGW fmaf).
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn check_k_rows_avx2(m: &GgufMatrix, act: &Act, got: &mut [f32; 8 * 13]) {
        rows_k_inner::<1, false, false>(m, act, got.as_mut_ptr(), 13, 0, 13);
        rows_k_inner::<7, false, false>(m, &act.at(1), got.as_mut_ptr().add(13), 13, 0, 13);
    }

    /// Use the same Q8K activations in both kernels. Include the extremes of each
    /// weight field, activation blocks at full scale and a nonzero first row.
    #[test]
    fn k_rows_match_scalar_integer_sums_bit_for_bit() {
        if !crate::kernels::simd::avx2() {
            return;
        }
        let mut seed = 72;
        for kind in [GgmlType::Q4_K, GgmlType::Q5_K] {
            for n in [512, 3 * QK_K, 2048, 4096] {
                let mut raw = random_blocks(kind, 13 * n / QK_K, &mut seed);
                let ext = blocks(kind, &mut seed);
                raw[..ext.len()].copy_from_slice(&ext);
                let m = GgufMatrix::from_bytes(kind, &raw, 13, n).unwrap();
                let input: Vec<f32> = (0..9 * n)
                    .map(|i| match (i / QK_K) % 5 {
                        0 => 1.0,
                        1 => -1.0,
                        2 => 0.0,
                        _ => (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0,
                    })
                    .collect();
                let xa = crate::quant::quantize_act_with(&input, 9, n, false, true);
                let act = Act::new(&xa, 1);
                let x = xa.k.as_ref().unwrap();
                let five = kind == GgmlType::Q5_K;
                let mut want = [0f32; 8 * 13];
                // Accumulate each weight and its minimum in separate integer
                // sums, applying the activation sub-scale one element at a time.
                for (i, out) in want.iter_mut().enumerate() {
                    let first = (i / 13 + 1) * n;
                    for (sb, block) in m.row(i % 13).chunks_exact(kind.type_size()).enumerate() {
                        // SAFETY: AVX2/F16C checked above, full block header present.
                        let (d, dm, sc, mn) = unsafe { k_factors(block.as_ptr()) };
                        let mut sum = 0;
                        let mut offset = 0;
                        let at = first + sb * QK_K;
                        for j in 0..QK_K {
                            let g = j / 32;
                            let q = block[(if five { 48 } else { 16 }) + g / 2 * 32 + j % 32];
                            let lo = (q >> (4 * (g % 2))) & 15;
                            let hi = if five { ((block[16 + j % 32] >> g) & 1) << 4 } else { 0 };
                            let a = i32::from(x.q[at + j]) * x.s[(at + j) / 32];
                            sum += a * i32::from(lo | hi) * i32::from(sc.to_le_bytes()[g]);
                            offset += a * i32::from(mn.to_le_bytes()[g]);
                        }
                        let dx = x.d[at / QK_K];
                        *out = crate::kernels::reference_fma(sum as f32, d * dx, *out);
                        *out = crate::kernels::reference_fma(-(offset as f32), dm * dx, *out);
                    }
                }
                // SAFETY: eight activation rows remain, and the output covers
                // all 13 rows of each. The wide kernel has its own feature check.
                unsafe {
                    let mut got = [0f32; 8 * 13];
                    check_k_rows_avx2(&m, &act, &mut got);
                    assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits), "{kind} width {n} AVX2");
                    if is_x86_feature_detected!("avxvnni") {
                        got.fill(f32::NAN);
                        rows_k_vnni256::<1>(&m, &act, got.as_mut_ptr(), 13, 0, 13);
                        rows_k_vnni256::<7>(&m, &act.at(1), got.as_mut_ptr().add(13), 13, 0, 13);
                        assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits), "{kind} width {n} AVX-VNNI");
                    }
                    if crate::kernels::i8gemm::cpu_has_vnni512() {
                        got.fill(f32::NAN);
                        rows_k_wide::<3>(&m, &act, got.as_mut_ptr(), 13, 0, 13);
                        rows_k_wide::<5>(&m, &act.at(3), got.as_mut_ptr().add(3 * 13), 13, 0, 13);
                        assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits), "{kind} width {n} VNNI");
                        got.fill(f32::NAN);
                        rows_k_wide::<1>(&m, &act, got.as_mut_ptr(), 13, 0, 13);
                        rows_k_wide::<2>(&m, &act.at(1), got.as_mut_ptr().add(13), 13, 0, 13);
                        rows_k_wide::<4>(&m, &act.at(3), got.as_mut_ptr().add(3 * 13), 13, 0, 13);
                        rows_k_wide::<1>(&m, &act.at(7), got.as_mut_ptr().add(7 * 13), 13, 0, 13);
                        assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits), "{kind} width {n} VNNI short tiles");
                        got.fill(f32::NAN);
                        rows_k_wide::<8>(&m, &act, got.as_mut_ptr(), 13, 0, 13);
                        assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits), "{kind} width {n} VNNI full tile");
                        got.fill(f32::NAN);
                        // One even range, a lone row, and an odd range with a
                        // nonzero activation offset. Leave both outer rows intact.
                        rows_k_wide::<1>(&m, &act, got.as_mut_ptr(), 0, 1, 11);
                        rows_k_wide::<1>(&m, &act, got.as_mut_ptr(), 0, 11, 12);
                        rows_k_wide::<1>(&m, &act.at(1), got.as_mut_ptr().add(13), 13, 1, 12);
                        rows_k_wide::<6>(&m, &act.at(2), got.as_mut_ptr().add(2 * 13), 13, 1, 12);
                        for (i, out) in got.into_iter().enumerate() {
                            let expected = if (1..12).contains(&(i % 13)) { want[i] } else { f32::NAN };
                            assert_eq!(out.to_bits(), expected.to_bits(), "{kind} width {n} VNNI partial rows, output {i}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn wide_float_expansion_matches_portable() {
        use GgmlType::*;
        if !crate::kernels::i8gemm::available() {
            return;
        }
        let mut seed = 0x192b;
        for kind in [
            Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, MXFP4, NVFP4, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
        ] {
            let bs = kind.block_size();
            let mut raw = random_blocks(kind, 256, &mut seed);
            if matches!(kind, MXFP4 | NVFP4) {
                for (i, b) in raw.chunks_exact_mut(kind.type_size()).enumerate() {
                    b[0] = i as u8;
                }
            }
            for nb in [1, 5, 8, 16, 256] {
                let n = nb * bs;
                let blocks = &raw[..nb * kind.type_size()];
                let mut want = vec![0f32; n];
                let mut got = vec![f32::NAN; n + 1];
                dequantize_row(kind, blocks, &mut want);
                // SAFETY: AVX2 checked with VNNI and a guard element
                // follows the output for these whole blocks.
                assert!(unsafe { dequant_row(kind, blocks, n, got.as_mut_ptr()) });
                assert!(got[n].is_nan());
                for i in 0..n {
                    assert_eq!(want[i].to_bits(), got[i].to_bits(), "{kind} block count {nb} element {i}");
                }
            }
        }
    }

    #[test]
    fn block32_expansion_preserves_tiny_biases_and_tails() {
        use GgmlType::*;
        if !crate::kernels::simd::avx2() {
            return;
        }
        let mut seed = 0x264b;
        for kind in [Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL] {
            let mut raw = random_blocks(kind, 19, &mut seed);
            if matches!(kind, Q4_1 | Q5_1) {
                // A zero code with the largest finite scale and the
                // smallest positive bias. Re-centering loses the bias.
                raw[..kind.type_size()].fill(0);
                raw[..4].copy_from_slice(&[0xff, 0x7b, 1, 0]);
            }
            for nb in [1, 3, 7, 8, 16, 19] {
                let n = nb * 32;
                let blocks = &raw[..nb * kind.type_size()];
                let mut want = vec![0f32; n];
                let mut got = vec![f32::NAN; n + 1];
                dequantize_row(kind, blocks, &mut want);
                // SAFETY: AVX2 checked, whole blocks, one guard element.
                assert!(unsafe { dequant_row(kind, blocks, n, got.as_mut_ptr()) });
                assert!(got[n].is_nan());
                for i in 0..n {
                    assert_eq!(want[i].to_bits(), got[i].to_bits(), "{kind} block count {nb} element {i}");
                }
            }
        }
    }

    /// AVX2 dequantization is bit-identical to `dequantize_row` for the types it covers, and
    /// declines the others without writing.
    #[test]
    fn avx2_dequantization_matches_reference() {
        if skip() {
            return;
        }
        for kind in GgmlType::ALL.into_iter().chain([GgmlType::NVFP4]).filter(|k| !k.is_float()) {
            let mut seed = 600 + kind.id() as u64;
            let raw = blocks(kind, &mut seed);
            let n = raw.len() / kind.type_size() * kind.block_size();
            let mut got = vec![f32::NAN; n];
            let done = unsafe { dequant_row(kind, &raw, n, got.as_mut_ptr()) };
            assert_eq!(done, dequant_kind(kind), "{kind}");
            if !done {
                assert!(got.iter().all(|v| v.is_nan()), "{kind}: written without being handled");
                continue;
            }
            let mut want = vec![0f32; n];
            dequantize_row(kind, &raw, &mut want);
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{kind} element {i}: {a} vs {b}");
            }
        }
    }
}
