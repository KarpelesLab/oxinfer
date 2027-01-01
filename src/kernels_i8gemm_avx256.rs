//! AVX-VNNI prompt GEMM for 256-bit CPUs, including Intel CPUs with
//! AVX-VNNI and no AVX-512. Process full panels eight tokens at a
//! time. For one or two expert rows, pack a signed pair of tokens
//! instead and apply the unsigned bias to the weights in registers.
#![allow(unsafe_op_in_unsafe_fn)]
use super::{QBLOCK, R, T, Tile};
use crate::kernels::simd::transpose8;
use std::arch::x86_64::*;

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn quantize_group<const NP: usize, const W: usize>(
    x: *const f32,
    n_in: usize,
    tokens: usize,
    blocks: std::ops::Range<usize>,
    q: *mut u8,
    s: *mut f32,
    f: *mut f32,
    h: *mut f32,
) {
    debug_assert!(tokens <= W && (W == 2 || W == T));
    let zero = _mm256_setzero_ps();
    // Preserve the horizontal reduction order of the 512-bit kernel.
    // The caller has already combined the low and high eight inputs.
    let sum = |v: __m256| {
        let r = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let r = _mm_add_ps(r, _mm_permute_ps::<0xee>(r));
        _mm_cvtss_f32(_mm_add_ps(r, _mm_permute_ps::<0xb1>(r)))
    };
    let max = |v: __m256| {
        let r = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let r = _mm_max_ps(r, _mm_permute_ps::<0xee>(r));
        _mm_cvtss_f32(_mm_max_ps(r, _mm_permute_ps::<0xb1>(r)))
    };
    let mut quads = [[zero; W]; NP];
    for b in blocks {
        for c in 0..tokens {
            let src = x.add(c * n_in + b * 32);
            let mut e: [__m256; 4] = std::array::from_fn(|k| _mm256_loadu_ps(src.add(8 * k)));
            let mut peak = zero;
            for v in e {
                peak = _mm256_max_ps(peak, _mm256_andnot_ps(_mm256_set1_ps(-0.), v));
            }
            let peak = max(peak);
            let inv = if peak > 0. { 127. / peak } else { 0. };
            if !f.is_null() {
                *f.add(W * b + c) = sum(_mm256_add_ps(_mm256_add_ps(e[0], e[2]), _mm256_add_ps(e[1], e[3])));
            }
            if !h.is_null() {
                *h.add(W * (2 * b) + c) = sum(_mm256_add_ps(e[0], e[1]));
                *h.add(W * (2 * b + 1) + c) = sum(_mm256_add_ps(e[2], e[3]));
            }
            for (p, quad) in quads.iter_mut().enumerate() {
                let (sp, ip) = crate::kernels::i8_plane_step(peak / 127., inv, p);
                *s.add(W * (b * NP + p) + c) = sp;
                let ints: [__m256i; 4] = std::array::from_fn(|i| {
                    let scaled = _mm256_mul_ps(e[i], _mm256_set1_ps(ip));
                    let adj = _mm256_or_ps(
                        _mm256_set1_ps(crate::kernels::simd::ROUND_BIAS),
                        _mm256_and_ps(scaled, _mm256_set1_ps(-0.)),
                    );
                    let mut r = _mm256_add_ps(scaled, adj);
                    if p > 0 {
                        r = _mm256_max_ps(_mm256_min_ps(r, _mm256_set1_ps(127.)), _mm256_set1_ps(-128.));
                    }
                    if p + 1 < NP {
                        r = _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(r);
                        e[i] = _mm256_fnmadd_ps(r, _mm256_set1_ps(sp), e[i]);
                    }
                    _mm256_cvttps_epi32(r)
                });
                // Pack within each 128-bit lane, then undo that split
                // to put the 32 activation bytes in column order.
                let a = _mm256_packs_epi32(ints[0], ints[1]);
                let b = _mm256_packs_epi32(ints[2], ints[3]);
                let packed = _mm256_packs_epi16(a, b);
                let v = _mm256_permutevar8x32_epi32(packed, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
                quad[c] = _mm256_castsi256_ps(if W == 2 { v } else { _mm256_xor_si256(v, _mm256_set1_epi8(-128)) });
            }
        }
        for c in tokens..W {
            for p in 0..NP {
                *s.add(W * (b * NP + p) + c) = 0.;
            }
            if !f.is_null() {
                *f.add(W * b + c) = 0.;
            }
            if !h.is_null() {
                *h.add(W * (2 * b) + c) = 0.;
                *h.add(W * (2 * b + 1) + c) = 0.;
            }
        }
        // Transpose four-byte words as opaque lanes. Each eight-token
        // half is now ready for the kernel's 256-bit input loads.
        for (p, quad) in quads.iter().enumerate() {
            let dst = q.add((b * NP + p) * W * QBLOCK).cast::<f32>();
            if W == 2 {
                // One 128-bit lane per token. Store the low halves
                // together, then the high halves.
                _mm256_storeu_ps(dst, _mm256_permute2f128_ps::<0x20>(quad[0], quad[1]));
                _mm256_storeu_ps(dst.add(8), _mm256_permute2f128_ps::<0x31>(quad[0], quad[1]));
                continue;
            }
            for c in [0, 8] {
                let row = std::array::from_fn(|i| quad[c + i]);
                for (j, v) in transpose8(row).into_iter().enumerate() {
                    _mm256_storeu_ps(dst.add(j * T + c), v);
                }
            }
        }
    }
}
#[target_feature(enable = "avx2")]
pub(super) unsafe fn weight_bias<const GROUP: usize>(row: &[i8], bias: &mut [i32]) {
    // One SAD per 32 bytes. Gather the low words, sum to 16 bytes
    // and combine the halves for formats with one scale per 32.
    let (blocks, tail) = row.as_chunks::<128>();
    let mut out = bias.chunks_exact_mut(128 / GROUP);
    for (block, dst) in blocks.iter().zip(out.by_ref()) {
        let sums = |i: usize| {
            let v = _mm256_loadu_si256(block.as_ptr().add(32 * i).cast());
            let u = _mm256_xor_si256(v, _mm256_set1_epi8(-128));
            _mm256_castsi256_ps(_mm256_sad_epu8(u, _mm256_setzero_si256()))
        };
        let ab = _mm256_shuffle_ps::<0x88>(sums(0), sums(1));
        let cd = _mm256_shuffle_ps::<0x88>(sums(2), sums(3));
        let lo = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(ab, cd));
        let hi = _mm256_castps_si256(_mm256_shuffle_ps::<0xdd>(ab, cd));
        let neg = _mm256_sub_epi32(_mm256_set1_epi32(16 * 128), _mm256_add_epi32(lo, hi));
        if GROUP == 16 {
            let vals = _mm256_permutevar8x32_epi32(neg, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            _mm256_storeu_si256(dst.as_mut_ptr().cast(), _mm256_slli_epi32::<7>(vals));
        } else {
            let vals = _mm_add_epi32(_mm256_castsi256_si128(neg), _mm256_extracti128_si256::<1>(neg));
            _mm_storeu_si128(dst.as_mut_ptr().cast(), _mm_slli_epi32::<7>(vals));
        }
    }
    super::weight_bias_tail::<GROUP>(tail, out.into_remainder());
}
#[target_feature(enable = "avx2,avxvnni,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn kern<const NP: usize, const S16: bool, const MIN: bool>(
    tile: &Tile,
    kn: usize,
    xq: *const u8,
    xs: *const f32,
    sums: *const f32,
    f: *mut f32,
    np: usize,
    nt: usize,
) {
    // Specialize the one-plane loop. Two and three planes share a
    // kernel, adding each plane before the offsets of this block.
    let np = if NP > 0 { NP } else { np };
    let nb = kn / QBLOCK;
    for c in (0..nt).step_by(8) {
        // Four rows leave registers for the second set of 16-input
        // accumulators on formats with a scale change within a block.
        for r in (0..R).step_by(4) {
            let mut acc: [__m256; 4] = std::array::from_fn(|k| _mm256_loadu_ps(f.add((r + k) * T + c)));
            for b in 0..nb {
                for p in 0..np {
                    let i = b * np + p;
                    let s = _mm256_loadu_ps(xs.add(i * T + c));
                    let mut v = [_mm256_setzero_ps(); 4];
                    let halves = if S16 { 2 } else { 1 };
                    for h in 0..halves {
                        let mut a: [__m256i; 4] =
                            std::array::from_fn(|k| _mm256_set1_epi32(*tile.bias.as_ptr().add(((r + k) * nb + b) * halves + h)));
                        for j in 0..8 / halves {
                            let x = _mm256_loadu_si256(xq.add(((i * 8 + h * 4 + j) * T + c) * 4).cast());
                            for k in 0..4 {
                                let w = tile.q.as_ptr().add((r + k) * kn + 32 * b + 16 * h + 4 * j);
                                a[k] = _mm256_dpbusd_avx_epi32(a[k], x, _mm256_set1_epi32(std::ptr::read_unaligned(w.cast())));
                            }
                        }
                        for k in 0..4 {
                            let scale = _mm256_set1_ps(*tile.s.as_ptr().add(2 * ((r + k) * nb + b) + h));
                            v[k] = if S16 {
                                _mm256_fmadd_ps(_mm256_cvtepi32_ps(a[k]), scale, v[k])
                            } else {
                                _mm256_mul_ps(_mm256_cvtepi32_ps(a[k]), scale)
                            };
                        }
                    }
                    for k in 0..4 {
                        acc[k] = _mm256_fmadd_ps(v[k], s, acc[k]);
                    }
                }
                if MIN {
                    let halves = if S16 { 2 } else { 1 };
                    for h in 0..halves {
                        let sum = _mm256_loadu_ps(sums.add((halves * b + h) * T + c));
                        for k in 0..4 {
                            let m = _mm256_set1_ps(*tile.m.as_ptr().add(2 * ((r + k) * nb + b) + h));
                            acc[k] = _mm256_fmadd_ps(m, sum, acc[k]);
                        }
                    }
                }
            }
            for k in 0..4 {
                _mm256_storeu_ps(f.add((r + k) * T + c), acc[k]);
            }
        }
    }
}

/// Convert 8-row x 16-token accumulators back to contiguous output
/// rows. The scratch tile is padded along both axes. The destination
/// may be an unaligned subrange assigned to one worker.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn store_rows(acc: &[f32], y: *mut f32, n_out: usize, rows: usize, tokens: usize) {
    let ng = tokens.div_ceil(T);
    let nrg = rows.div_ceil(R);
    debug_assert_eq!(acc.len(), nrg * ng * R * T);
    for c in (0..tokens).step_by(8) {
        let nt = (tokens - c).min(8);
        for rg in 0..nrg {
            let a = acc.as_ptr().add((rg * ng + c / T) * R * T + c % T);
            let nr = (rows - rg * R).min(R);
            let dst = y.add(c * n_out + rg * R);
            if nt == 1 {
                for i in 0..nr {
                    *dst.add(i) = *a.add(i * T);
                }
                continue;
            }
            let tile = std::array::from_fn(|i| _mm256_loadu_ps(a.add(i * T)));
            let mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(nr as i32), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            for (i, v) in transpose8(tile).into_iter().take(nt).enumerate() {
                _mm256_maskstore_ps(dst.add(i * n_out), mask, v);
            }
        }
    }
}

/// Each accumulator holds four output rows of each token. Subtract
/// 128 times the signed input sum to cancel the bias on the weights.
/// The full kernel's order of float operations is unchanged.
#[target_feature(enable = "avx2,avxvnni,fma")]
pub(super) unsafe fn kern_short<const S16: bool, const MIN: bool>(
    tile: &Tile,
    kn: usize,
    xq: *const u8,
    xs: *const f32,
    sums: *const f32,
    f: *mut f32,
    np: usize,
) {
    let pos = _mm256_setr_epi32(0, 16, 32, 48, 1, 17, 33, 49);
    let ix = _mm_mullo_epi32(_mm_setr_epi32(0, 1, 2, 3), _mm_set1_epi32((kn / 16) as i32));
    let mut acc: [__m256; 2] = std::array::from_fn(|j| _mm256_i32gather_ps::<4>(f.add(4 * T * j), pos));
    // Sum four signed partial sums within each 128-bit lane. Two
    // pairwise reductions produce four adjacent row results.
    let pair = |a, b| {
        let (a, b) = (_mm256_castsi256_ps(a), _mm256_castsi256_ps(b));
        _mm256_add_epi32(
            _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(a, b)),
            _mm256_castps_si256(_mm256_shuffle_ps::<0xdd>(a, b)),
        )
    };
    let reduce = |v: [__m256i; 4]| pair(pair(v[0], v[1]), pair(v[2], v[3]));
    let tokens = |p: *const f32, i: usize| {
        let v = _mm_castsi128_ps(_mm_loadu_si64(p.add(2 * i).cast()));
        _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(_mm_permute_ps::<0>(v)), _mm_permute_ps::<0x55>(v))
    };
    for b in 0..kn / QBLOCK {
        let scales = |ptr: *const f32| -> [[__m256; 2]; 2] {
            std::array::from_fn(|j| {
                let p = ptr.add(2 * b + 4 * j * (kn / 16));
                let lo = _mm_i32gather_ps::<4>(p, ix);
                let hi = if S16 {
                    _mm_i32gather_ps::<4>(p.add(1), ix)
                } else {
                    _mm_setzero_ps()
                };
                [
                    _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lo), lo),
                    _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(hi), hi),
                ]
            })
        };
        let s = scales(tile.s.as_ptr());
        for plane in 0..np {
            let i = b * np + plane;
            let x: [__m256i; 2] = std::array::from_fn(|h| _mm256_loadu_si256(xq.add(i * 64 + h * 32).cast()));
            let off = _mm256_set1_epi8(-128);
            let bias = x.map(|v| _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), off, v)));
            let dot = |r: usize, h: usize| {
                let addr = tile.q.as_ptr().add(r * kn + QBLOCK * b + h * 16);
                let w = _mm256_broadcastsi128_si256(_mm_loadu_si128(addr.cast()));
                _mm256_dpbusd_avx_epi32(bias[h], _mm256_xor_si256(w, off), x[h])
            };
            let sx = tokens(xs, i);
            for j in 0..2 {
                let half = |h: usize| {
                    reduce(std::array::from_fn(|r| {
                        let row = 4 * j + r;
                        if S16 {
                            dot(row, h)
                        } else {
                            _mm256_add_epi32(dot(row, 0), dot(row, 1))
                        }
                    }))
                };
                let val = if S16 {
                    let a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(half(0)), s[j][0], _mm256_setzero_ps());
                    _mm256_fmadd_ps(_mm256_cvtepi32_ps(half(1)), s[j][1], a)
                } else {
                    _mm256_mul_ps(_mm256_cvtepi32_ps(half(0)), s[j][0])
                };
                acc[j] = _mm256_fmadd_ps(val, sx, acc[j]);
            }
        }
        if MIN {
            let m = scales(tile.m.as_ptr());
            for j in 0..2 {
                if S16 {
                    acc[j] = _mm256_fmadd_ps(m[j][0], tokens(sums, 2 * b), acc[j]);
                    acc[j] = _mm256_fmadd_ps(m[j][1], tokens(sums, 2 * b + 1), acc[j]);
                } else {
                    acc[j] = _mm256_fmadd_ps(m[j][0], tokens(sums, b), acc[j]);
                }
            }
        }
    }
    for (j, row) in acc.into_iter().enumerate() {
        let v: [f32; 8] = std::mem::transmute(row);
        for i in 0..4 {
            *f.add((j * 4 + i) * T) = v[i];
            *f.add((j * 4 + i) * T + 1) = v[i + 4];
        }
    }
}
