//! ZONOS3-Small's single-row f32-activation path. Unpack straight into
//! registers: a routed expert normally sees one row during generation,
//! so it cannot amortize a dequantized weight tile across multiple rows.

use crate::ggml::{GgmlType, GgufMatrix};
use crate::kernels::{for_chunks, simd};
use std::arch::x86_64::*;

/// One input row per matrix. Matrices in a group have equal dimensions.
pub(super) fn run(ms: &[&GgufMatrix], x: &[f32], y: &mut [f32]) -> bool {
    if !simd::avx512() || ms.is_empty() {
        return false;
    }
    let m = ms[0];
    let (k, n) = (m.n_in, m.n_out);
    if !matches!(m.kind, GgmlType::Q4_0 | GgmlType::Q8_0)
        || ms.len() * k != x.len()
        || ms.len() * n != y.len()
        || !ms.iter().all(|v| v.n_in == k && v.n_out == n && v.kind == m.kind && !v.x4)
    {
        return false;
    }
    // Each task stays inside one matrix, including uneven row counts.
    let block = if ms.len() == 1 || n.is_multiple_of(64) { 64 } else { 16 };
    if ms.len() > 1 && !n.is_multiple_of(block) {
        return false;
    }
    let row_bytes = m.row_bytes();
    for_chunks(y, block, true, |i, o| {
        let (j, r) = (i * block / n, i * block % n);
        let bytes = &ms[j].data[r * row_bytes..(r + o.len()) * row_bytes];
        let input = &x[j * k..(j + 1) * k];
        // SAFETY: avx512() includes AVX2, F16C and FMA. GGUF rows hold
        // one complete 18-byte or 34-byte block per 32 input values.
        unsafe {
            if m.kind == GgmlType::Q4_0 {
                rows::<18>(bytes, input, o)
            } else {
                rows::<34>(bytes, input, o)
            }
        }
    });
    true
}

#[target_feature(enable = "avx2,fma,f16c,avx512f")]
unsafe fn rows<const BYTES: usize>(bytes: &[u8], x: &[f32], y: &mut [f32]) {
    let xs = x.as_chunks::<32>().0;
    for (row, out) in bytes.chunks_exact(xs.len() * BYTES).zip(y) {
        let (mut a, mut b) = (_mm512_setzero_ps(), _mm512_setzero_ps());
        for (w, v) in row.as_chunks::<BYTES>().0.iter().zip(xs) {
            // SAFETY: each pair of slices contains 32 floats and the
            // full corresponding ggml block. All loads are unaligned.
            unsafe {
                let scale = _mm512_set1_ps(simd::f16c_to_f32(u16::from_le_bytes([w[0], w[1]])));
                let lo = _mm_loadu_si128(w.as_ptr().add(2).cast());
                let (lo, hi) = if BYTES == 18 {
                    let nibble = |x| _mm_sub_epi8(_mm_and_si128(x, _mm_set1_epi8(15)), _mm_set1_epi8(8));
                    (nibble(lo), nibble(_mm_srli_epi16::<4>(lo)))
                } else {
                    (lo, _mm_loadu_si128(w.as_ptr().add(18).cast()))
                };
                let expand = |x| _mm512_mul_ps(scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(x)));
                a = _mm512_fmadd_ps(expand(lo), _mm512_loadu_ps(v.as_ptr()), a);
                b = _mm512_fmadd_ps(expand(hi), _mm512_loadu_ps(v.as_ptr().add(16)), b);
            }
        }
        *out = _mm512_reduce_add_ps(_mm512_add_ps(a, b));
    }
}

#[test]
fn grouped_projections_match_dequantized_rows() -> anyhow::Result<()> {
    if !simd::avx512() {
        return Ok(());
    }
    let k = 640;
    for kind in [GgmlType::Q4_0, GgmlType::Q8_0] {
        for (n, count) in [(71, 1), (80, 3), (128, 3)] {
            let mut mats = Vec::new();
            let mut x = Vec::new();
            let mut expected = Vec::new();
            for j in 0..count {
                let weights: Vec<_> = (0..n * k).map(|i| ((i * 193 + j * 29) % 131) as f32 / 131. - 0.5).collect();
                let bytes = crate::ggml_quant::quantize_matrix(kind, &weights, k, None);
                let m = GgufMatrix::from_bytes(kind, &bytes, n, k)?;
                let mut w = vec![0.; n * k];
                m.dequantize_rows(0, n, &mut w);
                let row: Vec<_> = (0..k).map(|i| ((i * 13 + 41 * j) % 79) as f32 / 79. - 0.5).collect();
                expected.extend(w.chunks_exact(k).map(|col| crate::kernels::dot(col, &row)));
                x.extend(row);
                mats.push(m);
            }
            let mut got = vec![0.; n * count];
            assert!(run(&mats.iter().collect::<Vec<_>>(), &x, &mut got));
            for (a, b) in got.into_iter().zip(expected) {
                assert!((a - b).abs() < 2e-5, "{kind} {a} vs {b}");
            }
        }
    }
    Ok(())
}
