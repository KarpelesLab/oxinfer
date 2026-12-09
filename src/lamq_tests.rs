use super::*;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s >> 33
}

const KINDS: [GgmlType; 8] = [
    GgmlType::LM4,
    GgmlType::LM5,
    GgmlType::LM6,
    GgmlType::LM8,
    GgmlType::RTR1,
    GgmlType::RTR2,
    GgmlType::RTR3,
    GgmlType::RTR4,
];

/// The reference's trellis decode (`decode_trellis_np`), literally: the row as 32-bit words with
/// one zero word appended, column c's state at bit `(n - 1 - c) k`.
fn ref_trellis(words: &[u32], n: usize, k: usize) -> Vec<usize> {
    let mut u: Vec<u64> = words.iter().map(|&w| w as u64).collect();
    u.push(0);
    (0..n)
        .map(|c| {
            let bp = (n - 1 - c) * k;
            let (wi, off) = (bp >> 5, bp & 31);
            (((u[wi] | (u[wi + 1] << 32)) >> off) & 4095) as usize
        })
        .collect()
}

/// The reference's Lloyd-Max indices (`unpack_lm_codes_np`).
fn ref_lm(b: &[u8], n: usize, bits: usize) -> Vec<usize> {
    match bits {
        8 => b[..n].iter().map(|&v| v as usize).collect(),
        4 => b[..n / 2].iter().flat_map(|&v| [(v & 15) as usize, (v >> 4) as usize]).collect(),
        6 => b[..n / 4 * 3]
            .chunks(3)
            .flat_map(|t| {
                let v = t[0] as usize | (t[1] as usize) << 8 | (t[2] as usize) << 16;
                [v & 63, (v >> 6) & 63, (v >> 12) & 63, (v >> 18) & 63]
            })
            .collect(),
        5 => {
            let mut u: Vec<u64> = b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as u64).collect();
            u.push(0);
            (0..n)
                .map(|c| {
                    let bp = 5 * c;
                    (((u[bp >> 5] | (u[(bp >> 5) + 1] << 32)) >> (bp & 31)) & 31) as usize
                })
                .collect()
        }
        _ => unreachable!(),
    }
}

#[test]
fn decoders_match_the_reference() {
    let mut s = 7u64;
    for kind in KINDS {
        for n in [128, 256, 512, 2048] {
            let rb = kind.row_bytes(n);
            let row: Vec<u8> = (0..rb).map(|_| lcg(&mut s) as u8).collect();
            let want = if is_trellis(kind) {
                let w: Vec<u32> = row.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                ref_trellis(&w, n, bits(kind))
            } else {
                ref_lm(&row, n, bits(kind))
            };
            let mut got = vec![0usize; n];
            for_each_index(kind, &row, n, |c, i| got[c] = i);
            assert_eq!(got, want, "{kind} n={n}: for_each_index");
            let table: Vec<f32> = (0..table_len(kind)).map(|i| (i as f32 * 0.37).sin()).collect();
            let mut w = vec![0f32; n];
            decode_table(kind, &row, &table, &mut w);
            for c in 0..n {
                assert_eq!(w[c], table[want[c]], "{kind} n={n} c={c}: decode_table");
            }
            let mut codes = vec![0f32; n];
            codes_row(kind, &row, &mut codes);
            assert!(codes.iter().zip(&want).all(|(a, &b)| *a == b as f32));
            let x: Vec<f32> = (0..n).map(|_| (lcg(&mut s) % 2001) as f32 / 1000.0 - 1.0).collect();
            let d = dot_row(kind, &row, &table, &x);
            let r: f64 = (0..n).map(|c| table[want[c]] as f64 * x[c] as f64).sum();
            assert!((d as f64 - r).abs() < 1e-3, "{kind} n={n}: dot {d} vs {r}");
        }
    }
}

/// A packed matrix through `run_jobs` (1 to 8 tokens) and the f32 path (`dequantize_rows`)
/// against the dense weight `table[index] * scale`.
#[test]
fn kernels_match_the_dense_weight() {
    let mut s = 11u64;
    for kind in KINDS {
        let (m, n) = (40, 256);
        let codes: Vec<u8> = (0..m * kind.row_bytes(n)).map(|_| lcg(&mut s) as u8).collect();
        let scales: Vec<f32> = (0..m).map(|r| 0.5 + r as f32 / 64.0).collect();
        let table: Vec<f32> = (0..table_len(kind)).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
        let mut pv = PageVec::<u8>::zeroed(codes.len());
        pv.copy_from_slice(&codes);
        let mat = matrix(kind, pv.into(), &scales, &table, m, n).unwrap();
        let mut dense = vec![0f32; m * n];
        mat.dequantize_rows(0, m, &mut dense);
        for r in 0..m {
            let mut want = vec![0f32; n];
            for_each_index(kind, mat.row(r), n, |c, i| want[c] = table[i] * scales[r]);
            assert_eq!(&dense[r * n..(r + 1) * n], &want[..], "{kind} row {r}");
        }
        for t in [1, 3, 8] {
            let x: Vec<f32> = (0..t * n).map(|_| (lcg(&mut s) % 2001) as f32 / 1000.0 - 1.0).collect();
            let mut y = vec![0f32; t * m];
            matmul_multi(&mut [(&mat, &mut y[..])], &x, t);
            for c in 0..t {
                for r in 0..m {
                    let want: f64 = (0..n).map(|i| dense[r * n + i] as f64 * x[c * n + i] as f64).sum();
                    assert!((y[c * m + r] as f64 - want).abs() < 2e-3, "{kind} t={t} token {c} row {r}");
                }
            }
        }
    }
}

#[test]
fn nvfp4r_decodes_as_the_reference() {
    // E4M3: 0x38 = 1.0, 0x40 = 2.0, 0x7F (NaN) reads as 0, a subnormal.
    assert_eq!(e4m3(0x38), 1.0);
    assert_eq!(e4m3(0x40), 2.0);
    assert_eq!(e4m3(0xB8), -1.0);
    assert_eq!(e4m3(0x7F), 0.0);
    assert_eq!(e4m3(0x01), 2f32.powi(-9));
    // One row of 16: codes 0x21 -> 0.5 (low nibble first) then 1.0.
    let codes = [0x21u8; 8];
    let w = nvfp4r_f32(&codes, &[0x40], 0.5, Some(&[3.0]), 1, 16).unwrap();
    let v: Vec<f32> = w.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    assert_eq!(v[0], 0.5 * 2.0 * 0.5 * 3.0);
    assert_eq!(v[1], 1.0 * 2.0 * 0.5 * 3.0);
}

#[test]
fn signs_unpack_little_endian() {
    assert_eq!(signs_bits(&[0b0000_0101], 4), vec![1.0, -1.0, 1.0, -1.0]);
    assert_eq!(signs_i8(&[1, 255, 1]), vec![1.0, -1.0, 1.0]);
}
