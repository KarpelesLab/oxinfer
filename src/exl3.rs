//! EXL3 weights (ExLlamaV3's trellis-coded quantization, `quant_method: "exl3"`).
//!
//! A linear `<name>` of `k` inputs and `n` outputs (both multiples of 128, padded when the
//! layer's are not) is stored as
//!
//! - `<name>.trellis`, int16 `[k / 16, n / 16, 16 K]`: tiles of 16 x 16 weights at `K` bits a
//!   weight (1 to 8, or 1.5 / 2.5 / 3.5 with the `mul1` codebook);
//! - `<name>.suh` and `<name>.svh`, float16 `[k]` and `[n]`: a factor per input and per output
//!   (older files: `su` / `sv`, int16 words of sign bits, a set bit being -1);
//! - a scalar `<name>.mcg` or `<name>.mul1` naming the codebook, neither for 3INST.
//!
//! A tile is a ring of `256 K` bits, most significant bit first in 32-bit words. Weight `i` of
//! its stream adds `D(i)` bits to the ring (`K`; for a half-integer rate `floor(K)` and one more
//! for odd `i`) and its state is the 16 ring bits ending where its own end: each state shares
//! `16 - D` bits with the one before, which is the trellis. The codebook turns a state into a
//! value by arithmetic on it ([`Codebook::value`]), and stream position `i` is the tile element
//! [`tile_element`] (the order of a tensor core's fragments). The tiles side by side are the
//! matrix `Q` (`[k, n]`), and the weight is
//!
//! `W^T = diag(suh) H Q H diag(svh)`
//!
//! with `H` the normalized Sylvester Hadamard matrix on consecutive blocks of 128 (`W` being
//! `[n, k]` as torch stores a linear).
//!
//! Here a matrix is decoded once into bf16 when the model loads ([`bf16`]) and then runs as
//! any float checkpoint's does (also under `--quant q8` / `q4`); nothing computes on the
//! trellis itself yet. Written from ExLlamaV3's sources (`exllamav3_ext/quant`: `exl3_dq.cuh`,
//! `codebook.cuh`, `frac.cu`, `reconstruct.cu`; `modules/quant/exl3.py`).

use crate::quant::PageVec;
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};
use std::sync::OnceLock;

/// The side of a Hadamard block.
pub const HAD: usize = 128;

/// How a 16-bit trellis state becomes a weight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codebook {
    /// The default: a linear congruential step, then two float16 patterns added.
    Inst3,
    /// `mcg`: 3INST with a multiplication alone.
    Mcg,
    /// `mul1`: a multiplication, then the sum of the product's four bytes.
    Mul1,
}

impl Codebook {
    /// The value of `state`, as the float16 arithmetic of ExLlamaV3's kernels gives it.
    pub fn value(self, state: u16) -> f32 {
        let h = |b: u32| half::f16::from_bits(b as u16).to_f32();
        let x = state as u32;
        // (The sum of two float16 values is exact in float32, and so is rounded once.)
        let two = |x: u32| {
            let x = (x & 0x8fff_8fff) ^ 0x3b60_3b60;
            half::f16::from_f32(h(x & 0xffff) + h(x >> 16)).to_f32()
        };
        match self {
            Codebook::Inst3 => two(x.wrapping_mul(89_226_354).wrapping_add(64_248_484)),
            Codebook::Mcg => two(x.wrapping_mul(0xCBAC_1FED)),
            Codebook::Mul1 => {
                let x = x.wrapping_mul(0x83DC_D12D);
                let sum: u32 = x.to_le_bytes().iter().map(|&b| b as u32).sum();
                // fma(1024 + sum, 1 / 147.7, -10.39) on float16 values, rounded once.
                let (inv, bias) = (h(0x1eee) as f64, h(0xc931) as f64);
                half::f16::from_f64((1024 + sum) as f64 * inv + bias).to_f32()
            }
        }
    }

    fn table(self) -> &'static [f32] {
        static T: [OnceLock<Vec<f32>>; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];
        T[self as usize].get_or_init(|| (0..=u16::MAX).map(|s| self.value(s)).collect())
    }
}

/// The row-major element of a 16 x 16 tile (rows along the inputs) that stream position `i`
/// holds.
pub fn tile_element(i: usize) -> usize {
    let (t, j) = (i >> 3, i & 7);
    let r = (t & 3) * 2 + (j & 1) + ((j >> 1) & 1) * 8;
    let c = (t >> 2) + ((j >> 2) & 1) * 8;
    r * 16 + c
}

/// The bits a weight and whether odd weights take one more, of a tile of `words` int16.
fn rate(words: usize, cb: Codebook) -> Result<(usize, bool)> {
    let (bits, half) = (words / 16, words % 16 == 8);
    if !(words.is_multiple_of(16) || half) || !(1..=8).contains(&bits) || (half && bits > 3) {
        bail!("EXL3 tiles of {words} words (16 a bit, 1 to 8 bits or 1.5 / 2.5 / 3.5)");
    }
    if half && cb != Codebook::Mul1 {
        bail!("EXL3 half-integer rate without the mul1 codebook");
    }
    Ok((bits, half))
}

/// The 256 weights of one tile (`ring`: its 32-bit words), row-major.
fn decode_tile(ring: &[u32], bits: usize, half: bool, table: &[f32], out: &mut [f32; 256]) {
    let nw = ring.len();
    let r = nw * 32;
    let mut end = 0;
    for i in 0..256 {
        end += bits + (half && i & 1 == 1) as usize;
        let start = (end + r - 16) % r;
        let (wi, o) = (start >> 5, start & 31);
        let v = ((ring[wi] as u64) << 32) | ring[(wi + 1) % nw] as u64;
        out[tile_element(i)] = table[((v >> (48 - o)) & 0xffff) as usize];
    }
}

/// Unnormalized Sylvester transform over `rows` rows of `n` values (a power of two of them),
/// each row as one element.
fn fwht_rows(x: &mut [f32], rows: usize, n: usize) {
    let mut h = 1;
    while h < rows {
        for pair in x.chunks_exact_mut(2 * h * n) {
            let (a, b) = pair.split_at_mut(h * n);
            for (u, v) in a.iter_mut().zip(b) {
                (*u, *v) = (*u + *v, *u - *v);
            }
        }
        h *= 2;
    }
}

#[derive(Clone, Copy)]
struct Out(*mut u16);
// SAFETY: the jobs of `dequant` write disjoint columns of the output.
unsafe impl Sync for Out {}
unsafe impl Send for Out {}
impl Out {
    fn get(self) -> *mut u16 {
        self.0
    }
}

/// The weight `[n_out, n_in]` (bf16) of a trellis of `kt` by `nt` tiles of `words` int16 each
/// (`trellis`: their bytes), with its `16 kt` input and `16 nt` output factors; outputs and
/// inputs past `n_out` and `n_in` are padding.
#[allow(clippy::too_many_arguments)]
pub fn dequant(
    trellis: &[u8],
    kt: usize,
    nt: usize,
    words: usize,
    cb: Codebook,
    suh: &[f32],
    svh: &[f32],
    n_out: usize,
    n_in: usize,
) -> Result<PageVec<u16>> {
    let (bits, half) = rate(words, cb)?;
    let (k, n) = (kt * 16, nt * 16);
    if k == 0 || n == 0 || !k.is_multiple_of(HAD) || !n.is_multiple_of(HAD) {
        bail!("EXL3 matrix of {k} inputs and {n} outputs (multiples of {HAD})");
    }
    if trellis.len() != kt * nt * words * 2 || suh.len() != k || svh.len() != n {
        bail!(
            "EXL3 matrix of {k} inputs and {n} outputs: {} bytes of tiles, {} and {} factors",
            trellis.len(),
            suh.len(),
            svh.len()
        );
    }
    if n_out > n || n_in > k || n_out + HAD <= n || n_in + HAD <= k {
        bail!("EXL3 matrix of {k} inputs and {n} outputs for a layer of {n_in} and {n_out}");
    }
    let table = cb.table();
    let nw = words / 2;
    let norm = 1.0 / (HAD as f32).sqrt();
    let mut out = PageVec::<u16>::zeroed(n_out * n_in);
    let dst = Out(out.as_mut_ptr());
    // One block of 128 inputs a job: its tiles, then both transforms, then its columns of W.
    crate::pool::run(k / HAD, &|kb| {
        let mut q = vec![0f32; HAD * n];
        let mut ring = vec![0u32; nw];
        let mut tile = [0f32; 256];
        for t in 0..HAD / 16 {
            let row = &trellis[(kb * (HAD / 16) + t) * nt * words * 2..][..nt * words * 2];
            for (c, bytes) in row.chunks_exact(words * 2).enumerate() {
                for (w, b) in ring.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *w = u32::from_le_bytes(*b);
                }
                decode_tile(&ring, bits, half, table, &mut tile);
                for r in 0..16 {
                    q[(t * 16 + r) * n + c * 16..][..16].copy_from_slice(&tile[r * 16..][..16]);
                }
            }
        }
        fwht_rows(&mut q, HAD, n);
        for (r, row) in q.chunks_exact_mut(n).enumerate() {
            let su = suh[kb * HAD + r] * norm;
            row.iter_mut().for_each(|v| *v *= su);
            for (blk, sv) in row.as_chunks_mut::<HAD>().0.iter_mut().zip(svh.as_chunks::<HAD>().0) {
                crate::hadamard::fwht(blk);
                blk.iter_mut().zip(sv).for_each(|(v, s)| *v *= s);
            }
        }
        let cols = HAD.min(n_in.saturating_sub(kb * HAD));
        for o in 0..n_out {
            // SAFETY: row `o`, columns `kb * 128 ..` of this job alone, inside `out`.
            let d = unsafe { std::slice::from_raw_parts_mut(dst.get().add(o * n_in + kb * HAD), cols) };
            for (r, d) in d.iter_mut().enumerate() {
                *d = half::bf16::from_f32(q[r * n + o]).to_bits();
            }
        }
    });
    Ok(out)
}

/// The name of the linear whose weight is `full` (`<name>.weight`), when it is stored as EXL3.
fn stored(files: &ModelFiles, full: &str) -> Option<String> {
    let base = full.strip_suffix(".weight")?;
    files.has(&format!("{base}.trellis")).then(|| base.to_string())
}

/// Whether the weight `full` is stored as EXL3.
pub fn is_exl3(files: &ModelFiles, full: &str) -> bool {
    stored(files, full).is_some()
}

/// The factors of one side: `<base>.<name>h` (float16), or the sign bits of `<base>.<name>`.
fn factors(files: &ModelFiles, base: &str, name: &str) -> Result<Vec<f32>> {
    let h = format!("{base}.{name}h");
    if files.has(&h) {
        return files.f32(&h);
    }
    let p = format!("{base}.{name}");
    let info = files.info(&p).with_context(|| format!("EXL3 linear {base} without {h} or {p}"))?;
    if info.dtype != "I16" {
        bail!("{p}: sign bits of type {}", info.dtype);
    }
    let b = files.bytes(&p)?;
    Ok(b.as_chunks::<2>()
        .0
        .iter()
        .flat_map(|w| {
            let w = u16::from_le_bytes(*w);
            (0..16).map(move |i| if (w >> i) & 1 == 1 { -1.0 } else { 1.0 })
        })
        .collect())
}

/// The weight `full` (`[n_out, n_in]`) of an EXL3 linear, decoded into bf16 once and kept by
/// `files`; None when `full` is not stored that way.
pub fn bf16<'a>(files: &'a ModelFiles, full: &str, n_out: usize, n_in: usize) -> Result<Option<&'a [u16]>> {
    let Some(base) = stored(files, full) else {
        return Ok(None);
    };
    let w = files.converted(full, || {
        let tn = format!("{base}.trellis");
        let info = files.info(&tn).unwrap();
        let [kt, nt, words] = info.shape[..] else {
            bail!("{tn}: shape {:?}", info.shape);
        };
        if info.dtype != "I16" {
            bail!("{tn}: tiles of type {}", info.dtype);
        }
        let cb = match (files.has(&format!("{base}.mcg")), files.has(&format!("{base}.mul1"))) {
            (false, false) => Codebook::Inst3,
            (true, false) => Codebook::Mcg,
            (false, true) => Codebook::Mul1,
            (true, true) => bail!("EXL3 linear {base} names two codebooks"),
        };
        let (suh, svh) = (factors(files, &base, "su")?, factors(files, &base, "sv")?);
        dequant(files.bytes(&tn)?, kt, nt, words, cb, &suh, &svh, n_out, n_in).with_context(|| format!("EXL3 linear {base}"))
    })?;
    if w.len() != n_out * n_in {
        bail!(
            "EXL3 linear {base} was read as {} weights before, now as [{n_out}, {n_in}]",
            w.len()
        );
    }
    Ok(Some(w))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ExLlamaV3's `tensor_core_perm`, as its quantizer writes it.
    fn tensor_core_perm() -> [usize; 256] {
        let mut p = [0; 256];
        for t in 0..32 {
            let r0 = (t % 4) * 2;
            let (r1, r2, r3) = (r0 + 1, r0 + 8, r0 + 9);
            let c0 = t / 4;
            let c1 = c0 + 8;
            for (j, v) in [
                r0 * 16 + c0,
                r1 * 16 + c0,
                r2 * 16 + c0,
                r3 * 16 + c0,
                r0 * 16 + c1,
                r1 * 16 + c1,
                r2 * 16 + c1,
                r3 * 16 + c1,
            ]
            .into_iter()
            .enumerate()
            {
                p[t * 8 + j] = v;
            }
        }
        p
    }

    fn rng(seed: &mut u64) -> u32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 32) as u32
    }

    /// The state of stream position `p` at an integer rate, as `dq` of `exl3_dq.cuh` reads it.
    fn dq_state(ptr: &[u32], p: usize, bits: usize) -> u16 {
        let b0 = p * bits + bits + 256 * bits - 16;
        let b1 = b0 + 16;
        let (i0, i1) = (b0 / 32, (b1 - 1) / 32);
        let s0 = (i1 + 1) * 32 - b1;
        let words = bits * 256 / 32;
        let (a, b) = (ptr[i0 % words], ptr[i1 % words]);
        ((((a as u64) << 32 | b as u64) >> s0) & 0xffff) as u16
    }

    #[test]
    fn stream_positions_are_the_quantizers_permutation() {
        let p = tensor_core_perm();
        let mut seen = [false; 256];
        for (i, &e) in p.iter().enumerate() {
            assert_eq!(tile_element(i), e);
            seen[e] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn the_codebooks_are_their_kernels_arithmetic() {
        // 3INST and mcg: two float16 values of exponents 2^-1 to 2^0 and either sign, added.
        for cb in [Codebook::Inst3, Codebook::Mcg] {
            let v: Vec<f32> = (0..=u16::MAX).map(|s| cb.value(s)).collect();
            assert!(v.iter().all(|x| x.is_finite() && x.abs() < 4.0));
            let (mean, var) = (v.iter().sum::<f32>() / 65536.0, v.iter().map(|x| x * x).sum::<f32>() / 65536.0);
            assert!(
                mean.abs() < 0.05 && (0.3..3.0).contains(&var),
                "{cb:?}: mean {mean}, variance {var}"
            );
        }
        // mul1: (the byte sum - 510) / 147.7, from -3.45 to 3.45.
        assert_eq!(
            Codebook::Mul1.value(0),
            half::f16::from_f64(1024.0 * half::f16::from_bits(0x1eee).to_f64() + half::f16::from_bits(0xc931).to_f64()).to_f32()
        );
        for s in [1u16, 77, 4097, 65535] {
            let x = (s as u32).wrapping_mul(0x83DC_D12D);
            let sum = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
            let want = (sum as f32 - 510.0) / 147.7;
            assert!(
                (Codebook::Mul1.value(s) - want).abs() < 0.01,
                "{s}: {} for {want}",
                Codebook::Mul1.value(s)
            );
        }
        // Known values: 3INST of state 0 is float16 0x3b60 ^ (0x03D4_5B64 & 0x8fff8fff) halves.
        let x = (64_248_484u32 & 0x8fff_8fff) ^ 0x3b60_3b60;
        let h = |b: u32| half::f16::from_bits(b as u16).to_f32();
        assert_eq!(Codebook::Inst3.value(0), half::f16::from_f32(h(x & 0xffff) + h(x >> 16)).to_f32());
    }

    #[test]
    fn integer_rates_read_the_windows_of_the_reference() {
        let mut seed = 7;
        for bits in 1..=8 {
            let ring: Vec<u32> = (0..bits * 8).map(|_| rng(&mut seed)).collect();
            let table = Codebook::Mul1.table();
            let mut tile = [0f32; 256];
            decode_tile(&ring, bits, false, table, &mut tile);
            let perm = tensor_core_perm();
            for p in 0..256 {
                assert_eq!(tile[perm[p]], table[dq_state(&ring, p, bits) as usize], "{bits} bits, position {p}");
            }
        }
    }

    /// States packed as `pack_trellis_frac_kernel` packs them come back: at every rate, a
    /// state's low `D` bits are its own and the rest those of the weights before it.
    #[test]
    fn packed_states_come_back() {
        let mut seed = 11;
        for (bits, half) in [
            (1, false),
            (2, false),
            (3, false),
            (4, false),
            (5, false),
            (6, false),
            (7, false),
            (8, false),
            (1, true),
            (2, true),
            (3, true),
        ] {
            let d = |i: usize| bits + (half && i & 1 == 1) as usize;
            let nw = (0..256).map(d).sum::<usize>() / 32;
            let new: Vec<u32> = (0..256).map(|i| rng(&mut seed) & ((1 << d(i)) - 1)).collect();
            let mut ring = vec![0u32; nw];
            let mut pos = 0;
            for (i, &v) in new.iter().enumerate() {
                for b in (0..d(i)).rev() {
                    if (v >> b) & 1 == 1 {
                        ring[pos >> 5] |= 1 << (31 - (pos & 31));
                    }
                    pos += 1;
                }
            }
            assert_eq!(pos, nw * 32);
            // The whole states: each weight's bits below those of the ones before, around the ring.
            let mut want = [0u16; 256];
            for i in 0..256 {
                let (mut s, mut have, mut j) = (0u32, 0, i);
                while have < 16 {
                    s |= new[j] << have;
                    have += d(j);
                    j = (j + 255) % 256;
                }
                want[i] = s as u16;
            }
            // (An identity table of the states themselves.)
            let table: Vec<f32> = (0..65536).map(|s| s as f32).collect();
            let mut tile = [0f32; 256];
            decode_tile(&ring, bits, half, &table, &mut tile);
            for i in 0..256 {
                assert_eq!(tile[tile_element(i)], want[i] as f32, "{bits} bits (half {half}), weight {i}");
            }
        }
    }

    /// A matrix against the definition with dense Hadamard matrices, with padding on both sides.
    #[test]
    fn a_matrix_is_both_transforms_of_its_tiles() {
        let mut seed = 3;
        let (kt, nt, words) = (16, 24, 48);
        let (k, n) = (kt * 16, nt * 16);
        let (n_out, n_in) = (n - 40, k - 7);
        let trellis: Vec<u8> = (0..kt * nt * words * 2).map(|_| rng(&mut seed) as u8).collect();
        let f = |seed: &mut u64| (rng(seed) % 2000) as f32 / 1000.0 - 1.0;
        let suh: Vec<f32> = (0..k).map(|_| f(&mut seed)).collect();
        let svh: Vec<f32> = (0..n).map(|_| f(&mut seed)).collect();
        for cb in [Codebook::Inst3, Codebook::Mcg, Codebook::Mul1] {
            let got = dequant(&trellis, kt, nt, words, cb, &suh, &svh, n_out, n_in).unwrap();
            // Q from the tiles, one weight at a time.
            let mut q = vec![0f64; k * n];
            for a in 0..kt {
                for b in 0..nt {
                    let bytes = &trellis[(a * nt + b) * words * 2..][..words * 2];
                    let ring: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
                    for p in 0..256 {
                        let e = tile_element(p);
                        q[(a * 16 + e / 16) * n + b * 16 + e % 16] = cb.value(dq_state(&ring, p, 3)) as f64;
                    }
                }
            }
            let had = |a: usize, b: usize| {
                if a / HAD != b / HAD {
                    0.0
                } else if (a & b & (HAD - 1)).count_ones().is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                }
            };
            let mut worst = 0f64;
            for o in (0..n_out).step_by(13) {
                for i in (0..n_in).step_by(5) {
                    // W[o][i] = svh[o] sum_b ( suh[i] sum_a H[i][a] Q[a][b] ) H[b][o] / 128
                    let (ib, ob) = (i / HAD * HAD, o / HAD * HAD);
                    let mut w = 0f64;
                    for b in ob..ob + HAD {
                        let mut inner = 0f64;
                        for a in ib..ib + HAD {
                            inner += had(i, a) * q[a * n + b];
                        }
                        w += inner * had(b, o);
                    }
                    let w = w * suh[i] as f64 * svh[o] as f64 / HAD as f64;
                    let g = half::bf16::from_bits(got[o * n_in + i]).to_f32() as f64;
                    worst = worst.max((g - w).abs() / w.abs().max(1.0));
                }
            }
            assert!(worst < 5e-3, "{cb:?}: {worst}");
        }
        // What fits no layer, or no rate, is an error.
        assert!(dequant(&trellis, kt, nt, words, Codebook::Mul1, &suh, &svh, n - HAD, n_in).is_err());
        assert!(dequant(&trellis, kt, nt, words, Codebook::Inst3, &suh, &svh, n + 1, n_in).is_err());
        assert!(rate(56, Codebook::Inst3).is_err() && rate(56, Codebook::Mul1).unwrap() == (3, true));
        assert!(rate(72, Codebook::Mul1).is_err() && rate(8, Codebook::Mul1).is_err() && rate(144, Codebook::Mul1).is_err());
    }

    /// A real linear against `tools/ref_exl3.py` (`OXINFER_EXL3_REF=DIR,NAME,OUT.f32`).
    #[test]
    #[ignore]
    fn a_released_linear_is_the_numpy_reference() {
        let spec = std::env::var("OXINFER_EXL3_REF").expect("OXINFER_EXL3_REF=DIR,NAME,OUT.f32");
        let [dir, name, reference] = spec.split(',').collect::<Vec<_>>()[..] else {
            panic!("OXINFER_EXL3_REF=DIR,NAME,OUT.f32")
        };
        let files = ModelFiles::open(std::path::Path::new(dir), false).unwrap();
        let (n_in, n_out) = (
            files.info(&format!("{name}.suh")).unwrap().shape[0],
            files.info(&format!("{name}.svh")).unwrap().shape[0],
        );
        let got = bf16(&files, &format!("{name}.weight"), n_out, n_in).unwrap().unwrap();
        let want: Vec<f32> = std::fs::read(reference)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(got.len(), want.len());
        let (mut worst, mut norm) = (0f32, 0f32);
        for (&g, &w) in got.iter().zip(&want) {
            let g = half::bf16::from_bits(g).to_f32();
            // (bf16 keeps 8 bits; float32 sums against the reference's float64.)
            worst = worst.max((g - w).abs() - w.abs() / 128.0);
            norm = norm.max(w.abs());
        }
        eprintln!("{name}: [{n_out}, {n_in}], largest value {norm}, worst difference past bf16 rounding {worst}");
        assert!(norm > 0.0 && worst < 1e-4 * norm, "{worst} of {norm}");
    }
}
