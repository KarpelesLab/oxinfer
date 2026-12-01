//! Randomness: where it comes from, and how it is expanded and sampled.
//!
//! Entropy is 32-byte seeds from the operating system's generator (`purecrypto::rng::OsRng`, the
//! source the rest of oxinfer uses), or from the embedder where there is no such generator
//! (wasm). Everything else is SHAKE256 output: the public uniform polynomials (whose expansion
//! from a seed is part of the wire format, docs/fhe.md), the ternary secrets and the errors.

use purecrypto::hash::{ExtendableOutput, Shake256, XofReader};

/// A source of seeds.
pub trait Entropy {
    fn fill(&mut self, out: &mut [u8]);

    fn seed(&mut self) -> [u8; 32] {
        let mut s = [0u8; 32];
        self.fill(&mut s);
        s
    }
}

/// The operating system's generator.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug, Default)]
pub struct OsEntropy;

#[cfg(not(target_arch = "wasm32"))]
impl Entropy for OsEntropy {
    fn fill(&mut self, out: &mut [u8]) {
        purecrypto::rng::RngCore::fill_bytes(&mut purecrypto::rng::OsRng, out);
    }
}

/// A deterministic stream from a seed: for tests, and for an embedder that brings its own
/// 32 bytes of entropy (a browser's `crypto.getRandomValues`).
pub struct SeedEntropy(Xof);

impl SeedEntropy {
    pub fn new(seed: &[u8]) -> Self {
        Self(Xof::new(b"OXFH-entropy", &[seed]))
    }
}

impl Entropy for SeedEntropy {
    fn fill(&mut self, out: &mut [u8]) {
        self.0.read(out);
    }
}

/// A SHAKE256 output stream over `domain || parts...`.
pub struct Xof(<Shake256 as ExtendableOutput>::Reader);

impl Xof {
    pub fn new(domain: &[u8], parts: &[&[u8]]) -> Self {
        let mut h = <Shake256 as ExtendableOutput>::new();
        h.update(domain);
        for p in parts {
            h.update(p);
        }
        Self(h.finalize_xof())
    }

    pub fn read(&mut self, out: &mut [u8]) {
        self.0.read(out);
    }
}

/// The domain of the public uniform polynomials (part of the wire format).
pub const UNIFORM_DOMAIN: &[u8] = b"OXFH-a";

/// The uniform polynomial of a seed, for the modulus at index `modulus_index` of the parameter
/// set's list (the `q` primes, then the `p` primes) and the key-switching digit `digit` (0 for a
/// ciphertext): `n` coefficients, in order, each the next 8 bytes of
/// `SHAKE256("OXFH-a" || seed || digit as u16 LE || modulus_index as u16 LE)` read as a
/// little-endian integer and masked to the bit length of `q`, values `>= q` being skipped.
pub fn uniform_poly(seed: &[u8; 32], digit: u16, modulus_index: u16, q: u64, n: usize) -> Vec<u64> {
    let mut x = Xof::new(UNIFORM_DOMAIN, &[seed, &digit.to_le_bytes(), &modulus_index.to_le_bytes()]);
    let mask = u64::MAX >> q.leading_zeros();
    let mut out = Vec::with_capacity(n);
    let mut buf = [0u8; 8 * 64];
    while out.len() < n {
        x.read(&mut buf);
        for w in buf.as_chunks::<8>().0 {
            let v = u64::from_le_bytes(*w) & mask;
            if v < q && out.len() < n {
                out.push(v);
            }
        }
    }
    out
}

/// `n` coefficients uniform in `{-1, 0, 1}`. A byte below 255 gives `byte mod 3 - 1`; 255 is
/// skipped (what is skipped says nothing of what is kept).
pub fn ternary(x: &mut Xof, n: usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(n);
    let mut buf = [0u8; 256];
    while out.len() < n {
        x.read(&mut buf);
        for &b in &buf {
            if b < 255 && out.len() < n {
                out.push((b % 3) as i8 - 1);
            }
        }
    }
    buf.fill(0);
    out
}

/// The parameter of the centered binomial error: the difference of two sums of `ERROR_ETA` bits,
/// of standard deviation `sqrt(ERROR_ETA / 2)` (3.24 for 21; the parameter tables assume a
/// discrete Gaussian of 3.19).
pub const ERROR_ETA: u32 = 21;

/// `n` centered binomial coefficients: 6 bytes each, the bits 0-20 counted minus the bits 21-41.
pub fn error(x: &mut Xof, n: usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(n);
    let mut buf = [0u8; 6 * 64];
    while out.len() < n {
        x.read(&mut buf);
        for w in buf.as_chunks::<6>().0 {
            if out.len() < n {
                let mut b = [0u8; 8];
                b[..6].copy_from_slice(w);
                let v = u64::from_le_bytes(b);
                let m = (1u64 << ERROR_ETA) - 1;
                out.push((v & m).count_ones() as i8 - ((v >> ERROR_ETA) & m).count_ones() as i8);
            }
        }
    }
    buf.fill(0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samplers_have_the_expected_moments() {
        let mut x = Xof::new(b"test", &[b"moments"]);
        let n = 60_000;
        let t = ternary(&mut x, n);
        let count = |v: i8| t.iter().filter(|&&c| c == v).count() as f64 / n as f64;
        for v in [-1, 0, 1] {
            assert!((count(v) - 1.0 / 3.0).abs() < 0.01, "{v}: {}", count(v));
        }
        let e = error(&mut x, n);
        let mean = e.iter().map(|&c| c as f64).sum::<f64>() / n as f64;
        let var = e.iter().map(|&c| (c as f64).powi(2)).sum::<f64>() / n as f64;
        assert!(mean.abs() < 0.05, "{mean}");
        assert!((var - ERROR_ETA as f64 / 2.0).abs() < 0.3, "{var}");
        assert!(e.iter().all(|&c| c.unsigned_abs() as u32 <= ERROR_ETA));
    }

    /// The seed expansion of the wire format, against values computed with Python's hashlib
    /// (not with this code): `shake_256(b"OXFH-a" + bytes(range(32)) + (2).to_bytes(2, "little")
    /// + (5).to_bytes(2, "little"))`, 8-byte little-endian words masked to 41 bits, those below
    /// `q = 1099511922689` kept.
    #[test]
    fn uniform_expansion_known_answer() {
        let seed: [u8; 32] = core::array::from_fn(|i| i as u8);
        let q = 1099511922689u64;
        let got = uniform_poly(&seed, 2, 5, q, UNIFORM_KAT.len());
        assert_eq!(got, UNIFORM_KAT);
        assert!(uniform_poly(&seed, 2, 5, q, 5000).iter().all(|&v| v < q));
    }
    const UNIFORM_KAT: [u64; 4] = [893775840639, 758066038893, 600568516447, 829267452308];
}
