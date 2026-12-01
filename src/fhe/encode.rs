//! The canonical embedding: `N/2` complex slots to and from a real polynomial of degree below `N`.
//!
//! Slot `j` of a polynomial `m` is `m(zeta_j)` with `zeta_j = exp(2*pi*i * 5^j / 2N)`; the other
//! `N/2` roots of `X^N + 1` are their conjugates, where a real polynomial takes the conjugate
//! values. A rotation of the slots by `r` is the automorphism `X -> X^(5^r)`, the conjugation
//! `X -> X^-1`. The transforms are the `O(N log N)` ones of HEAAN (Cheon, Kim, Kim, Song); the
//! tests check them against the definition.

use super::context::{Context, Limbs};

/// A complex number.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    fn mul(self, o: Self) -> Self {
        Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
}

/// The tables of the embedding for one ring degree.
#[derive(Clone, Debug)]
pub struct Embedding {
    n: usize,
    /// `5^j mod 2N`.
    rot: Vec<usize>,
    /// `exp(2*pi*i * k / 2N)` for `k` in `0 ..= 2N`.
    ksi: Vec<C64>,
}

fn bit_reverse(v: &mut [C64]) {
    let bits = v.len().trailing_zeros();
    if bits == 0 {
        return;
    }
    for i in 0..v.len() {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if i < j {
            v.swap(i, j);
        }
    }
}

impl Embedding {
    pub fn new(n: usize) -> Self {
        let m = 2 * n;
        let mut rot = Vec::with_capacity(n / 2);
        let mut g = 1usize;
        for _ in 0..n / 2 {
            rot.push(g);
            g = g * 5 % m;
        }
        let ksi = (0..=m)
            .map(|k| {
                let a = 2.0 * std::f64::consts::PI * k as f64 / m as f64;
                C64::new(a.cos(), a.sin())
            })
            .collect();
        Self { n, rot, ksi }
    }

    pub fn slots(&self) -> usize {
        self.n / 2
    }

    /// Slot values to the polynomial's coefficients (`N` reals), without the scale.
    pub fn to_coeffs(&self, slots: &[C64]) -> Vec<f64> {
        let h = self.slots();
        assert_eq!(slots.len(), h);
        let mut v = slots.to_vec();
        let m = 2 * self.n;
        let mut len = h;
        while len >= 2 {
            let (lenh, lenq) = (len >> 1, len << 2);
            let gap = m / lenq;
            for i in (0..h).step_by(len) {
                for j in 0..lenh {
                    let idx = (lenq - self.rot[j] % lenq) * gap;
                    let (a, b) = (v[i + j], v[i + j + lenh]);
                    v[i + j] = a.add(b);
                    v[i + j + lenh] = a.sub(b).mul(self.ksi[idx]);
                }
            }
            len >>= 1;
        }
        bit_reverse(&mut v);
        let s = 1.0 / h as f64;
        let mut out = vec![0.0; self.n];
        for (k, c) in v.iter().enumerate() {
            out[k] = c.re * s;
            out[k + h] = c.im * s;
        }
        out
    }

    /// The polynomial's coefficients to its slot values.
    pub fn to_slots(&self, coeffs: &[f64]) -> Vec<C64> {
        let h = self.slots();
        assert_eq!(coeffs.len(), self.n);
        let mut v: Vec<C64> = (0..h).map(|k| C64::new(coeffs[k], coeffs[k + h])).collect();
        let m = 2 * self.n;
        bit_reverse(&mut v);
        let mut len = 2;
        while len <= h {
            let (lenh, lenq) = (len >> 1, len << 2);
            let gap = m / lenq;
            for i in (0..h).step_by(len) {
                for j in 0..lenh {
                    let idx = (self.rot[j] % lenq) * gap;
                    let (a, b) = (v[i + j], v[i + j + lenh].mul(self.ksi[idx]));
                    v[i + j] = a.add(b);
                    v[i + j + lenh] = a.sub(b);
                }
            }
            len <<= 1;
        }
        v
    }
}

/// A real vector tiled over the slots: `values.len()` divides the number of slots, and slot `i`
/// holds `values[i mod len]`.
pub fn tile(values: &[f64], slots: usize) -> Vec<C64> {
    assert!(
        !values.is_empty() && slots.is_multiple_of(values.len()),
        "the vector's length must divide the slots"
    );
    (0..slots).map(|i| C64::new(values[i % values.len()], 0.0)).collect()
}

/// The limbs (NTT values, chain up to `level`) of the polynomial that encodes `slots` at `scale`.
pub fn encode(ctx: &Context, slots: &[C64], level: usize, scale: f64) -> Limbs {
    let coeffs = ctx.embed.to_coeffs(slots);
    let idx = ctx.q_idx(level);
    let ints: Vec<i128> = coeffs.iter().map(|&c| (c * scale).round() as i128).collect();
    let mut limbs: Limbs = idx
        .iter()
        .map(|&i| {
            let m = ctx.modulus(i);
            ints.iter().map(|&v| m.from_i128(v)).collect()
        })
        .collect();
    ctx.ntt(&idx, &mut limbs);
    limbs
}

/// The centered value of each coefficient of a polynomial given in coefficients over the chain
/// (limbs `0 ..= level`), as a float. A decrypted polynomial is small against `q_0 * q_1`, so
/// the first two limbs determine it (one, at level 0).
pub fn centered(ctx: &Context, coeffs: &[Vec<u64>]) -> Vec<f64> {
    let m0 = ctx.modulus(0);
    if coeffs.len() == 1 {
        return coeffs[0].iter().map(|&a| m0.center(a) as f64).collect();
    }
    let m1 = ctx.modulus(1);
    let q0_inv = m1.inv(m1.reduce(m0.q));
    let big = m0.q as u128 * m1.q as u128;
    coeffs[0]
        .iter()
        .zip(&coeffs[1])
        .map(|(&a0, &a1)| {
            // v = a0 + q0 * ((a1 - a0) / q0 mod q1), in [0, q0*q1).
            let t = m1.mul(m1.sub(a1, m1.reduce(a0)), q0_inv);
            let v = a0 as u128 + m0.q as u128 * t as u128;
            if v > big / 2 { -((big - v) as f64) } else { v as f64 }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fast transforms against the definition: the polynomial's value at each root.
    #[test]
    fn transforms_match_the_definition() {
        for n in [8usize, 64] {
            let e = Embedding::new(n);
            let h = n / 2;
            let slots: Vec<C64> = (0..h)
                .map(|i| C64::new((i as f64 * 0.7).sin() * 3.0, (i as f64 * 1.3).cos()))
                .collect();
            let coeffs = e.to_coeffs(&slots);
            let mut g = 1usize;
            for (j, want) in slots.iter().enumerate() {
                let mut acc = C64::default();
                for (k, &c) in coeffs.iter().enumerate() {
                    let a = 2.0 * std::f64::consts::PI * ((g * k) % (2 * n)) as f64 / (2 * n) as f64;
                    acc = acc.add(C64::new(c * a.cos(), c * a.sin()));
                }
                assert!((acc.re - want.re).abs() < 1e-9 && (acc.im - want.im).abs() < 1e-9, "n={n} slot {j}");
                g = g * 5 % (2 * n);
            }
            let back = e.to_slots(&coeffs);
            for (a, b) in back.iter().zip(&slots) {
                assert!((a.re - b.re).abs() < 1e-9 && (a.im - b.im).abs() < 1e-9);
            }
        }
    }
}
