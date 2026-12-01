//! Word-sized modular arithmetic and the negacyclic number-theoretic transform.
//!
//! Every modulus is a prime below 2^61 with `q = 1 (mod 2N)`. The reductions are branch-free:
//! nothing here takes a different path for a different operand, which is what the secret-dependent
//! callers (key generation, decryption) rely on.

/// A prime modulus with its Barrett constant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Modulus {
    pub q: u64,
    /// `floor(2^128 / q)`, low and high words.
    ratio: [u64; 2],
}

/// The largest modulus the Barrett reduction below is exact for.
pub const MAX_MODULUS_BITS: u32 = 61;

impl Modulus {
    pub fn new(q: u64) -> Self {
        assert!(q > 1 && q < 1 << MAX_MODULUS_BITS, "modulus out of range");
        // floor(2^128 / q) by two divisions of a 128-bit numerator.
        let hi = u128::MAX / q as u128; // floor((2^128 - 1) / q), equal to floor(2^128 / q) as q is odd > 1
        Self {
            q,
            ratio: [hi as u64, (hi >> 64) as u64],
        }
    }

    /// Bits of `q`.
    pub fn bits(&self) -> u32 {
        64 - self.q.leading_zeros()
    }

    /// `x mod q` for a 128-bit `x`.
    #[inline(always)]
    pub fn reduce128(&self, x: u128) -> u64 {
        let (x0, x1) = (x as u64, (x >> 64) as u64);
        let [r0, r1] = self.ratio;
        // The high 128 bits of x * ratio (a 256-bit product), of which the low word is the quotient
        // estimate.
        let carry = ((x0 as u128 * r0 as u128) >> 64) as u64;
        let t = x0 as u128 * r1 as u128;
        let (tmp1, c1) = (t as u64).overflowing_add(carry);
        let tmp3 = ((t >> 64) as u64).wrapping_add(c1 as u64);
        let t = x1 as u128 * r0 as u128;
        let (_, c2) = tmp1.overflowing_add(t as u64);
        let carry = ((t >> 64) as u64).wrapping_add(c2 as u64);
        let quot = x1.wrapping_mul(r1).wrapping_add(tmp3).wrapping_add(carry);
        let r = x0.wrapping_sub(quot.wrapping_mul(self.q));
        csub(r, self.q)
    }

    #[inline(always)]
    pub fn reduce(&self, x: u64) -> u64 {
        self.reduce128(x as u128)
    }

    #[inline(always)]
    pub fn mul(&self, a: u64, b: u64) -> u64 {
        self.reduce128(a as u128 * b as u128)
    }

    #[inline(always)]
    pub fn add(&self, a: u64, b: u64) -> u64 {
        csub(a + b, self.q)
    }

    #[inline(always)]
    pub fn sub(&self, a: u64, b: u64) -> u64 {
        let (d, borrow) = a.overflowing_sub(b);
        d.wrapping_add(self.q & (borrow as u64).wrapping_neg())
    }

    #[inline(always)]
    pub fn neg(&self, a: u64) -> u64 {
        self.sub(0, a)
    }

    pub fn pow(&self, mut b: u64, mut e: u64) -> u64 {
        let mut r = 1u64;
        while e > 0 {
            if e & 1 == 1 {
                r = self.mul(r, b);
            }
            b = self.mul(b, b);
            e >>= 1;
        }
        r
    }

    /// The inverse of `a` (non-zero) modulo the prime.
    pub fn inv(&self, a: u64) -> u64 {
        self.pow(a, self.q - 2)
    }

    /// A signed integer modulo `q`.
    #[inline]
    pub fn from_i128(&self, v: i128) -> u64 {
        v.rem_euclid(self.q as i128) as u64
    }

    /// The representative of `a` in `(-q/2, q/2]`.
    #[inline]
    pub fn center(&self, a: u64) -> i64 {
        if a > self.q / 2 { a as i64 - self.q as i64 } else { a as i64 }
    }

    /// `floor(w * 2^64 / q)`: the constant of a Shoup multiplication by `w`.
    #[inline]
    pub fn shoup(&self, w: u64) -> u64 {
        (((w as u128) << 64) / self.q as u128) as u64
    }

    /// `a * w mod q` with `ws = shoup(w)`, `w < q`.
    #[inline(always)]
    pub fn mul_shoup(&self, a: u64, w: u64, ws: u64) -> u64 {
        let hi = ((a as u128 * ws as u128) >> 64) as u64;
        let r = a.wrapping_mul(w).wrapping_sub(hi.wrapping_mul(self.q));
        csub(r, self.q)
    }
}

/// `r - q` when `r >= q`, without a branch.
#[inline(always)]
fn csub(r: u64, q: u64) -> u64 {
    let (d, borrow) = r.overflowing_sub(q);
    // borrow: r < q, keep r.
    let mask = (borrow as u64).wrapping_neg();
    (r & mask) | (d & !mask)
}

fn mul_mod_slow(a: u64, b: u64, m: u64) -> u64 {
    (a as u128 * b as u128 % m as u128) as u64
}

fn pow_mod_slow(mut b: u64, mut e: u64, m: u64) -> u64 {
    let mut r = 1u64;
    b %= m;
    while e > 0 {
        if e & 1 == 1 {
            r = mul_mod_slow(r, b, m);
        }
        b = mul_mod_slow(b, b, m);
        e >>= 1;
    }
    r
}

/// Deterministic Miller-Rabin, exact for every 64-bit integer (the first twelve primes as bases).
pub fn is_prime(n: u64) -> bool {
    const BASES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    if n < 2 {
        return false;
    }
    for p in BASES {
        if n.is_multiple_of(p) {
            return n == p;
        }
    }
    let s = (n - 1).trailing_zeros();
    let d = (n - 1) >> s;
    'base: for a in BASES {
        let mut x = pow_mod_slow(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = mul_mod_slow(x, x, n);
            if x == n - 1 {
                continue 'base;
            }
        }
        return false;
    }
    true
}

/// The `count` primes `q = 1 (mod 2n)` nearest to `2^bits`, in the order `2^bits + 1 + k*2n`,
/// `2^bits + 1 - k*2n` for `k = 0, 1, 2, ...` (the candidate above before the one below), leaving
/// out those in `skip`. This order is part of the parameter sets' definition (docs/fhe.md).
pub fn ntt_primes(bits: u32, n: usize, count: usize, skip: &[u64]) -> Vec<u64> {
    assert!(bits < MAX_MODULUS_BITS + 1 && n.is_power_of_two());
    let step = 2 * n as u64;
    let base = (1u64 << bits) + 1;
    let mut out = Vec::with_capacity(count);
    let mut k = 0u64;
    while out.len() < count {
        let mut cands = [Some(base + k * step), base.checked_sub(k * step)];
        if k == 0 {
            cands[1] = None;
        }
        for c in cands.into_iter().flatten() {
            if out.len() < count && c < 1 << MAX_MODULUS_BITS && is_prime(c) && !skip.contains(&c) && !out.contains(&c) {
                out.push(c);
            }
        }
        k += 1;
    }
    out
}

/// The tables of the negacyclic NTT of size `n` modulo `q`: the transform maps the coefficients
/// of a polynomial of `Z_q[X]/(X^n + 1)` to its values at the odd powers of a primitive `2n`-th
/// root of unity, in bit-reversed order. The root is the smallest-base one found (`x^((q-1)/2n)`
/// for `x = 2, 3, ...`); no wire format depends on it (polynomials travel as coefficients).
#[derive(Clone, Debug)]
pub struct NttTable {
    pub m: Modulus,
    pub n: usize,
    /// Powers of psi in bit-reversed order, and their Shoup constants.
    psi: Vec<u64>,
    psi_s: Vec<u64>,
    ipsi: Vec<u64>,
    ipsi_s: Vec<u64>,
    n_inv: u64,
    n_inv_s: u64,
}

fn bitrev(i: usize, bits: u32) -> usize {
    if bits == 0 { 0 } else { i.reverse_bits() >> (usize::BITS - bits) }
}

impl NttTable {
    pub fn new(q: u64, n: usize) -> Self {
        assert!(n.is_power_of_two() && n >= 2);
        assert!((q - 1).is_multiple_of(2 * n as u64), "q must be 1 mod 2n");
        let m = Modulus::new(q);
        let psi = (2..)
            .map(|x| m.pow(x, (q - 1) / (2 * n as u64)))
            .find(|&p| m.pow(p, n as u64) == q - 1)
            .expect("a primitive root exists");
        let ipsi = m.inv(psi);
        let bits = n.trailing_zeros();
        let mut t = Self {
            psi: vec![0; n],
            psi_s: vec![0; n],
            ipsi: vec![0; n],
            ipsi_s: vec![0; n],
            n_inv: m.inv(n as u64),
            n_inv_s: 0,
            n,
            m,
        };
        t.n_inv_s = t.m.shoup(t.n_inv);
        let (mut p, mut ip) = (1u64, 1u64);
        for i in 0..n {
            let r = bitrev(i, bits);
            t.psi[r] = p;
            t.ipsi[r] = ip;
            p = t.m.mul(p, psi);
            ip = t.m.mul(ip, ipsi);
        }
        for i in 0..n {
            t.psi_s[i] = t.m.shoup(t.psi[i]);
            t.ipsi_s[i] = t.m.shoup(t.ipsi[i]);
        }
        t
    }

    /// Coefficients to values, in place.
    pub fn forward(&self, a: &mut [u64]) {
        debug_assert_eq!(a.len(), self.n);
        let m = &self.m;
        let mut t = self.n;
        let mut groups = 1;
        while groups < self.n {
            t >>= 1;
            for i in 0..groups {
                let (w, ws) = (self.psi[groups + i], self.psi_s[groups + i]);
                let (lo, hi) = a[2 * i * t..2 * i * t + 2 * t].split_at_mut(t);
                for (x, y) in lo.iter_mut().zip(hi.iter_mut()) {
                    let v = m.mul_shoup(*y, w, ws);
                    let u = *x;
                    *x = m.add(u, v);
                    *y = m.sub(u, v);
                }
            }
            groups <<= 1;
        }
    }

    /// Values to coefficients, in place.
    pub fn inverse(&self, a: &mut [u64]) {
        debug_assert_eq!(a.len(), self.n);
        let m = &self.m;
        let mut t = 1;
        let mut groups = self.n >> 1;
        while groups >= 1 {
            for i in 0..groups {
                let (w, ws) = (self.ipsi[groups + i], self.ipsi_s[groups + i]);
                let (lo, hi) = a[2 * i * t..2 * i * t + 2 * t].split_at_mut(t);
                for (x, y) in lo.iter_mut().zip(hi.iter_mut()) {
                    let (u, v) = (*x, *y);
                    *x = m.add(u, v);
                    *y = m.mul_shoup(m.sub(u, v), w, ws);
                }
            }
            t <<= 1;
            groups >>= 1;
        }
        for x in a.iter_mut() {
            *x = m.mul_shoup(*x, self.n_inv, self.n_inv_s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 ^ (self.0 >> 29)
        }
    }

    #[test]
    fn barrett_matches_the_slow_reduction() {
        let mut r = Lcg(1);
        for q in [3u64, 65537, 1099511922689, (1 << 61) - 1, 1152921504606748673, 36028797018972161] {
            let m = Modulus::new(q);
            for _ in 0..2000 {
                let (a, b) = (r.next() % q, r.next() % q);
                assert_eq!(m.mul(a, b), mul_mod_slow(a, b, q));
                assert_eq!(m.add(a, b), ((a as u128 + b as u128) % q as u128) as u64);
                assert_eq!(m.sub(a, b), ((a as u128 + q as u128 - b as u128) % q as u128) as u64);
                let x = (r.next() as u128) << 64 | r.next() as u128;
                assert_eq!(m.reduce128(x), (x % q as u128) as u64);
                let ws = m.shoup(b);
                assert_eq!(m.mul_shoup(a, b, ws), mul_mod_slow(a, b, q));
            }
            // The edges.
            for a in [0, 1, q - 1] {
                for b in [0, 1, q - 1] {
                    assert_eq!(m.mul(a, b), mul_mod_slow(a, b, q));
                    assert_eq!(m.add(a, b), (a + b) % q);
                }
            }
            assert_eq!(m.reduce128(u128::MAX), (u128::MAX % q as u128) as u64);
        }
    }

    #[test]
    fn primes_are_prime_and_ntt_friendly() {
        // Known primes and composites (Carmichael numbers, a strong pseudoprime to several bases).
        for p in [2u64, 3, 65537, 2305843009213693951, 1099511922689] {
            assert!(is_prime(p), "{p}");
        }
        for c in [1u64, 561, 41041, 3215031751, 3825123056546413051, 1 << 40] {
            assert!(!is_prime(c), "{c}");
        }
        let ps = ntt_primes(40, 1024, 6, &[]);
        assert_eq!(ps.len(), 6);
        for (i, &p) in ps.iter().enumerate() {
            assert!(is_prime(p) && p % 2048 == 1);
            assert!(!ps[..i].contains(&p));
            assert!((p as f64 / (1u64 << 40) as f64 - 1.0).abs() < 1e-6);
        }
    }

    /// The transform against the definition: a schoolbook product in `Z_q[X]/(X^n+1)`.
    #[test]
    fn ntt_multiplies_negacyclically() {
        let n = 64;
        let q = ntt_primes(40, n, 1, &[])[0];
        let t = NttTable::new(q, n);
        let mut r = Lcg(7);
        let a: Vec<u64> = (0..n).map(|_| r.next() % q).collect();
        let b: Vec<u64> = (0..n).map(|_| r.next() % q).collect();
        let mut want = vec![0u64; n];
        for i in 0..n {
            for j in 0..n {
                let p = mul_mod_slow(a[i], b[j], q);
                let k = (i + j) % n;
                want[k] = if i + j < n { (want[k] + p) % q } else { (want[k] + q - p) % q };
            }
        }
        let (mut fa, mut fb) = (a.clone(), b.clone());
        t.forward(&mut fa);
        t.forward(&mut fb);
        let mut fc: Vec<u64> = fa.iter().zip(&fb).map(|(&x, &y)| t.m.mul(x, y)).collect();
        t.inverse(&mut fc);
        assert_eq!(fc, want);
        t.inverse(&mut fa);
        assert_eq!(fa, a);
    }

    /// A vector worked by hand: in `Z_17[X]/(X^4+1)`, `(1 + 2X + 3X^2 + 4X^3)^2` is
    /// `1 + 4X + 10X^2 + 20X^3 + 25X^4 + 24X^5 + 16X^6`, which with `X^4 = -1` is
    /// `-24 - 20X - 6X^2 + 20X^3 = 10 + 14X + 11X^2 + 3X^3 (mod 17)`.
    #[test]
    fn ntt_known_answer() {
        let t = NttTable::new(17, 4);
        let mut a = vec![1u64, 2, 3, 4];
        t.forward(&mut a);
        let mut c: Vec<u64> = a.iter().map(|&x| t.m.mul(x, x)).collect();
        t.inverse(&mut c);
        assert_eq!(c, [10, 14, 11, 3]);
    }
}
