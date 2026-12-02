//! Keys: the secret, the public encryption key, and the switching keys (relinearisation, Galois).

use super::context::{Context, Limbs};
use super::rng::{Entropy, Xof, error, ternary, uniform_poly};
use std::collections::BTreeMap;

/// A small polynomial (coefficients in a few units) modulo each of `idx`, in NTT values.
pub(crate) fn small_ntt(ctx: &Context, idx: &[usize], v: &[i8]) -> Limbs {
    let mut limbs: Limbs = idx
        .iter()
        .map(|&i| {
            let m = ctx.modulus(i);
            v.iter().map(|&c| m.from_i128(c as i128)).collect()
        })
        .collect();
    ctx.ntt(idx, &mut limbs);
    limbs
}

/// The uniform polynomial of `seed` for digit `digit`, modulo each of `idx`, in NTT values.
pub(crate) fn uniform_ntt(ctx: &Context, idx: &[usize], seed: &[u8; 32], digit: usize) -> Limbs {
    let mut limbs: Limbs = idx
        .iter()
        .map(|&i| uniform_poly(seed, digit as u16, i as u16, ctx.modulus(i).q, ctx.n()))
        .collect();
    ctx.ntt(idx, &mut limbs);
    limbs
}

/// The secret key: a uniform ternary polynomial. It is a function of its 32-byte seed, which is
/// what a client stores.
pub struct SecretKey {
    seed: [u8; 32],
    coeffs: Vec<i8>,
    /// Modulo every prime (chain, then key-switching), NTT values.
    pub(crate) ntt: Limbs,
}

impl Drop for SecretKey {
    fn drop(&mut self) {
        // Best effort: the compiler may keep copies this does not reach.
        self.seed.fill(0);
        self.coeffs.fill(0);
        for l in &mut self.ntt {
            l.fill(0);
        }
        std::hint::black_box(&self.seed);
    }
}

impl SecretKey {
    pub fn generate(ctx: &Context, entropy: &mut dyn Entropy) -> Self {
        Self::from_seed(ctx, entropy.seed())
    }

    /// The key of a seed: `ternary(SHAKE256("OXFH-sk" || seed))`.
    pub fn from_seed(ctx: &Context, seed: [u8; 32]) -> Self {
        let coeffs = ternary(&mut Xof::new(b"OXFH-sk", &[&seed]), ctx.n());
        let all: Vec<usize> = (0..ctx.tables.len()).collect();
        let ntt = small_ntt(ctx, &all, &coeffs);
        Self { seed, coeffs, ntt }
    }

    pub fn seed(&self) -> &[u8; 32] {
        &self.seed
    }

    /// `s(X^g)` modulo every prime, NTT values.
    fn automorphed(&self, ctx: &Context, g: usize) -> Limbs {
        let n = ctx.n();
        let mut out = vec![0i8; n];
        for (k, &c) in self.coeffs.iter().enumerate() {
            let j = (k * g) % (2 * n);
            if j < n {
                out[j] = c;
            } else {
                out[j - n] = -c;
            }
        }
        let all: Vec<usize> = (0..ctx.tables.len()).collect();
        let r = small_ntt(ctx, &all, &out);
        out.fill(0);
        r
    }
}

/// A key that turns `c * s'` into something under `s`: for each digit `j` a pair
/// `(b_j, a_j)` with `b_j = -a_j*s + e_j + P*g_j*s'`, where `g_j` is 1 modulo the chain primes of
/// the digit and 0 modulo every other prime. Limbs: the chain up to `max_level`, then the
/// key-switching primes; NTT values. `a_j` is the expansion of the seed.
#[derive(Clone, Debug, PartialEq)]
pub struct SwitchKey {
    /// The highest level of a ciphertext this key serves (it serves every lower one).
    pub max_level: usize,
    /// The Galois element `g` (`s' = s(X^g)`), or 0 for the relinearisation key (`s' = s^2`).
    pub galois: u32,
    pub seed: [u8; 32],
    pub b: Vec<Limbs>,
    pub a: Vec<Limbs>,
}

impl SwitchKey {
    fn generate(ctx: &Context, sk: &SecretKey, from: &Limbs, max_level: usize, galois: u32, entropy: &mut dyn Entropy) -> Self {
        assert!(max_level <= ctx.max_level());
        let seed = entropy.seed();
        let mut noise = entropy.seed();
        let idx = ctx.qp_idx(max_level);
        let digits = ctx.params.digits(max_level);
        let (mut bs, mut as_) = (Vec::with_capacity(digits), Vec::with_capacity(digits));
        for j in 0..digits {
            let a = uniform_ntt(ctx, &idx, &seed, j);
            let mut e = error(&mut Xof::new(b"OXFH-e", &[&noise, &(j as u32).to_le_bytes()]), ctx.n());
            let mut b = small_ntt(ctx, &idx, &e);
            e.fill(0);
            let digit = ctx.params.digit(j, max_level);
            for (k, &i) in idx.iter().enumerate() {
                let m = ctx.modulus(i);
                let s = &sk.ntt[i];
                let gadget = digit.contains(&i).then(|| ctx.p_mod[i]);
                for c in 0..ctx.n() {
                    let mut v = m.sub(b[k][c], m.mul(a[k][c], s[c]));
                    if let Some(p) = gadget {
                        v = m.add(v, m.mul(p, from[i][c]));
                    }
                    b[k][c] = v;
                }
            }
            bs.push(b);
            as_.push(a);
        }
        noise.fill(0);
        Self {
            max_level,
            galois,
            seed,
            b: bs,
            a: as_,
        }
    }

    /// The relinearisation key (`s^2` to `s`) for ciphertexts at `max_level` and below.
    pub fn relin(ctx: &Context, sk: &SecretKey, max_level: usize, entropy: &mut dyn Entropy) -> Self {
        let from: Limbs = sk
            .ntt
            .iter()
            .enumerate()
            .map(|(i, s)| s.iter().map(|&x| ctx.modulus(i).mul(x, x)).collect())
            .collect();
        Self::generate(ctx, sk, &from, max_level, 0, entropy)
    }

    /// The key of the Galois element `g` (`s(X^g)` to `s`).
    pub fn galois(ctx: &Context, sk: &SecretKey, g: usize, max_level: usize, entropy: &mut dyn Entropy) -> Self {
        assert!(g % 2 == 1 && g < 2 * ctx.n());
        let from = sk.automorphed(ctx, g);
        Self::generate(ctx, sk, &from, max_level, g as u32, entropy)
    }

    /// The `a_j` of a seed (what a reader of the wire format rebuilds).
    pub(crate) fn expand_a(ctx: &Context, seed: &[u8; 32], max_level: usize) -> Vec<Limbs> {
        let idx = ctx.qp_idx(max_level);
        (0..ctx.params.digits(max_level)).map(|j| uniform_ntt(ctx, &idx, seed, j)).collect()
    }
}

/// The keys the server computes with. None of them lets it decrypt.
#[derive(Clone, Debug, Default)]
pub struct EvalKeys {
    pub relin: Option<SwitchKey>,
    /// By Galois element.
    pub galois: BTreeMap<u32, SwitchKey>,
}

/// What a circuit needs of the evaluation keys: the level of the relinearisation key, and for
/// each rotation the highest level it is used at.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct KeyPlan {
    pub relin: Option<usize>,
    /// Rotation amount (slots to the left) to level.
    pub rotations: BTreeMap<usize, usize>,
}

impl EvalKeys {
    /// The keys of a plan.
    pub fn generate(ctx: &Context, sk: &SecretKey, plan: &KeyPlan, entropy: &mut dyn Entropy) -> Self {
        let relin = plan.relin.map(|l| SwitchKey::relin(ctx, sk, l, entropy));
        let galois = plan
            .rotations
            .iter()
            .map(|(&r, &l)| {
                let g = ctx.galois_element(r);
                (g as u32, SwitchKey::galois(ctx, sk, g, l, entropy))
            })
            .collect();
        Self { relin, galois }
    }

    pub fn insert(&mut self, key: SwitchKey) {
        if key.galois == 0 {
            self.relin = Some(key);
        } else {
            self.galois.insert(key.galois, key);
        }
    }
}

/// An encryption of zero under the secret, for those who encrypt without it: `(b, a)` over the
/// whole chain with `b = -a*s + e`.
#[derive(Clone, Debug, PartialEq)]
pub struct PublicKey {
    pub seed: [u8; 32],
    pub b: Limbs,
    pub a: Limbs,
}

impl PublicKey {
    pub fn generate(ctx: &Context, sk: &SecretKey, entropy: &mut dyn Entropy) -> Self {
        let seed = entropy.seed();
        let mut noise = entropy.seed();
        let idx = ctx.q_idx(ctx.max_level());
        let a = uniform_ntt(ctx, &idx, &seed, 0);
        let mut e = error(&mut Xof::new(b"OXFH-e", &[&noise]), ctx.n());
        let mut b = small_ntt(ctx, &idx, &e);
        e.fill(0);
        noise.fill(0);
        for (k, &i) in idx.iter().enumerate() {
            let m = ctx.modulus(i);
            for c in 0..ctx.n() {
                b[k][c] = m.sub(b[k][c], m.mul(a[k][c], sk.ntt[i][c]));
            }
        }
        Self { seed, b, a }
    }
}
