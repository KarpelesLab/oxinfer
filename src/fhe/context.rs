//! A parameter set made ready to compute with, and the backend seam.
//!
//! A polynomial is a list of limbs, one per modulus, each `N` words; which moduli is said beside
//! it as a list of indices into the context's tables (the chain primes `0 ..= L`, then the
//! key-switching primes). The hot operations go through [`Backend`]: the transforms, the base
//! conversion, and the key switch built from them. [`CpuBackend`] is the only implementation; a
//! GPU one, or a binding to an external library, replaces it in [`Context::with_backend`].

use super::encode::Embedding;
use super::keys::SwitchKey;
use super::math::{Modulus, NttTable};
use super::params::Params;
use std::sync::Arc;

pub type Limbs = Vec<Vec<u64>>;

/// The operations worth accelerating. Limb `k` of a polynomial is modulo `tables[idx[k]]`.
pub trait Backend: Send + Sync {
    fn name(&self) -> &'static str;

    /// Coefficients to NTT values, every limb, in place.
    fn ntt(&self, tables: &[NttTable], idx: &[usize], limbs: &mut [Vec<u64>]);

    /// NTT values to coefficients.
    fn intt(&self, tables: &[NttTable], idx: &[usize], limbs: &mut [Vec<u64>]);

    /// Fast base conversion (Halevi-Polyakov-Shoup): the coefficients `a`, known modulo the
    /// primes `from` of product `E`, modulo each prime of `to`. The value converted is
    /// `a + u*E` for some `0 <= u < from.len()`, not `a` itself.
    fn base_convert(&self, tables: &[NttTable], from: &[usize], a: &[Vec<u64>], to: &[usize]) -> Limbs;

    /// Key switching (hybrid, with the digits of [`Params::digit`]): `c` in coefficients over
    /// the chain up to its level; the result `(d0, d1)` in NTT values over the same chain, with
    /// `d0 + d1*s = c*s' + small` for the key's `s'`.
    fn key_switch(&self, ctx: &Context, c: &[Vec<u64>], key: &SwitchKey) -> [Limbs; 2] {
        key_switch_generic(self, ctx, c, key)
    }
}

/// [`Backend::key_switch`] in terms of the other operations.
pub fn key_switch_generic<B: Backend + ?Sized>(b: &B, ctx: &Context, c: &[Vec<u64>], key: &SwitchKey) -> [Limbs; 2] {
    let level = c.len() - 1;
    assert!(level <= key.max_level, "the key was made for level {} and below", key.max_level);
    let (n, t) = (ctx.n(), &ctx.tables);
    let all = ctx.qp_idx(level);
    let special = ctx.special_idx();
    let mut acc = [vec![vec![0u64; n]; all.len()], vec![vec![0u64; n]; all.len()]];
    for j in 0..ctx.params.digits(level) {
        let digit: Vec<usize> = ctx.params.digit(j, level).collect();
        let others: Vec<usize> = all.iter().copied().filter(|i| !digit.contains(i)).collect();
        let mut conv = b
            .base_convert(t, &digit, &c[digit[0]..=digit[digit.len() - 1]], &others)
            .into_iter();
        let mut lifted: Limbs = all
            .iter()
            .map(|i| if digit.contains(i) { c[*i].clone() } else { conv.next().unwrap() })
            .collect();
        b.ntt(t, &all, &mut lifted);
        for (k, &i) in all.iter().enumerate() {
            // The key's limbs: the chain up to its own level, then the key-switching primes.
            let kk = if k <= level { k } else { key.max_level + 1 + (k - level - 1) };
            let m = &t[i].m;
            for (part, side) in [&key.b[j][kk], &key.a[j][kk]].into_iter().enumerate() {
                for ((acc, &x), &y) in acc[part][k].iter_mut().zip(&lifted[k]).zip(side) {
                    *acc = m.add(*acc, m.mul(x, y));
                }
            }
        }
    }
    // Divide by P: subtract the value modulo P (converted to the chain), multiply by 1/P.
    let q_idx = ctx.q_idx(level);
    acc.map(|mut a| {
        let mut p_part = a.split_off(level + 1);
        b.intt(t, &special, &mut p_part);
        let mut conv = b.base_convert(t, &special, &p_part, &q_idx);
        b.ntt(t, &q_idx, &mut conv);
        for (i, (limb, conv)) in a.iter_mut().zip(&conv).enumerate() {
            let m = &t[i].m;
            let pinv = ctx.p_inv[i];
            for (x, &y) in limb.iter_mut().zip(conv) {
                *x = m.mul(m.sub(*x, y), pinv);
            }
        }
        a
    })
}

/// The portable backend: scalar code, the limbs spread over oxinfer's thread pool.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuBackend;

/// `f(k, limb k)` for every limb, in parallel when the limbs are large enough to be worth it.
fn par_limbs(limbs: &mut [Vec<u64>], f: &(dyn Fn(usize, &mut Vec<u64>) + Sync)) {
    if limbs.len() < 2 || limbs[0].len() < 4096 {
        for (k, l) in limbs.iter_mut().enumerate() {
            f(k, l);
        }
        return;
    }
    let cells: Vec<std::sync::Mutex<&mut Vec<u64>>> = limbs.iter_mut().map(std::sync::Mutex::new).collect();
    crate::pool::run(cells.len(), &|k| f(k, &mut cells[k].lock().unwrap()));
}

impl Backend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn ntt(&self, tables: &[NttTable], idx: &[usize], limbs: &mut [Vec<u64>]) {
        par_limbs(limbs, &|k, l| tables[idx[k]].forward(l));
    }

    fn intt(&self, tables: &[NttTable], idx: &[usize], limbs: &mut [Vec<u64>]) {
        par_limbs(limbs, &|k, l| tables[idx[k]].inverse(l));
    }

    fn base_convert(&self, tables: &[NttTable], from: &[usize], a: &[Vec<u64>], to: &[usize]) -> Limbs {
        assert_eq!(from.len(), a.len());
        let n = a[0].len();
        // y_i = a_i * (E/e_i)^-1 mod e_i.
        let y: Limbs = from
            .iter()
            .zip(a)
            .map(|(&i, limb)| {
                let m = &tables[i].m;
                let rest = from
                    .iter()
                    .filter(|&&o| o != i)
                    .fold(1u64, |acc, &o| m.mul(acc, m.reduce(tables[o].m.q)));
                let inv = m.inv(rest);
                let inv_s = m.shoup(inv);
                limb.iter().map(|&x| m.mul_shoup(x, inv, inv_s)).collect()
            })
            .collect();
        let mut out: Limbs = vec![vec![0u64; n]; to.len()];
        par_limbs(&mut out, &|k, dst| {
            let m = &tables[to[k]].m;
            // E/e_i modulo the target.
            let w: Vec<u64> = from
                .iter()
                .map(|&i| {
                    from.iter()
                        .filter(|&&o| o != i)
                        .fold(1u64, |acc, &o| m.mul(acc, m.reduce(tables[o].m.q)))
                })
                .collect();
            for (c, o) in dst.iter_mut().enumerate() {
                // (Each product is below 2^122: 64 of them fit 128 bits.)
                let s: u128 = y.iter().zip(&w).map(|(y, &w)| y[c] as u128 * w as u128).sum();
                *o = m.reduce128(s);
            }
        });
        out
    }
}

/// A parameter set with its tables.
pub struct Context {
    pub params: Params,
    /// One table per prime: the chain, then the key-switching primes.
    pub tables: Vec<NttTable>,
    pub embed: Embedding,
    /// `P^-1` and `P` modulo each chain prime.
    pub(crate) p_inv: Vec<u64>,
    pub(crate) p_mod: Vec<u64>,
    pub(crate) id: [u8; 32],
    backend: Arc<dyn Backend>,
}

impl std::fmt::Debug for Context {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Context").field("params", &self.params.name).finish_non_exhaustive()
    }
}

impl Context {
    pub fn new(params: Params) -> Arc<Self> {
        Self::with_backend(params, Arc::new(CpuBackend))
    }

    pub fn with_backend(params: Params, backend: Arc<dyn Backend>) -> Arc<Self> {
        params.validate().expect("valid parameters");
        let n = params.n();
        let tables: Vec<NttTable> = params.q.iter().chain(&params.p).map(|&q| NttTable::new(q, n)).collect();
        let p_mod: Vec<u64> = (0..params.q.len())
            .map(|i| {
                let m = &tables[i].m;
                params.p.iter().fold(1u64, |acc, &p| m.mul(acc, m.reduce(p)))
            })
            .collect();
        let p_inv = p_mod.iter().enumerate().map(|(i, &p)| tables[i].m.inv(p)).collect();
        Arc::new(Self {
            embed: Embedding::new(n),
            id: params.id(),
            tables,
            p_inv,
            p_mod,
            params,
            backend,
        })
    }

    pub fn backend(&self) -> &dyn Backend {
        &*self.backend
    }

    pub fn n(&self) -> usize {
        self.params.n()
    }

    pub fn slots(&self) -> usize {
        self.n() / 2
    }

    pub fn max_level(&self) -> usize {
        self.params.max_level()
    }

    pub fn modulus(&self, i: usize) -> &Modulus {
        &self.tables[i].m
    }

    /// The parameter set's identifier ([`Params::id`]).
    pub fn id(&self) -> &[u8; 32] {
        &self.id
    }

    /// The chain up to `level`.
    pub fn q_idx(&self, level: usize) -> Vec<usize> {
        (0..=level).collect()
    }

    pub fn special_idx(&self) -> Vec<usize> {
        (self.params.q.len()..self.tables.len()).collect()
    }

    /// The chain up to `level`, then the key-switching primes.
    pub fn qp_idx(&self, level: usize) -> Vec<usize> {
        let mut v = self.q_idx(level);
        v.extend(self.special_idx());
        v
    }

    /// The scale a ciphertext has at `level` when every multiplication is followed by a rescale:
    /// `2^scale_bits` at the top, then `scale^2 / q_l` going down. Ciphertexts kept on these
    /// scales can be added whatever path they took.
    pub fn scale_at(&self, level: usize) -> f64 {
        let mut s = (self.params.scale_bits as f64).exp2();
        for l in (level + 1..=self.max_level()).rev() {
            s = s * s / self.params.q[l] as f64;
        }
        s
    }

    pub fn ntt(&self, idx: &[usize], limbs: &mut [Vec<u64>]) {
        self.backend.ntt(&self.tables, idx, limbs);
    }

    pub fn intt(&self, idx: &[usize], limbs: &mut [Vec<u64>]) {
        self.backend.intt(&self.tables, idx, limbs);
    }

    /// `a(X) -> a(X^g)` on coefficients, `g` odd.
    pub fn automorphism(&self, idx: &[usize], a: &[Vec<u64>], g: usize) -> Limbs {
        let n = self.n();
        idx.iter()
            .zip(a)
            .map(|(&i, limb)| {
                let m = self.modulus(i);
                let mut out = vec![0u64; n];
                for (k, &x) in limb.iter().enumerate() {
                    let j = (k * g) % (2 * n);
                    if j < n {
                        out[j] = x;
                    } else {
                        out[j - n] = m.neg(x);
                    }
                }
                out
            })
            .collect()
    }

    /// The Galois element of a rotation of the slots by `r` to the left: `5^r mod 2N`.
    pub fn galois_element(&self, r: usize) -> usize {
        let m = 2 * self.n();
        let mut g = 1usize;
        for _ in 0..r % self.slots() {
            g = g * 5 % m;
        }
        g
    }

    /// The Galois element of the complex conjugation of the slots.
    pub fn galois_conjugate(&self) -> usize {
        2 * self.n() - 1
    }
}
