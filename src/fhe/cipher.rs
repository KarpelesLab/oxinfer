//! Plaintexts, ciphertexts, encryption, decryption and the homomorphic operations.
//!
//! A ciphertext `(c0, c1)` at level `l` holds limbs modulo `q_0 .. q_l`, in NTT values, and
//! decrypts to `c0 + c1*s = scale * m + e`. Every operation checks the levels and scales of its
//! operands and returns an error instead of a wrong result.

use super::context::{Context, Limbs};
use super::encode::{C64, centered, encode, tile};
use super::keys::{EvalKeys, PublicKey, SecretKey, small_ntt, uniform_ntt};
use super::rng::{Entropy, Xof, error, ternary};
use anyhow::{Result, bail, ensure};
use std::sync::Arc;

/// Two scales are the same when they differ by less than this, relatively.
pub const SCALE_TOLERANCE: f64 = 1e-9;

#[derive(Clone, Debug, PartialEq)]
pub struct Plaintext {
    pub limbs: Limbs,
    pub level: usize,
    pub scale: f64,
}

impl Plaintext {
    /// Complex slots at `scale`, for the chain up to `level`.
    pub fn encode(ctx: &Context, slots: &[C64], level: usize, scale: f64) -> Result<Self> {
        ensure!(level <= ctx.max_level(), "level {level} is over the chain's {}", ctx.max_level());
        ensure!(slots.len() == ctx.slots(), "{} values for {} slots", slots.len(), ctx.slots());
        ensure!(scale.is_finite() && scale >= 1.0, "scale {scale}");
        Ok(Self {
            limbs: encode(ctx, slots, level, scale),
            level,
            scale,
        })
    }

    /// A real vector, tiled over the slots ([`tile`]).
    pub fn encode_real(ctx: &Context, values: &[f64], level: usize, scale: f64) -> Result<Self> {
        ensure!(
            !values.is_empty() && ctx.slots().is_multiple_of(values.len()),
            "{} values do not tile {} slots",
            values.len(),
            ctx.slots()
        );
        Self::encode(ctx, &tile(values, ctx.slots()), level, scale)
    }

    /// The slot values.
    pub fn decode(&self, ctx: &Context) -> Vec<C64> {
        let mut c = self.limbs.clone();
        ctx.intt(&ctx.q_idx(self.level), &mut c);
        let mut v = centered(ctx, &c);
        for x in &mut v {
            *x /= self.scale;
        }
        ctx.embed.to_slots(&v)
    }

    /// [`Plaintext::decode`] with Gaussian noise of standard deviation `sigma` (in units of the
    /// polynomial's coefficients, before the division by the scale) added to every coefficient
    /// first: what a client does before it lets a decrypted value leave its hands (docs/fhe.md,
    /// "What the client must never do"). The noise comes from `entropy`.
    pub fn decode_flooded(&self, ctx: &Context, sigma: f64, entropy: &mut dyn Entropy) -> Vec<C64> {
        let mut c = self.limbs.clone();
        ctx.intt(&ctx.q_idx(self.level), &mut c);
        let mut v = centered(ctx, &c);
        let mut x = Xof::new(b"OXFH-flood", &[&entropy.seed()]);
        let mut unit = || {
            let mut b = [0u8; 8];
            x.read(&mut b);
            ((u64::from_le_bytes(b) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        for c in &mut v {
            // Box-Muller.
            let g = (-2.0 * unit().ln()).sqrt() * (2.0 * std::f64::consts::PI * unit()).cos();
            *c = (*c + (g * sigma).round()) / self.scale;
        }
        ctx.embed.to_slots(&v)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Ciphertext {
    /// `c0, c1` (and `c2` between a product and its relinearisation, never outside this module).
    pub c: Vec<Limbs>,
    pub level: usize,
    pub scale: f64,
    /// `c1` is the expansion of this seed (a fresh secret-key encryption): the serialized form
    /// carries the seed in its place.
    pub seed: Option<[u8; 32]>,
}

/// Encrypts with the secret key: `c1` uniform from a seed, `c0 = -c1*s + e + m`.
pub fn encrypt(ctx: &Context, sk: &SecretKey, pt: &Plaintext, entropy: &mut dyn Entropy) -> Ciphertext {
    let seed = entropy.seed();
    let mut noise = entropy.seed();
    let idx = ctx.q_idx(pt.level);
    let a = uniform_ntt(ctx, &idx, &seed, 0);
    let mut e = error(&mut Xof::new(b"OXFH-e", &[&noise]), ctx.n());
    let mut c0 = small_ntt(ctx, &idx, &e);
    e.fill(0);
    noise.fill(0);
    for (k, &i) in idx.iter().enumerate() {
        let m = ctx.modulus(i);
        for c in 0..ctx.n() {
            c0[k][c] = m.add(m.sub(c0[k][c], m.mul(a[k][c], sk.ntt[i][c])), pt.limbs[k][c]);
        }
    }
    Ciphertext {
        c: vec![c0, a],
        level: pt.level,
        scale: pt.scale,
        seed: Some(seed),
    }
}

/// Encrypts with the public key: `(b*u + e0 + m, a*u + e1)` for a ternary `u`.
pub fn encrypt_public(ctx: &Context, pk: &PublicKey, pt: &Plaintext, entropy: &mut dyn Entropy) -> Ciphertext {
    let mut noise = entropy.seed();
    let idx = ctx.q_idx(pt.level);
    let n = ctx.n();
    let mut x = Xof::new(b"OXFH-pk", &[&noise]);
    let mut u = ternary(&mut x, n);
    let un = small_ntt(ctx, &idx, &u);
    u.fill(0);
    let mut parts = Vec::with_capacity(2);
    for side in [&pk.b, &pk.a] {
        let mut e = error(&mut x, n);
        let mut c = small_ntt(ctx, &idx, &e);
        e.fill(0);
        for (k, &i) in idx.iter().enumerate() {
            let m = ctx.modulus(i);
            for j in 0..n {
                c[k][j] = m.add(c[k][j], m.mul(side[k][j], un[k][j]));
            }
        }
        parts.push(c);
    }
    noise.fill(0);
    let idx_len = idx.len();
    for k in 0..idx_len {
        let m = ctx.modulus(idx[k]);
        for j in 0..n {
            parts[0][k][j] = m.add(parts[0][k][j], pt.limbs[k][j]);
        }
    }
    Ciphertext {
        c: parts,
        level: pt.level,
        scale: pt.scale,
        seed: None,
    }
}

/// `c0 + c1*s`: the plaintext with the noise in it.
pub fn decrypt(ctx: &Context, sk: &SecretKey, ct: &Ciphertext) -> Result<Plaintext> {
    ensure!(ct.c.len() == 2, "a ciphertext of {} parts", ct.c.len());
    let mut limbs = ct.c[0].clone();
    for (i, limb) in limbs.iter_mut().enumerate() {
        let m = ctx.modulus(i);
        for (c, x) in limb.iter_mut().enumerate() {
            *x = m.add(*x, m.mul(ct.c[1][i][c], sk.ntt[i][c]));
        }
    }
    Ok(Plaintext {
        limbs,
        level: ct.level,
        scale: ct.scale,
    })
}

/// The homomorphic operations, with the keys they need.
pub struct Evaluator {
    pub ctx: Arc<Context>,
    pub keys: Arc<EvalKeys>,
}

impl Evaluator {
    pub fn new(ctx: Arc<Context>, keys: impl Into<Arc<EvalKeys>>) -> Self {
        Self { ctx, keys: keys.into() }
    }

    fn same(&self, a: &Ciphertext, level: usize, scale: f64, what: &str) -> Result<()> {
        ensure!(a.level == level, "{what}: levels {} and {level} differ", a.level);
        ensure!(
            (a.scale / scale - 1.0).abs() < SCALE_TOLERANCE,
            "{what}: scales 2^{:.6} and 2^{:.6} differ",
            a.scale.log2(),
            scale.log2()
        );
        Ok(())
    }

    fn zip(&self, a: &Ciphertext, b: &Ciphertext, f: impl Fn(&super::math::Modulus, u64, u64) -> u64) -> Ciphertext {
        let c =
            a.c.iter()
                .zip(&b.c)
                .map(|(x, y)| {
                    x.iter()
                        .zip(y)
                        .enumerate()
                        .map(|(i, (x, y))| {
                            let m = self.ctx.modulus(i);
                            x.iter().zip(y).map(|(&x, &y)| f(m, x, y)).collect()
                        })
                        .collect()
                })
                .collect();
        Ciphertext {
            c,
            level: a.level,
            scale: a.scale,
            seed: None,
        }
    }

    pub fn add(&self, a: &Ciphertext, b: &Ciphertext) -> Result<Ciphertext> {
        self.same(a, b.level, b.scale, "add")?;
        Ok(self.zip(a, b, |m, x, y| m.add(x, y)))
    }

    pub fn sub(&self, a: &Ciphertext, b: &Ciphertext) -> Result<Ciphertext> {
        self.same(a, b.level, b.scale, "sub")?;
        Ok(self.zip(a, b, |m, x, y| m.sub(x, y)))
    }

    pub fn add_plain(&self, a: &Ciphertext, p: &Plaintext) -> Result<Ciphertext> {
        self.same(a, p.level, p.scale, "add_plain")?;
        let mut out = a.clone();
        out.seed = None;
        for (i, limb) in out.c[0].iter_mut().enumerate() {
            let m = self.ctx.modulus(i);
            for (x, &y) in limb.iter_mut().zip(&p.limbs[i]) {
                *x = m.add(*x, y);
            }
        }
        Ok(out)
    }

    /// The slot-wise product with a plaintext: the scales multiply, the level stays.
    pub fn mul_plain(&self, a: &Ciphertext, p: &Plaintext) -> Result<Ciphertext> {
        ensure!(a.level == p.level, "mul_plain: levels {} and {} differ", a.level, p.level);
        let mut out = a.clone();
        out.seed = None;
        for part in &mut out.c {
            for (i, limb) in part.iter_mut().enumerate() {
                let m = self.ctx.modulus(i);
                for (x, &y) in limb.iter_mut().zip(&p.limbs[i]) {
                    *x = m.mul(*x, y);
                }
            }
        }
        out.scale = a.scale * p.scale;
        self.check_room(&out)?;
        Ok(out)
    }

    /// Every slot times the real `c`, encoded at `const_scale`: the scales multiply.
    pub fn mul_const(&self, a: &Ciphertext, c: f64, const_scale: f64) -> Result<Ciphertext> {
        ensure!(c.is_finite() && const_scale >= 1.0, "mul_const: {c} at scale {const_scale}");
        let k = (c * const_scale).round() as i128;
        let mut out = a.clone();
        out.seed = None;
        for part in &mut out.c {
            for (i, limb) in part.iter_mut().enumerate() {
                let m = self.ctx.modulus(i);
                let k = m.from_i128(k);
                let ks = m.shoup(k);
                for x in limb.iter_mut() {
                    *x = m.mul_shoup(*x, k, ks);
                }
            }
        }
        out.scale = a.scale * const_scale;
        self.check_room(&out)?;
        Ok(out)
    }

    /// Every slot plus the real `c`.
    pub fn add_const(&self, a: &Ciphertext, c: f64) -> Result<Ciphertext> {
        ensure!(c.is_finite(), "add_const: {c}");
        let k = (c * a.scale).round() as i128;
        let mut out = a.clone();
        out.seed = None;
        for (i, limb) in out.c[0].iter_mut().enumerate() {
            let m = self.ctx.modulus(i);
            let k = m.from_i128(k);
            for x in limb.iter_mut() {
                *x = m.add(*x, k);
            }
        }
        Ok(out)
    }

    /// The scale must leave room for values under the modulus (here: the scale alone must).
    fn check_room(&self, a: &Ciphertext) -> Result<()> {
        let log_q: f64 = self.ctx.params.q[..=a.level].iter().map(|&q| (q as f64).log2()).sum();
        ensure!(
            a.scale.log2() + 1.0 < log_q,
            "the scale 2^{:.1} does not fit the modulus of level {} (2^{log_q:.1})",
            a.scale.log2(),
            a.level
        );
        Ok(())
    }

    /// The product, relinearised: the scales multiply, the level stays (rescale after it).
    pub fn mul(&self, a: &Ciphertext, b: &Ciphertext) -> Result<Ciphertext> {
        ensure!(a.level == b.level, "mul: levels {} and {} differ", a.level, b.level);
        ensure!(a.c.len() == 2 && b.c.len() == 2, "mul: unrelinearised operand");
        let Some(key) = &self.keys.relin else {
            bail!("mul: no relinearisation key")
        };
        ensure!(
            key.max_level >= a.level,
            "mul: the relinearisation key serves level {} and below, not {}",
            key.max_level,
            a.level
        );
        let ctx = &self.ctx;
        let n = ctx.n();
        let idx = ctx.q_idx(a.level);
        let mut e = [
            vec![vec![0u64; n]; idx.len()],
            vec![vec![0u64; n]; idx.len()],
            vec![vec![0u64; n]; idx.len()],
        ];
        for i in 0..idx.len() {
            let m = ctx.modulus(i);
            for c in 0..n {
                let (a0, a1, b0, b1) = (a.c[0][i][c], a.c[1][i][c], b.c[0][i][c], b.c[1][i][c]);
                e[0][i][c] = m.mul(a0, b0);
                e[1][i][c] = m.add(m.mul(a0, b1), m.mul(a1, b0));
                e[2][i][c] = m.mul(a1, b1);
            }
        }
        let [mut e0, mut e1, mut e2] = e;
        ctx.intt(&idx, &mut e2);
        let [d0, d1] = ctx.backend().key_switch(ctx, &e2, key);
        for i in 0..idx.len() {
            let m = ctx.modulus(i);
            for c in 0..n {
                e0[i][c] = m.add(e0[i][c], d0[i][c]);
                e1[i][c] = m.add(e1[i][c], d1[i][c]);
            }
        }
        let out = Ciphertext {
            c: vec![e0, e1],
            level: a.level,
            scale: a.scale * b.scale,
            seed: None,
        };
        self.check_room(&out)?;
        Ok(out)
    }

    /// Divides by the last prime of the chain (rounding): one level down, the scale divided by
    /// that prime.
    pub fn rescale(&self, a: &Ciphertext) -> Result<Ciphertext> {
        ensure!(a.level > 0, "rescale: no level left");
        let ctx = &self.ctx;
        let l = a.level;
        let ql = ctx.modulus(l).clone();
        let half = ql.q / 2;
        let idx = ctx.q_idx(l - 1);
        let c =
            a.c.iter()
                .map(|part| {
                    let mut last = vec![part[l].clone()];
                    ctx.intt(&[l], &mut last);
                    for x in &mut last[0] {
                        *x = ql.add(*x, half);
                    }
                    // The last limb (plus half, so that the division rounds) modulo each other prime.
                    let mut t: Limbs = idx
                        .iter()
                        .map(|&i| {
                            let m = ctx.modulus(i);
                            let h = m.reduce(half);
                            last[0].iter().map(|&x| m.sub(m.reduce(x), h)).collect()
                        })
                        .collect();
                    ctx.ntt(&idx, &mut t);
                    for (i, t) in t.iter_mut().enumerate() {
                        let m = ctx.modulus(i);
                        let inv = m.inv(m.reduce(ql.q));
                        let inv_s = m.shoup(inv);
                        for (t, &x) in t.iter_mut().zip(&part[i]) {
                            *t = m.mul_shoup(m.sub(x, *t), inv, inv_s);
                        }
                    }
                    t
                })
                .collect();
        Ok(Ciphertext {
            c,
            level: l - 1,
            scale: a.scale / ql.q as f64,
            seed: None,
        })
    }

    /// Drops limbs down to `level` without dividing: the scale stays.
    pub fn mod_drop(&self, a: &Ciphertext, level: usize) -> Result<Ciphertext> {
        ensure!(level <= a.level, "mod_drop: level {level} is above {}", a.level);
        let mut out = a.clone();
        out.seed = None;
        for part in &mut out.c {
            part.truncate(level + 1);
        }
        out.level = level;
        self.check_room(&out)?;
        Ok(out)
    }

    /// Applies the Galois automorphism `X -> X^g` and switches back to the secret.
    pub fn apply_galois(&self, a: &Ciphertext, g: usize) -> Result<Ciphertext> {
        ensure!(a.c.len() == 2, "galois: unrelinearised operand");
        let Some(key) = self.keys.galois.get(&(g as u32)) else {
            bail!("no Galois key for element {g}")
        };
        ensure!(
            key.max_level >= a.level,
            "the Galois key of element {g} serves level {} and below, not {}",
            key.max_level,
            a.level
        );
        let ctx = &self.ctx;
        let idx = ctx.q_idx(a.level);
        let (mut c0, mut c1) = (a.c[0].clone(), a.c[1].clone());
        ctx.intt(&idx, &mut c0);
        ctx.intt(&idx, &mut c1);
        let mut r0 = ctx.automorphism(&idx, &c0, g);
        let r1 = ctx.automorphism(&idx, &c1, g);
        ctx.ntt(&idx, &mut r0);
        let [d0, d1] = ctx.backend().key_switch(ctx, &r1, key);
        for (i, limb) in r0.iter_mut().enumerate() {
            let m = ctx.modulus(i);
            for (x, &y) in limb.iter_mut().zip(&d0[i]) {
                *x = m.add(*x, y);
            }
        }
        Ok(Ciphertext {
            c: vec![r0, d1],
            level: a.level,
            scale: a.scale,
            seed: None,
        })
    }

    /// Rotates the slots by `r` to the left: slot `i` takes the value of slot `i + r`.
    pub fn rotate(&self, a: &Ciphertext, r: usize) -> Result<Ciphertext> {
        if r.is_multiple_of(self.ctx.slots()) {
            return Ok(a.clone());
        }
        self.apply_galois(a, self.ctx.galois_element(r))
            .map_err(|e| e.context(format!("rotation by {r}")))
    }

    pub fn conjugate(&self, a: &Ciphertext) -> Result<Ciphertext> {
        self.apply_galois(a, self.ctx.galois_conjugate())
    }
}
