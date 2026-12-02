//! Computing on encrypted vectors with plaintext weights.
//!
//! A circuit is written once, over an [`Engine`]: [`Encrypted`] runs it on ciphertexts,
//! [`Clear`] runs the same operations on plain vectors (the reference a decryption is compared
//! with) while it counts the operations, the levels used and the rotation keys needed. Both
//! consume levels the same way, so a circuit that runs in the clear within its level budget runs
//! encrypted within it.
//!
//! Vectors are periodic: a vector of length `P` (a power of two dividing the slot count) is
//! tiled over the slots, so that a rotation of the slots is a cyclic rotation of the vector.
//!
//! - Linear maps ([`Linear`]) use the diagonal method (Halevi, Shoup) with baby steps and giant
//!   steps: a matrix with `D` non-zero generalized diagonals costs `D` plaintext products, about
//!   `2*sqrt(D)` rotations and one level, whatever its size.
//! - Polynomials ([`eval_poly`]) are evaluated in the power basis with a balanced recursion: a
//!   degree `d` costs `ceil(log2(d + 1))` levels. [`fit`] makes the polynomial: the Chebyshev
//!   interpolant of a function over a measured range.

use super::cipher::{Ciphertext, Evaluator, Plaintext};
use super::keys::KeyPlan;
use anyhow::{Result, ensure};
use std::collections::BTreeMap;

/// The operations a circuit is made of. Operands at different levels are brought to the lower
/// one; "one level" means the result is one level below its (aligned) operands.
pub trait Engine {
    type Ct: Clone;
    fn slots(&self) -> usize;
    fn level(&self, a: &Self::Ct) -> usize;
    fn add(&mut self, a: &Self::Ct, b: &Self::Ct) -> Result<Self::Ct>;
    fn sub(&mut self, a: &Self::Ct, b: &Self::Ct) -> Result<Self::Ct>;
    /// Adds a plain periodic vector.
    fn add_vec(&mut self, a: &Self::Ct, v: &[f64]) -> Result<Self::Ct>;
    fn add_const(&mut self, a: &Self::Ct, c: f64) -> Result<Self::Ct>;
    /// Times a constant: one level.
    fn mul_const(&mut self, a: &Self::Ct, c: f64) -> Result<Self::Ct>;
    /// Slot-wise product of two encrypted vectors: one level, one key switch.
    fn mul(&mut self, a: &Self::Ct, b: &Self::Ct) -> Result<Self::Ct>;
    /// Slot `i` takes slot `i + r`: one key switch, no level.
    fn rotate(&mut self, a: &Self::Ct, r: usize) -> Result<Self::Ct>;
    /// A linear map with plaintext weights: one level.
    fn linear(&mut self, a: &Self::Ct, m: &Linear) -> Result<Self::Ct>;
    fn drop_to(&mut self, a: &Self::Ct, level: usize) -> Result<Self::Ct>;
    /// Names what follows, for the per-stage accounting and timing.
    fn stage(&mut self, _name: &str) {}
}

/// A linear map by its non-zero generalized diagonals: `out[i] = sum_k diag_k[i] * in[i + k]`,
/// indices modulo the period.
#[derive(Clone, Debug)]
pub struct Linear {
    /// The period of the output, a power of two.
    pub period: usize,
    /// Offset `k` (below the input's period) to its diagonal (`period` values).
    pub diags: BTreeMap<usize, Vec<f64>>,
    /// The baby-step count: offset `k` is `giant + baby` with `baby = k mod n1`.
    pub n1: usize,
}

impl Linear {
    /// The map of a matrix: `m(i, c)` is the weight of input slot `c` (of an input of period
    /// `in_period`, which divides `period`) in output slot `i`.
    pub fn from_fn(period: usize, in_period: usize, m: impl Fn(usize, usize) -> f64) -> Self {
        assert!(period.is_power_of_two() && in_period.is_power_of_two() && in_period <= period);
        let mut diags = BTreeMap::new();
        for k in 0..in_period {
            let d: Vec<f64> = (0..period).map(|i| m(i, (i + k) % in_period)).collect();
            if d.iter().any(|&x| x != 0.0) {
                diags.insert(k, d);
            }
        }
        // The baby-step count with the fewest rotations.
        let cost = |n1: usize| {
            let babies: std::collections::BTreeSet<usize> = diags.keys().map(|k| k % n1).filter(|&b| b != 0).collect();
            let giants: std::collections::BTreeSet<usize> = diags.keys().map(|k| k - k % n1).filter(|&g| g != 0).collect();
            babies.len() + giants.len()
        };
        let n1 = (0..=in_period.trailing_zeros())
            .map(|b| 1usize << b)
            .min_by_key(|&n1| cost(n1))
            .unwrap();
        Self { period, diags, n1 }
    }

    /// The rotations of the input (baby steps) and of the partial sums (giant steps), without 0.
    pub fn rotations(&self) -> (Vec<usize>, Vec<usize>) {
        let set = |f: &dyn Fn(usize) -> usize| -> Vec<usize> {
            let s: std::collections::BTreeSet<usize> = self.diags.keys().map(|&k| f(k)).filter(|&r| r != 0).collect();
            s.into_iter().collect()
        };
        (set(&|k| k % self.n1), set(&|k| k - k % self.n1))
    }

    /// The giant steps, each with its baby steps and the plaintext to multiply the rotated input
    /// by: the diagonal rotated back by the giant step.
    fn plan(&self) -> BTreeMap<usize, Vec<(usize, Vec<f64>)>> {
        let mut out: BTreeMap<usize, Vec<(usize, Vec<f64>)>> = BTreeMap::new();
        for (&k, d) in &self.diags {
            let (b, g) = (k % self.n1, k - k % self.n1);
            let p = self.period;
            let pre = (0..p).map(|i| d[(i + p - g % p) % p]).collect();
            out.entry(g).or_default().push((b, pre));
        }
        out
    }
}

/// The operations of a stage, by kind.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct StageStats {
    pub name: String,
    /// The level at the stage's first operation and after its last.
    pub level_in: usize,
    pub level_out: usize,
    /// Products of two ciphertexts (each a relinearisation).
    pub ct_mul: usize,
    pub rotations: usize,
    /// Products with a plaintext vector, and with a constant.
    pub plain_mul: usize,
    pub const_mul: usize,
    pub rescale: usize,
}

impl StageStats {
    pub fn key_switches(&self) -> usize {
        self.ct_mul + self.rotations
    }
}

/// The plaintext engine: the values a perfect evaluation would give, and the accounting.
pub struct Clear {
    slots: usize,
    pub stages: Vec<StageStats>,
    pub plan: KeyPlan,
}

/// A plain vector with the level its ciphertext would have.
#[derive(Clone, Debug)]
pub struct ClearCt {
    pub v: Vec<f64>,
    pub level: usize,
}

impl Clear {
    pub fn new(slots: usize) -> Self {
        Self {
            slots,
            stages: vec![StageStats::default()],
            plan: KeyPlan::default(),
        }
    }

    /// A fresh input: `values` tiled over the slots, at `level`.
    pub fn input(&self, values: &[f64], level: usize) -> ClearCt {
        assert!(self.slots.is_multiple_of(values.len()));
        ClearCt {
            v: (0..self.slots).map(|i| values[i % values.len()]).collect(),
            level,
        }
    }

    fn st(&mut self, level_in: usize, level_out: usize) -> &mut StageStats {
        let s = self.stages.last_mut().unwrap();
        if s.key_switches() + s.plain_mul + s.const_mul == 0 {
            s.level_in = level_in;
        }
        s.level_out = level_out;
        s
    }

    fn down(level: usize, what: &str) -> Result<usize> {
        ensure!(level > 0, "{what}: no level left (the circuit is deeper than the parameter set)");
        Ok(level - 1)
    }

    fn rot_key(&mut self, r: usize, level: usize) {
        let e = self.plan.rotations.entry(r).or_insert(level);
        *e = (*e).max(level);
    }

    /// The deepest level any stage reached.
    pub fn min_level(&self) -> usize {
        self.stages.iter().map(|s| s.level_out).min().unwrap_or(0)
    }

    pub fn total(&self) -> StageStats {
        let mut t = StageStats {
            name: "total".into(),
            level_in: self.stages.first().map_or(0, |s| s.level_in),
            level_out: self.stages.last().map_or(0, |s| s.level_out),
            ..Default::default()
        };
        for s in &self.stages {
            t.ct_mul += s.ct_mul;
            t.rotations += s.rotations;
            t.plain_mul += s.plain_mul;
            t.const_mul += s.const_mul;
            t.rescale += s.rescale;
        }
        t
    }
}

impl Engine for Clear {
    type Ct = ClearCt;

    fn slots(&self) -> usize {
        self.slots
    }

    fn level(&self, a: &ClearCt) -> usize {
        a.level
    }

    fn add(&mut self, a: &ClearCt, b: &ClearCt) -> Result<ClearCt> {
        let level = a.level.min(b.level);
        let (a, b) = (self.drop_to(a, level)?, self.drop_to(b, level)?);
        Ok(ClearCt {
            v: a.v.iter().zip(&b.v).map(|(x, y)| x + y).collect(),
            level,
        })
    }

    fn sub(&mut self, a: &ClearCt, b: &ClearCt) -> Result<ClearCt> {
        let level = a.level.min(b.level);
        let (a, b) = (self.drop_to(a, level)?, self.drop_to(b, level)?);
        Ok(ClearCt {
            v: a.v.iter().zip(&b.v).map(|(x, y)| x - y).collect(),
            level,
        })
    }

    fn add_vec(&mut self, a: &ClearCt, v: &[f64]) -> Result<ClearCt> {
        ensure!(
            !v.is_empty() && self.slots.is_multiple_of(v.len()),
            "add_vec: the vector does not tile the slots"
        );
        Ok(ClearCt {
            v: a.v.iter().enumerate().map(|(i, x)| x + v[i % v.len()]).collect(),
            level: a.level,
        })
    }

    fn add_const(&mut self, a: &ClearCt, c: f64) -> Result<ClearCt> {
        Ok(ClearCt {
            v: a.v.iter().map(|x| x + c).collect(),
            level: a.level,
        })
    }

    fn mul_const(&mut self, a: &ClearCt, c: f64) -> Result<ClearCt> {
        let level = Self::down(a.level, "mul_const")?;
        let s = self.st(a.level, level);
        s.const_mul += 1;
        s.rescale += 1;
        Ok(ClearCt {
            v: a.v.iter().map(|x| x * c).collect(),
            level,
        })
    }

    fn mul(&mut self, a: &ClearCt, b: &ClearCt) -> Result<ClearCt> {
        let l = a.level.min(b.level);
        let (a, b) = (self.drop_to(a, l)?, self.drop_to(b, l)?);
        let level = Self::down(l, "mul")?;
        self.plan.relin = Some(self.plan.relin.map_or(l, |r| r.max(l)));
        let s = self.st(l, level);
        s.ct_mul += 1;
        s.rescale += 1;
        Ok(ClearCt {
            v: a.v.iter().zip(&b.v).map(|(x, y)| x * y).collect(),
            level,
        })
    }

    fn rotate(&mut self, a: &ClearCt, r: usize) -> Result<ClearCt> {
        let n = self.slots;
        let r = r % n;
        if r != 0 {
            self.rot_key(r, a.level);
            self.st(a.level, a.level).rotations += 1;
        }
        Ok(ClearCt {
            v: (0..n).map(|i| a.v[(i + r) % n]).collect(),
            level: a.level,
        })
    }

    fn linear(&mut self, a: &ClearCt, m: &Linear) -> Result<ClearCt> {
        ensure!(self.slots.is_multiple_of(m.period), "linear: the period does not divide the slots");
        let level = Self::down(a.level, "linear")?;
        let (babies, giants) = m.rotations();
        for &r in babies.iter().chain(&giants) {
            self.rot_key(r, a.level);
        }
        let s = self.st(a.level, level);
        s.rotations += babies.len() + giants.len();
        s.plain_mul += m.diags.len();
        s.rescale += 1;
        let n = self.slots;
        let mut v = vec![0.0; n];
        for (&k, d) in &m.diags {
            for (i, o) in v.iter_mut().enumerate() {
                *o += d[i % m.period] * a.v[(i + k) % n];
            }
        }
        Ok(ClearCt { v, level })
    }

    fn drop_to(&mut self, a: &ClearCt, level: usize) -> Result<ClearCt> {
        ensure!(level <= a.level, "drop_to: level {level} is above {}", a.level);
        if level < a.level {
            let s = self.st(a.level, level);
            s.const_mul += 1;
            s.rescale += 1;
        }
        Ok(ClearCt { v: a.v.clone(), level })
    }

    fn stage(&mut self, name: &str) {
        let level = self.stages.last().map_or(0, |s| s.level_out);
        if self.stages.len() == 1 && self.stages[0].name.is_empty() && self.stages[0] == StageStats::default() {
            self.stages.clear();
        }
        self.stages.push(StageStats {
            name: name.to_string(),
            level_in: level,
            level_out: level,
            ..Default::default()
        });
    }
}

/// The real engine. Every ciphertext it returns is at the canonical scale of its level
/// ([`super::Context::scale_at`]), so any two of them at one level can be added.
pub struct Encrypted {
    pub ev: Evaluator,
    /// Seconds spent in each stage, in order.
    pub timings: Vec<(String, f64)>,
    started: Option<std::time::Instant>,
}

impl Encrypted {
    pub fn new(ev: Evaluator) -> Self {
        Self {
            ev,
            timings: Vec::new(),
            started: None,
        }
    }

    /// Closes the last stage's timing.
    pub fn finish(&mut self) {
        if let (Some(t), Some(last)) = (self.started.take(), self.timings.last_mut()) {
            last.1 = t.elapsed().as_secs_f64();
        }
    }

    /// Checks that an input is what the circuits expect: two parts, canonical scale.
    pub fn check_input(&self, a: &Ciphertext) -> Result<()> {
        ensure!(a.c.len() == 2, "an input has two polynomials");
        let want = self.ev.ctx.scale_at(a.level);
        ensure!(
            (a.scale / want - 1.0).abs() < super::cipher::SCALE_TOLERANCE,
            "an input at level {} must have the scale 2^{:.4}, not 2^{:.4}",
            a.level,
            want.log2(),
            a.scale.log2()
        );
        Ok(())
    }

    /// The scale of a plaintext that brings `a`, after a rescale, to the canonical scale of the
    /// level below.
    fn factor_scale(&self, a: &Ciphertext) -> Result<f64> {
        ensure!(a.level > 0, "no level left (the circuit is deeper than the parameter set)");
        let ctx = &self.ev.ctx;
        Ok(ctx.scale_at(a.level - 1) * ctx.params.q[a.level] as f64 / a.scale)
    }

    fn align(&mut self, a: &Ciphertext, b: &Ciphertext) -> Result<(Ciphertext, Ciphertext)> {
        let l = a.level.min(b.level);
        Ok((self.drop_to(a, l)?, self.drop_to(b, l)?))
    }
}

impl Engine for Encrypted {
    type Ct = Ciphertext;

    fn slots(&self) -> usize {
        self.ev.ctx.slots()
    }

    fn level(&self, a: &Ciphertext) -> usize {
        a.level
    }

    fn add(&mut self, a: &Ciphertext, b: &Ciphertext) -> Result<Ciphertext> {
        let (a, b) = self.align(a, b)?;
        self.ev.add(&a, &b)
    }

    fn sub(&mut self, a: &Ciphertext, b: &Ciphertext) -> Result<Ciphertext> {
        let (a, b) = self.align(a, b)?;
        self.ev.sub(&a, &b)
    }

    fn add_vec(&mut self, a: &Ciphertext, v: &[f64]) -> Result<Ciphertext> {
        let p = Plaintext::encode_real(&self.ev.ctx, v, a.level, a.scale)?;
        self.ev.add_plain(a, &p)
    }

    fn add_const(&mut self, a: &Ciphertext, c: f64) -> Result<Ciphertext> {
        self.ev.add_const(a, c)
    }

    fn mul_const(&mut self, a: &Ciphertext, c: f64) -> Result<Ciphertext> {
        let s = self.factor_scale(a)?;
        self.ev.rescale(&self.ev.mul_const(a, c, s)?)
    }

    fn mul(&mut self, a: &Ciphertext, b: &Ciphertext) -> Result<Ciphertext> {
        let (a, b) = self.align(a, b)?;
        ensure!(a.level > 0, "mul: no level left (the circuit is deeper than the parameter set)");
        self.ev.rescale(&self.ev.mul(&a, &b)?)
    }

    fn rotate(&mut self, a: &Ciphertext, r: usize) -> Result<Ciphertext> {
        self.ev.rotate(a, r)
    }

    fn linear(&mut self, a: &Ciphertext, m: &Linear) -> Result<Ciphertext> {
        let s = self.factor_scale(a)?;
        let ctx = self.ev.ctx.clone();
        let (babies, _) = m.rotations();
        let mut rotated: BTreeMap<usize, Ciphertext> = BTreeMap::new();
        rotated.insert(0, a.clone());
        for b in babies {
            rotated.insert(b, self.ev.rotate(a, b)?);
        }
        let mut out: Option<Ciphertext> = None;
        for (g, terms) in m.plan() {
            let mut inner: Option<Ciphertext> = None;
            for (b, pre) in terms {
                let p = Plaintext::encode_real(&ctx, &pre, a.level, s)?;
                let t = self.ev.mul_plain(&rotated[&b], &p)?;
                inner = Some(match inner {
                    Some(i) => self.ev.add(&i, &t)?,
                    None => t,
                });
            }
            let inner = self.ev.rotate(&inner.expect("a giant step has a term"), g)?;
            out = Some(match out {
                Some(o) => self.ev.add(&o, &inner)?,
                None => inner,
            });
        }
        let Some(out) = out else { anyhow::bail!("linear: the map is zero") };
        self.ev.rescale(&out)
    }

    fn drop_to(&mut self, a: &Ciphertext, level: usize) -> Result<Ciphertext> {
        ensure!(level <= a.level, "drop_to: level {level} is above {}", a.level);
        if level == a.level {
            return Ok(a.clone());
        }
        // Down to the level above the target without dividing, then one multiplication by 1 at
        // the scale that lands on the target's canonical scale.
        let t = self.ev.mod_drop(a, level + 1)?;
        let s = self.factor_scale(&t)?;
        self.ev.rescale(&self.ev.mul_const(&t, 1.0, s)?)
    }

    fn stage(&mut self, name: &str) {
        self.finish();
        self.timings.push((name.to_string(), 0.0));
        self.started = Some(std::time::Instant::now());
    }
}

/// Evaluates `c[0] + c[1]*x + ... + c[d]*x^d` in `ceil(log2(d + 1))` levels.
pub fn eval_poly<E: Engine>(e: &mut E, x: &E::Ct, coeffs: &[f64]) -> Result<E::Ct> {
    let c = trim(coeffs);
    ensure!(c.len() >= 2, "eval_poly: a constant polynomial");
    let top = (c.len() - 1).ilog2() as usize;
    let mut pows = vec![x.clone()];
    for k in 1..=top {
        let p = e.mul(&pows[k - 1], &pows[k - 1])?;
        pows.push(p);
    }
    rec(e, &pows, c)
}

/// The levels [`eval_poly`] takes for a degree.
pub fn poly_depth(degree: usize) -> usize {
    (degree + 1).next_power_of_two().ilog2() as usize
}

fn trim(c: &[f64]) -> &[f64] {
    let mut n = c.len();
    while n > 1 && c[n - 1] == 0.0 {
        n -= 1;
    }
    &c[..n]
}

fn rec<E: Engine>(e: &mut E, pows: &[E::Ct], c: &[f64]) -> Result<E::Ct> {
    let deg = c.len() - 1;
    if deg == 1 {
        let t = e.mul_const(&pows[0], c[1])?;
        return e.add_const(&t, c[0]);
    }
    let k = deg.ilog2() as usize;
    let (lo, hi) = c.split_at(1 << k);
    let hi = if hi.len() == 1 {
        e.mul_const(&pows[k], hi[0])?
    } else {
        let t = rec(e, pows, hi)?;
        e.mul(&pows[k], &t)?
    };
    let lo = trim(lo);
    if lo.len() == 1 {
        return e.add_const(&hi, lo[0]);
    }
    let lo = rec(e, pows, lo)?;
    e.add(&hi, &lo)
}

/// A fitted polynomial with where it holds and how well.
#[derive(Clone, Debug)]
pub struct Fit {
    /// Power-basis coefficients in the function's own variable.
    pub coeffs: Vec<f64>,
    /// The range it was fitted over.
    pub range: (f64, f64),
    /// The largest absolute error over that range (on a grid of 4001 points).
    pub max_error: f64,
}

impl Fit {
    pub fn degree(&self) -> usize {
        self.coeffs.len() - 1
    }

    pub fn eval(&self, x: f64) -> f64 {
        self.coeffs.iter().rev().fold(0.0, |acc, &c| acc * x + c)
    }
}

/// The polynomial of `degree` that interpolates `f` at the Chebyshev nodes of `[a, b]`: within a
/// small factor of the best uniform approximation of that degree (it is not the Remez optimum).
pub fn fit(f: impl Fn(f64) -> f64, a: f64, b: f64, degree: usize) -> Fit {
    assert!(a < b && degree >= 1);
    let n = degree + 1;
    let (mid, half) = ((a + b) / 2.0, (b - a) / 2.0);
    let pi = std::f64::consts::PI;
    let vals: Vec<f64> = (0..n).map(|k| f(mid + half * (pi * (k as f64 + 0.5) / n as f64).cos())).collect();
    // Chebyshev coefficients.
    let cheb: Vec<f64> = (0..n)
        .map(|j| {
            let s: f64 = (0..n).map(|k| vals[k] * (pi * j as f64 * (k as f64 + 0.5) / n as f64).cos()).sum();
            s * if j == 0 { 1.0 } else { 2.0 } / n as f64
        })
        .collect();
    // To the power basis in u in [-1, 1]: T_0 = 1, T_1 = u, T_{j+1} = 2u T_j - T_{j-1}.
    let mut in_u = vec![0.0; n];
    let (mut t0, mut t1) = (vec![0.0; n], vec![0.0; n]);
    t0[0] = 1.0;
    t1[1.min(n - 1)] = 1.0;
    for (j, &cj) in cheb.iter().enumerate() {
        let t = if j == 0 { &t0 } else { &t1 };
        for i in 0..n {
            in_u[i] += cj * t[i];
        }
        if j >= 1 {
            let mut t2 = vec![0.0; n];
            for i in 0..n {
                if i + 1 < n {
                    t2[i + 1] += 2.0 * t1[i];
                }
                t2[i] -= t0[i];
            }
            t0 = std::mem::replace(&mut t1, t2);
        }
    }
    // Substitute u = (x - mid) / half.
    let mut coeffs = vec![0.0; n];
    let mut pow = vec![0.0; n]; // ((x - mid)/half)^i
    pow[0] = 1.0;
    for cu in in_u {
        for i in 0..n {
            coeffs[i] += cu * pow[i];
        }
        let mut next = vec![0.0; n];
        for i in 0..n {
            next[i] -= pow[i] * mid / half;
            if i + 1 < n {
                next[i + 1] += pow[i] / half;
            }
        }
        pow = next;
    }
    let mut fit = Fit {
        coeffs,
        range: (a, b),
        max_error: 0.0,
    };
    fit.max_error = (0..=4000)
        .map(|i| {
            let x = a + (b - a) * i as f64 / 4000.0;
            (fit.eval(x) - f(x)).abs()
        })
        .fold(0.0, f64::max);
    fit
}
