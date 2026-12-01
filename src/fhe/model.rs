//! The prototype models: what is computed under encryption, and what it approximates.
//!
//! Both are tiny, with weights that are noise from a fixed-seed generator (as
//! `inkling::tiny`'s): they have never been trained and their outputs mean nothing. They exist
//! to run a transformer's operations under encryption and to measure the result against the
//! same model in the clear.
//!
//! - `mlp-v0`: the mean over the positions of the embedded last 8 bytes of the prompt (16
//!   values), a hidden layer of 32 with SiLU, 8 output scores. Depth 5.
//! - `tiny-attn-v0`: one transformer block over the last 8 bytes of the prompt, evaluated at the
//!   last position: byte and position embeddings (16), one attention head with a softmax, a
//!   residual, an MLP of 32 with SiLU, a residual, and the unembedding to 256 logits (the next
//!   byte). No normalisation layers. Depth 14.
//!
//! Under encryption the non-linearities are polynomials ([`fit`]) over ranges measured on a
//! calibration set: `exp` (degree 7) over the attention scores, `1/x` (degree 7) over the sum of
//! the exponentials (together: the softmax), and SiLU (degree 7) over the MLP's
//! pre-activations. An input that leaves the measured ranges gets a wrong answer, silently.
//!
//! The embeddings are public weights, so the client looks them up itself and encrypts the
//! embedded sequence: the server never sees a token id, encrypted or not.

use super::cipher::{Ciphertext, Plaintext, decrypt, encrypt};
use super::circuit::{Clear, Engine, Fit, Linear, eval_poly, fit, poly_depth};
use super::context::Context;
use super::keys::{KeyPlan, SecretKey};
use super::rng::Entropy;
use anyhow::{Result, ensure};
use purecrypto::hash::{Digest, Sha256};
use serde_json::{Value, json};

/// The context of `tiny-attn-v0`, in bytes.
pub const T: usize = 8;
/// The width of both models.
pub const D: usize = 16;
/// The hidden width of the MLPs.
pub const M: usize = 32;
/// The vocabulary: bytes.
pub const V: usize = 256;
/// The outputs of `mlp-v0`.
pub const C: usize = 8;

/// The generator of the weights: the 64-bit LCG of `inkling::tiny`, uniform in `[-1, 1)`.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

/// A row-major matrix.
#[derive(Clone, Debug)]
struct Mat {
    rows: usize,
    cols: usize,
    w: Vec<f64>,
}

impl Mat {
    fn at(&self, r: usize, c: usize) -> f64 {
        self.w[r * self.cols + c]
    }
    fn apply(&self, x: &[f64]) -> Vec<f64> {
        (0..self.rows).map(|r| (0..self.cols).map(|c| self.at(r, c) * x[c]).sum()).collect()
    }
    fn times(&self, o: &Mat) -> Mat {
        let mut w = vec![0.0; self.rows * o.cols];
        for r in 0..self.rows {
            for c in 0..o.cols {
                w[r * o.cols + c] = (0..self.cols).map(|k| self.at(r, k) * o.at(k, c)).sum();
            }
        }
        Mat {
            rows: self.rows,
            cols: o.cols,
            w,
        }
    }
}

/// The weights of both models, in the order they are generated (and hashed).
struct Weights {
    embed: Mat,
    pos: Mat,
    wq: Mat,
    wk: Mat,
    wv: Mat,
    wo: Mat,
    w1: Mat,
    b1: Vec<f64>,
    w2: Mat,
    b2: Vec<f64>,
    wu: Mat,
    /// `mlp-v0`: hidden layer, output layer.
    c1: Mat,
    cb1: Vec<f64>,
    c2: Mat,
    cb2: Vec<f64>,
    hash: [u8; 32],
}

/// The seed of the weights.
pub const WEIGHTS_SEED: u64 = 0x6f78_696e_6665_7231;

impl Weights {
    fn new() -> Self {
        let mut rng = Rng(WEIGHTS_SEED);
        let mut h = Sha256::new();
        let mut mat = |rows: usize, cols: usize, scale: f32| {
            let w: Vec<f64> = (0..rows * cols)
                .map(|_| {
                    let v = scale * rng.next();
                    h.update(&v.to_le_bytes());
                    v as f64
                })
                .collect();
            Mat { rows, cols, w }
        };
        // Scales: each matrix keeps its outputs around the size of its inputs.
        let embed = mat(V, D, 0.6);
        let pos = mat(T, D, 0.3);
        let wq = mat(D, D, 0.65);
        let wk = mat(D, D, 0.65);
        let wv = mat(D, D, 0.45);
        let wo = mat(D, D, 0.45);
        let w1 = mat(M, D, 0.5);
        let b1 = mat(1, M, 0.2).w;
        let w2 = mat(D, M, 0.3);
        let b2 = mat(1, D, 0.1).w;
        let wu = mat(V, D, 0.5);
        let c1 = mat(M, D, 3.0);
        let cb1 = mat(1, M, 0.2).w;
        let c2 = mat(C, M, 0.5);
        let cb2 = mat(1, C, 0.1).w;
        Self {
            embed,
            pos,
            wq,
            wk,
            wv,
            wo,
            w1,
            b1,
            w2,
            b2,
            wu,
            c1,
            cb1,
            c2,
            cb2,
            hash: h.finalize(),
        }
    }
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// A range measured on the calibration set, widened by a tenth of its width on each side.
#[derive(Clone, Copy, Debug)]
struct Range(f64, f64);

impl Range {
    fn new() -> Self {
        Self(f64::INFINITY, f64::NEG_INFINITY)
    }
    fn see(&mut self, x: f64) {
        self.0 = self.0.min(x);
        self.1 = self.1.max(x);
    }
    fn widened(self) -> (f64, f64) {
        let w = (self.1 - self.0) * 0.1;
        (self.0 - w, self.1 + w)
    }
}

/// Which model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Mlp,
    Attn,
}

impl Kind {
    /// The degree of the polynomial that stands for SiLU.
    fn act_degree(self) -> usize {
        match self {
            Kind::Mlp => 7,
            Kind::Attn => 7,
        }
    }
}

/// The ids of the models.
pub const IDS: &[&str] = &["mlp-v0", "tiny-attn-v0"];

/// The number of prompts of the calibration set.
pub const CALIBRATION: usize = 4096;

/// A prototype model: its weights, and the polynomials fitted for it.
pub struct Model {
    pub id: &'static str,
    kind: Kind,
    w: Weights,
    /// `exp` and `1/x` (`tiny-attn-v0`), SiLU (both).
    pub exp: Option<Fit>,
    pub inv: Option<Fit>,
    pub act: Fit,
}

/// Prompt `i` of the calibration set (and of the accuracy measurements, from another seed):
/// `T` bytes of the generator.
pub fn sample_prompt(seed: u64, i: usize) -> Vec<u8> {
    let mut r = Rng(seed ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    (0..T).map(|_| ((r.next() + 1.0) * 128.0) as u8).collect()
}

/// The values of one evaluation in the clear, exact or with the polynomials.
struct Trace {
    scores: Vec<f64>,
    sum: f64,
    pre: Vec<f64>,
    out: Vec<f64>,
}

impl Model {
    pub fn build(id: &str) -> Option<Self> {
        let (id, kind) = match id {
            "mlp-v0" => (IDS[0], Kind::Mlp),
            "tiny-attn-v0" => (IDS[1], Kind::Attn),
            _ => return None,
        };
        let w = Weights::new();
        let mut m = Self {
            id,
            kind,
            w,
            exp: None,
            inv: None,
            act: fit(silu, -1.0, 1.0, kind.act_degree()),
        };
        // The ranges over the calibration set, then the polynomials over them. The sum of the
        // exponentials is measured with the fitted exponential, as the circuit computes it.
        let (mut scores, mut sums, mut pre) = (Range::new(), Range::new(), Range::new());
        let prompts: Vec<Vec<u8>> = (0..CALIBRATION).map(|i| sample_prompt(1, i)).collect();
        for p in &prompts {
            let t = m.trace(p, false);
            t.scores.iter().for_each(|&s| scores.see(s));
            t.pre.iter().for_each(|&u| pre.see(u));
        }
        let (a, b) = pre.widened();
        m.act = fit(silu, a, b, kind.act_degree());
        if kind == Kind::Attn {
            let (a, b) = scores.widened();
            m.exp = Some(fit(f64::exp, a, b, 7));
            for p in &prompts {
                sums.see(m.trace(p, true).sum);
            }
            let (a, b) = sums.widened();
            m.inv = Some(fit(|x| 1.0 / x, a.max(b * 1e-3), b, 7));
        }
        Some(m)
    }

    /// The parameter set the model is offered with by default: the smallest that claims 128
    /// bits and has the levels.
    pub fn default_params(&self) -> &'static str {
        match self.kind {
            Kind::Mlp => "ckks-n14-l5-128",
            Kind::Attn => "ckks-n15-l14-128",
        }
    }

    /// The multiplicative depth: the level the inputs are encrypted at (the output is at level 0).
    pub fn depth(&self) -> usize {
        match self.kind {
            Kind::Mlp => 2 + poly_depth(self.act.degree()),
            Kind::Attn => {
                let (e, i) = (self.exp.as_ref().unwrap().degree(), self.inv.as_ref().unwrap().degree());
                // The linear maps of the attention, the scores, exp, 1/x, the context, the MLP's
                // input, its activation, the unembedding.
                1 + 1 + poly_depth(e) + poly_depth(i) + 1 + 1 + poly_depth(self.act.degree()) + 1
            }
        }
    }

    /// The number of input ciphertexts.
    pub fn inputs(&self) -> usize {
        match self.kind {
            Kind::Mlp => 1,
            Kind::Attn => 2,
        }
    }

    /// The number of output values: they are the first slots of the output.
    pub fn outputs(&self) -> usize {
        match self.kind {
            Kind::Mlp => C,
            Kind::Attn => V,
        }
    }

    /// The period of the output vector.
    pub fn output_period(&self) -> usize {
        match self.kind {
            Kind::Mlp => M,
            Kind::Attn => V,
        }
    }

    /// The embedded sequence of a prompt: its last `T` bytes, with zero bytes before a shorter
    /// one, each the byte's embedding plus the position's.
    fn embedded(&self, prompt: &[u8]) -> Vec<Vec<f64>> {
        let mut bytes = vec![0u8; T.saturating_sub(prompt.len())];
        bytes.extend_from_slice(&prompt[prompt.len().saturating_sub(T)..]);
        bytes
            .iter()
            .enumerate()
            .map(|(t, &b)| (0..D).map(|j| self.w.embed.at(b as usize, j) + self.w.pos.at(t, j)).collect())
            .collect()
    }

    /// The mean over the positions of the embedded sequence (`mlp-v0`'s input).
    fn pooled(&self, prompt: &[u8]) -> Vec<f64> {
        let x = self.embedded(prompt);
        (0..D).map(|j| x.iter().map(|xt| xt[j]).sum::<f64>() / T as f64).collect()
    }

    /// What the client encrypts: one vector per input ciphertext, to be tiled over the slots.
    ///
    /// - `mlp-v0`: the mean of that sequence over the positions, slot `j` holding value `j`
    ///   (period 16).
    /// - `tiny-attn-v0`: the embedded sequence with slot `j*T + t` holding value `j` of position
    ///   `t` (period 128); then the last position's embedding the same way, every `t` holding it.
    pub fn client_inputs(&self, prompt: &[u8]) -> Vec<Vec<f64>> {
        match self.kind {
            Kind::Mlp => vec![self.pooled(prompt)],
            Kind::Attn => {
                let x = self.embedded(prompt);
                let seq = (0..D * T).map(|i| x[i % T][i / T]).collect();
                let last = (0..D * T).map(|i| x[T - 1][i / T]).collect();
                vec![seq, last]
            }
        }
    }

    fn trace(&self, prompt: &[u8], poly: bool) -> Trace {
        let w = &self.w;
        let act = |u: f64| if poly { self.act.eval(u) } else { silu(u) };
        match self.kind {
            Kind::Mlp => {
                let pre: Vec<f64> = w.c1.apply(&self.pooled(prompt)).iter().zip(&w.cb1).map(|(a, b)| a + b).collect();
                let g: Vec<f64> = pre.iter().map(|&u| act(u)).collect();
                let out = w.c2.apply(&g).iter().zip(&w.cb2).map(|(a, b)| a + b).collect();
                Trace {
                    scores: Vec::new(),
                    sum: 0.0,
                    pre,
                    out,
                }
            }
            Kind::Attn => {
                let x = self.embedded(prompt);
                let q = w.wq.apply(&x[T - 1]);
                let scores: Vec<f64> = x
                    .iter()
                    .map(|xt| w.wk.apply(xt).iter().zip(&q).map(|(k, q)| k * q).sum::<f64>() / (D as f64).sqrt())
                    .collect();
                let e: Vec<f64> = scores
                    .iter()
                    .map(|&s| {
                        if poly {
                            self.exp.as_ref().map_or(s.exp(), |f| f.eval(s))
                        } else {
                            s.exp()
                        }
                    })
                    .collect();
                let sum: f64 = e.iter().sum();
                let inv = if poly {
                    self.inv.as_ref().map_or(1.0 / sum, |f| f.eval(sum))
                } else {
                    1.0 / sum
                };
                let mut ctx = vec![0.0; D];
                for (xt, et) in x.iter().zip(&e) {
                    for (c, v) in ctx.iter_mut().zip(w.wv.apply(xt)) {
                        *c += et * v * inv;
                    }
                }
                let h: Vec<f64> = x[T - 1].iter().zip(w.wo.apply(&ctx)).map(|(a, b)| a + b).collect();
                let pre: Vec<f64> = w.w1.apply(&h).iter().zip(&w.b1).map(|(a, b)| a + b).collect();
                let g: Vec<f64> = pre.iter().map(|&u| act(u)).collect();
                let mlp = w.w2.apply(&g);
                let o: Vec<f64> = (0..D).map(|j| h[j] + mlp[j] + w.b2[j]).collect();
                Trace {
                    scores,
                    sum,
                    pre,
                    out: w.wu.apply(&o),
                }
            }
        }
    }

    /// The model itself: the real softmax and SiLU, in double precision.
    pub fn exact(&self, prompt: &[u8]) -> Vec<f64> {
        self.trace(prompt, false).out
    }

    /// The model with the polynomials in place of the non-linearities, computed directly (not
    /// through the circuit): what the circuit must give, up to the scheme's noise.
    pub fn polynomial(&self, prompt: &[u8]) -> Vec<f64> {
        self.trace(prompt, true).out
    }

    /// The circuit. `inputs` are the encryptions of [`Model::client_inputs`] at level
    /// [`Model::depth`]; the result is at level 0 with the outputs in its first slots.
    pub fn run<E: Engine>(&self, e: &mut E, inputs: &[E::Ct]) -> Result<E::Ct> {
        ensure!(inputs.len() == self.inputs(), "{} takes {} ciphertexts", self.id, self.inputs());
        for i in inputs {
            ensure!(
                e.level(i) == self.depth(),
                "{}: an input at level {} where {} was expected",
                self.id,
                e.level(i),
                self.depth()
            );
        }
        ensure!(e.slots() >= self.output_period(), "the parameter set has too few slots");
        let w = &self.w;
        match self.kind {
            Kind::Mlp => {
                e.stage("hidden");
                // Hidden unit `i` at slot `i` (period 32), from value `j` at slot `j` (period 16).
                let l1 = Linear::from_fn(M, D, |i, c| w.c1.at(i, c));
                let u = e.linear(&inputs[0], &l1)?;
                let u = e.add_vec(&u, &w.cb1)?;
                e.stage("activation");
                let g = eval_poly(e, &u, &self.act.coeffs)?;
                e.stage("output");
                let l2 = Linear::from_fn(M, M, |i, c| if i < C { w.c2.at(i, c) } else { 0.0 });
                let o = e.linear(&g, &l2)?;
                let mut bias = vec![0.0; M];
                bias[..C].copy_from_slice(&w.cb2);
                e.add_vec(&o, &bias)
            }
            Kind::Attn => {
                let p = D * T;
                let (seq, last) = (&inputs[0], &inputs[1]);
                // A map applied to every position: `W (x) I_T` on the layout `j*T + t`.
                let per_token =
                    |m: &Mat, scale: f64| Linear::from_fn(p, p, move |i, c| if i % T == c % T { scale * m.at(i / T, c / T) } else { 0.0 });
                e.stage("attention: keys, values, query");
                let k = e.linear(seq, &per_token(&w.wk, 1.0))?;
                let v = e.linear(seq, &per_token(&w.wv, 1.0))?;
                let q = e.linear(last, &per_token(&w.wq, 1.0 / (D as f64).sqrt()))?;
                e.stage("attention: scores");
                // q_j * k_{j,t}, summed over j: every slot (j, t) then holds the score of t.
                let mut s = e.mul(&q, &k)?;
                let mut step = T;
                while step < p {
                    let r = e.rotate(&s, step)?;
                    s = e.add(&s, &r)?;
                    step *= 2;
                }
                e.stage("softmax: exp");
                let ex = eval_poly(e, &s, &self.exp.as_ref().unwrap().coeffs)?;
                e.stage("softmax: 1/sum");
                let sum_t = |e: &mut E, a: &E::Ct| -> Result<E::Ct> {
                    let mut a = a.clone();
                    let mut step = 1;
                    while step < T {
                        let r = e.rotate(&a, step)?;
                        a = e.add(&a, &r)?;
                        step *= 2;
                    }
                    Ok(a)
                };
                let total = sum_t(e, &ex)?;
                let inv = eval_poly(e, &total, &self.inv.as_ref().unwrap().coeffs)?;
                e.stage("attention: context");
                // exp(s_t) * v_{j,t} summed over t (right at the slots (j, 0)), times 1/sum.
                let ev = e.mul(&ex, &v)?;
                let num = sum_t(e, &ev)?;
                let ctx = e.mul(&num, &inv)?;
                e.stage("mlp: input");
                // Hidden unit `i` at slot `4*i`; the context and the last position are read at the
                // slots (j, 0), where the matrices have their only non-zero columns.
                let at0 = |m: Mat| Linear::from_fn(p, p, move |i, c| if i % 4 == 0 && c % T == 0 { m.at(i / 4, c / T) } else { 0.0 });
                let u1 = e.linear(&ctx, &at0(w.w1.times(&w.wo)))?;
                let last_low = e.drop_to(last, e.level(&ctx))?;
                let u2 = e.linear(&last_low, &at0(w.w1.clone()))?;
                let u = e.add(&u1, &u2)?;
                let b1: Vec<f64> = (0..p).map(|i| if i % 4 == 0 { w.b1[i / 4] } else { 0.0 }).collect();
                let u = e.add_vec(&u, &b1)?;
                e.stage("mlp: activation");
                let g = eval_poly(e, &u, &self.act.coeffs)?;
                e.stage("unembedding");
                // logits = Wu (x_last + Wo ctx + W2 g + b2), logit `o` at slot `o` (period 256).
                let out =
                    |m: Mat, stride: usize| Linear::from_fn(V, p, move |i, c| if c % stride == 0 { m.at(i, c / stride) } else { 0.0 });
                let level = e.level(&g);
                let o1 = e.linear(&g, &out(w.wu.times(&w.w2), 4))?;
                let ctx_low = e.drop_to(&ctx, level)?;
                let o2 = e.linear(&ctx_low, &out(w.wu.times(&w.wo), T))?;
                let last_low = e.drop_to(last, level)?;
                let o3 = e.linear(&last_low, &out(w.wu.clone(), T))?;
                let o = e.add(&o1, &o2)?;
                let o = e.add(&o, &o3)?;
                e.add_vec(&o, &w.wu.apply(&w.b2))
            }
        }
    }

    /// The circuit in the clear on a prompt: the outputs, and the accounting.
    pub fn run_clear(&self, slots: usize, prompt: &[u8]) -> Result<(Vec<f64>, Clear)> {
        let mut e = Clear::new(slots);
        let inputs: Vec<_> = self.client_inputs(prompt).iter().map(|v| e.input(v, self.depth())).collect();
        let out = self.run(&mut e, &inputs)?;
        ensure!(out.level == 0, "the circuit ends at level {}", out.level);
        Ok((out.v[..self.outputs()].to_vec(), e))
    }

    /// The evaluation keys the circuit needs.
    pub fn key_plan(&self, slots: usize) -> Result<KeyPlan> {
        Ok(self.run_clear(slots, &[])?.1.plan)
    }

    /// SHA-256 of the weights: every value as a little-endian `f32`, in the generator's order.
    pub fn weights_hash(&self) -> [u8; 32] {
        self.w.hash
    }

    /// SHA-256 of what is computed: the model's id, the weights' hash and the coefficients of
    /// the polynomials as this build fitted them.
    pub fn circuit_hash(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(self.id.as_bytes());
        h.update(&self.w.hash);
        for f in [&self.exp, &self.inv, &Some(self.act.clone())].into_iter().flatten() {
            for c in &f.coeffs {
                h.update(&c.to_le_bytes());
            }
        }
        h.finalize()
    }

    /// The circuit's description for the discovery endpoint.
    pub fn describe(&self) -> Value {
        let poly = |name: &str, f: &Fit| {
            json!({
                "replaces": name, "degree": f.degree(), "depth": poly_depth(f.degree()),
                "range": [f.range.0, f.range.1], "max_error_on_range": f.max_error, "coefficients": f.coeffs,
            })
        };
        let mut polys = Vec::new();
        if let Some(f) = &self.exp {
            polys.push(poly("exp (softmax numerator)", f));
        }
        if let Some(f) = &self.inv {
            polys.push(poly("1/x (softmax denominator)", f));
        }
        polys.push(poly("silu", &self.act));
        let (input, layout) = match self.kind {
            Kind::Mlp => (
                "embedding-mean",
                "one ciphertext, period 16: slot j = mean over t of (embed[byte_t][j] + pos[t][j]) for the last 8 bytes (zero bytes before a shorter prompt)",
            ),
            Kind::Attn => (
                "embeddings",
                "two ciphertexts, period 128: (1) slot j*8+t = embed[byte_t][j] + pos[t][j] for the last 8 bytes (zero bytes before a shorter prompt); (2) slot j*8+t = that value for t = 7, at every t",
            ),
        };
        json!({
            "depth": self.depth(),
            "input": { "kind": input, "ciphertexts": self.inputs(), "level": self.depth(), "layout": layout },
            "output": { "values": self.outputs(), "level": 0, "layout": "slot i = output i; the other slots are not meaningful" },
            "vocabulary": "bytes",
            "context": if self.kind == Kind::Attn { json!(T) } else { Value::Null },
            "polynomials": polys,
            "weights": { "generator": "lcg64", "seed": format!("{WEIGHTS_SEED:#x}"), "sha256": hex(&self.weights_hash()) },
            "sha256": hex(&self.circuit_hash()),
        })
    }
}

/// The client's side of a request: the encryptions of [`Model::client_inputs`], at the level and
/// scale the circuit expects.
pub fn encrypt_prompt(ctx: &Context, sk: &SecretKey, model: &Model, prompt: &[u8], entropy: &mut dyn Entropy) -> Result<Vec<Ciphertext>> {
    let level = model.depth();
    ensure!(
        level <= ctx.max_level(),
        "{} needs {level} levels, the parameter set has {}",
        model.id,
        ctx.max_level()
    );
    model
        .client_inputs(prompt)
        .iter()
        .map(|v| {
            Ok(encrypt(
                ctx,
                sk,
                &Plaintext::encode_real(ctx, v, level, ctx.scale_at(level))?,
                entropy,
            ))
        })
        .collect()
}

/// The client's side of an answer: the model's outputs from the server's ciphertext.
pub fn decrypt_output(ctx: &Context, sk: &SecretKey, model: &Model, ct: &Ciphertext) -> Result<Vec<f64>> {
    let slots = decrypt(ctx, sk, ct)?.decode(ctx);
    Ok(slots[..model.outputs()].iter().map(|c| c.re).collect())
}

/// Lowercase hexadecimal.
pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The index of the largest value.
pub fn argmax(v: &[f64]) -> usize {
    v.iter().enumerate().fold(0, |best, (i, &x)| if x > v[best] { i } else { best })
}
