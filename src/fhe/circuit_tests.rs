//! Tests of the circuits and the prototype models, on the insecure test parameter set (fast).
//! The measurements on the secure sets are the ignored tests at the end:
//! `cargo test --profile ci --features fhe --lib fhe::circuit_tests::measure -- --ignored --nocapture --test-threads=1`.

use super::cipher::{Ciphertext, Evaluator, Plaintext, decrypt, encrypt};
use super::circuit::{Clear, Encrypted, Engine, Linear, eval_poly, fit, poly_depth};
use super::context::Context;
use super::keys::{EvalKeys, SecretKey};
use super::model::{Model, argmax, decrypt_output, encrypt_prompt, sample_prompt};
use super::params::Params;
use super::rng::SeedEntropy;
use super::tests::{Lcg, TEST_SET, ctx, max_err, real};
use super::wire;
use std::sync::Arc;

#[test]
fn chebyshev_fits() {
    let f = fit(f64::exp, -2.0, 2.0, 7);
    assert!(f.max_error < 2e-3, "{}", f.max_error);
    assert!((f.eval(0.5) - 0.5f64.exp()).abs() < 2e-3);
    // A cubic is its own interpolant.
    let c = fit(|x| 1.0 - 2.0 * x + 0.5 * x * x * x, -3.0, 5.0, 3);
    for (got, want) in c.coeffs.iter().zip([1.0, -2.0, 0.0, 0.5]) {
        assert!((got - want).abs() < 1e-9, "{:?}", c.coeffs);
    }
    assert_eq!(
        (
            poly_depth(1),
            poly_depth(2),
            poly_depth(3),
            poly_depth(4),
            poly_depth(7),
            poly_depth(8)
        ),
        (1, 2, 2, 3, 3, 4)
    );
}

/// The two engines on the same small circuit: a linear map, a polynomial, a product, rotations.
#[test]
fn the_engines_agree() {
    let ctx = ctx();
    let mut ent = SeedEntropy::new(b"engines");
    let sk = SecretKey::generate(&ctx, &mut ent);
    let mut r = Lcg(14);
    let p = 32;
    let m: Vec<f64> = r.reals(p * p).iter().map(|v| v * 0.3).collect();
    // A band matrix and a dense one.
    let band = Linear::from_fn(p, p, |i, c| if (c + p - i) % p < 5 { m[i * p + c] } else { 0.0 });
    let dense = Linear::from_fn(p, p, |i, c| m[i * p + c]);
    assert_eq!(band.diags.len(), 5);
    assert_eq!(dense.diags.len(), p);
    let poly = [0.3, -0.7, 0.2, 0.05, -0.01, 0.002];
    let x = r.reals(p);
    let level = 7;
    fn run<E: Engine>(e: &mut E, x: &E::Ct, band: &Linear, dense: &Linear, poly: &[f64]) -> anyhow::Result<E::Ct> {
        e.stage("linear");
        let a = e.linear(x, band)?;
        let b = e.linear(&a, dense)?;
        e.stage("poly");
        let c = eval_poly(e, &b, poly)?;
        e.stage("mix");
        let d = e.mul(&c, x)?;
        let d = e.rotate(&d, 3)?;
        let d = e.sub(&d, &a)?;
        let d = e.mul_const(&d, 1.5)?;
        let d = e.add_const(&d, -0.25)?;
        e.add_vec(&d, &[1.0, 2.0])
    }
    let mut clear = Clear::new(ctx.slots());
    let cx = clear.input(&x, level);
    let want = run(&mut clear, &cx, &band, &dense, &poly).unwrap();
    // Against the definition, by hand, for the first values.
    let mat = |m: &dyn Fn(usize, usize) -> f64, v: &[f64]| -> Vec<f64> { (0..p).map(|i| (0..p).map(|c| m(i, c) * v[c]).sum()).collect() };
    let a = mat(&|i, c| if (c + p - i) % p < 5 { m[i * p + c] } else { 0.0 }, &x);
    let b = mat(&|i, c| m[i * p + c], &a);
    for i in 0..p {
        // (The product is rotated by 3; what is subtracted from it is not.)
        let j = (i + 3) % p;
        let cj = poly.iter().rev().fold(0.0, |acc, &k| acc * b[j] + k);
        let d = (cj * x[j] - a[i]) * 1.5 - 0.25 + [1.0, 2.0][i % 2];
        assert!((want.v[i] - d).abs() < 1e-9, "slot {i}: {} {d}", want.v[i]);
    }
    // Depth: two linear maps, a degree 5 (3 levels), a product, a constant.
    assert_eq!(want.level, level - 7);
    let total = clear.total();
    assert_eq!(total.ct_mul, 2 + 2 + 1, "x^2, x^4, the two products of the recursion, the mix");
    assert_eq!(clear.plan.relin, Some(level - 2));
    assert!(clear.plan.rotations.contains_key(&3));
    // Encrypted, with exactly the keys the clear run asked for.
    let evk = EvalKeys::generate(&ctx, &sk, &clear.plan, &mut ent);
    let mut enc = Encrypted::new(Evaluator::new(ctx.clone(), evk));
    let ct = encrypt(
        &ctx,
        &sk,
        &Plaintext::encode_real(&ctx, &x, level, ctx.scale_at(level)).unwrap(),
        &mut ent,
    );
    enc.check_input(&ct).unwrap();
    let out = run(&mut enc, &ct, &band, &dense, &poly).unwrap();
    enc.finish();
    assert_eq!(out.level, want.level);
    assert_eq!(enc.timings.len(), 3);
    let got = decrypt(&ctx, &sk, &out).unwrap().decode(&ctx);
    let err = max_err(&got, &real(&want.v));
    assert!(err < 1e-5, "{err}");
    // One level short: an error, not a wrong answer.
    let low = encrypt(&ctx, &sk, &Plaintext::encode_real(&ctx, &x, 6, ctx.scale_at(6)).unwrap(), &mut ent);
    assert!(run(&mut enc, &low, &band, &dense, &poly).is_err());
    let mut clear = Clear::new(ctx.slots());
    let cx = clear.input(&x, 6);
    assert!(run(&mut clear, &cx, &band, &dense, &poly).is_err());
}

/// What an encrypted run of a model gives, against the model: the outputs under encryption,
/// the circuit in the clear, the polynomial model computed directly, and the exact model.
struct Outcome {
    encrypted: Vec<f64>,
    clear: Vec<f64>,
    polynomial: Vec<f64>,
    exact: Vec<f64>,
}

fn diff(a: &[f64], b: &[f64]) -> (f64, f64) {
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| (x - y).abs()).collect();
    (d.iter().cloned().fold(0.0, f64::max), d.iter().sum::<f64>() / d.len() as f64)
}

fn run_model(ctx: &Arc<Context>, model: &Model, sk: &SecretKey, enc: &mut Encrypted, prompt: &[u8], ent: &mut SeedEntropy) -> Outcome {
    let inputs = encrypt_prompt(ctx, sk, model, prompt, ent).unwrap();
    // Through the wire format, as the server gets them.
    let inputs: Vec<Ciphertext> = inputs
        .iter()
        .map(|c| wire::read_ciphertext(ctx, &wire::write_ciphertext(ctx, c)).unwrap())
        .collect();
    for i in &inputs {
        enc.check_input(i).unwrap();
    }
    let out = model.run(enc, &inputs).unwrap();
    enc.finish();
    assert_eq!(out.level, 0);
    Outcome {
        encrypted: decrypt_output(ctx, sk, model, &out).unwrap(),
        clear: model.run_clear(ctx.slots(), prompt).unwrap().0,
        polynomial: model.polynomial(prompt),
        exact: model.exact(prompt),
    }
}

fn engine_for(ctx: &Arc<Context>, model: &Model, sk: &SecretKey, ent: &mut SeedEntropy) -> Encrypted {
    let plan = model.key_plan(ctx.slots()).unwrap();
    Encrypted::new(Evaluator::new(ctx.clone(), EvalKeys::generate(ctx, sk, &plan, ent)))
}

#[test]
fn mlp_under_encryption() {
    let ctx = ctx();
    let model = Model::build("mlp-v0").unwrap();
    assert_eq!(model.depth(), 5);
    let mut ent = SeedEntropy::new(b"mlp");
    let sk = SecretKey::generate(&ctx, &mut ent);
    let mut enc = engine_for(&ctx, &model, &sk, &mut ent);
    for prompt in [&b"hello"[..], b"", b"a much longer prompt than the others", &sample_prompt(2, 0)] {
        let o = run_model(&ctx, &model, &sk, &mut enc, prompt, &mut ent);
        // The circuit is the polynomial model; the scheme adds its noise.
        assert!(diff(&o.clear, &o.polynomial).0 < 1e-9);
        assert!(diff(&o.encrypted, &o.clear).0 < 1e-4, "{:?}", diff(&o.encrypted, &o.clear));
        // The cubic against SiLU.
        assert!(diff(&o.polynomial, &o.exact).0 < 0.5, "{:?}", diff(&o.polynomial, &o.exact));
    }
}

#[test]
fn tiny_transformer_under_encryption() {
    let ctx = ctx();
    let model = Model::build("tiny-attn-v0").unwrap();
    assert_eq!(model.depth(), 14);
    let mut ent = SeedEntropy::new(b"attn");
    let sk = SecretKey::generate(&ctx, &mut ent);
    let mut enc = engine_for(&ctx, &model, &sk, &mut ent);
    for prompt in [&b"The quick brown fox"[..], b"hi"] {
        let o = run_model(&ctx, &model, &sk, &mut enc, prompt, &mut ent);
        assert!(diff(&o.clear, &o.polynomial).0 < 1e-9, "{:?}", diff(&o.clear, &o.polynomial));
        assert!(diff(&o.encrypted, &o.clear).0 < 1e-2, "{:?}", diff(&o.encrypted, &o.clear));
        assert_eq!(argmax(&o.encrypted), argmax(&o.polynomial));
    }
    // The stages were timed (two runs).
    assert_eq!(enc.timings.len(), 16);
    // The description names the polynomials and is stable.
    let d = model.describe();
    assert_eq!(d["polynomials"].as_array().unwrap().len(), 3);
    assert_eq!(d["depth"], 14);
    assert_eq!(d["sha256"], Model::build("tiny-attn-v0").unwrap().describe()["sha256"]);
}

/// The polynomial model against the exact one, in the clear, over prompts that are not the
/// calibration set: this is the approximation error alone (no encryption involved).
#[test]
fn polynomial_model_against_the_exact_one() {
    for (id, floor) in [("mlp-v0", 0.9), ("tiny-attn-v0", 0.9)] {
        let model = Model::build(id).unwrap();
        for f in model.describe()["polynomials"].as_array().unwrap() {
            eprintln!(
                "{id}: {} degree {} over {} max error {}",
                f["replaces"], f["degree"], f["range"], f["max_error_on_range"]
            );
        }
        let n = 2000;
        let mut agree = 0;
        let (mut worst, mut mean) = (0.0f64, 0.0);
        for i in 0..n {
            let p = sample_prompt(77, i);
            let (a, b) = (model.polynomial(&p), model.exact(&p));
            agree += (argmax(&a) == argmax(&b)) as usize;
            let (mx, mn) = diff(&a, &b);
            worst = worst.max(mx);
            mean += mn / n as f64;
        }
        let rate = agree as f64 / n as f64;
        eprintln!("{id}: argmax agreement {rate:.4}, max |logit error| {worst:.4}, mean {mean:.5}");
        assert!(rate >= floor, "{id}: {rate}");
    }
}

/// The measurements of docs/fhe.md on a secure parameter set: sizes, timings, accuracy.
fn measure(id: &str, set: &str, prompts: usize) {
    // (`OXINFER_FHE_THREADS=1` for the single-thread figures, `OXINFER_FHE_PROMPTS` for another
    // number of prompts.)
    let prompts = std::env::var("OXINFER_FHE_PROMPTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(prompts);
    if let Some(n) = std::env::var("OXINFER_FHE_THREADS").ok().and_then(|v| v.parse().ok()) {
        crate::pool::init(n);
    }
    let t = std::time::Instant::now();
    let ctx = Context::new(Params::named(set).unwrap());
    let model = Model::build(id).unwrap();
    eprintln!(
        "== {id} on {set} (N = {}, log2 QP = {:.1}, {} threads)",
        ctx.n(),
        ctx.params.log_qp(),
        crate::pool::threads()
    );
    eprintln!("context and model: {:.2}s", t.elapsed().as_secs_f64());
    let mut ent = SeedEntropy::new(b"measure");
    let t = std::time::Instant::now();
    let sk = SecretKey::generate(&ctx, &mut ent);
    let (_, clear) = model.run_clear(ctx.slots(), b"").unwrap();
    let evk = EvalKeys::generate(&ctx, &sk, &clear.plan, &mut ent);
    eprintln!("key generation: {:.2}s", t.elapsed().as_secs_f64());
    let key_bytes: usize = evk
        .relin
        .iter()
        .chain(evk.galois.values())
        .map(|k| wire::switch_key_bytes(&ctx, k.max_level))
        .sum();
    eprintln!(
        "evaluation keys: 1 relinearisation + {} rotation keys, {:.1} MB",
        evk.galois.len(),
        key_bytes as f64 / 1e6
    );
    for s in &clear.stages {
        eprintln!(
            "  stage {:32} levels {:2} -> {:2}: {} ct*ct, {} rotations, {} plain products, {} constant products",
            s.name, s.level_in, s.level_out, s.ct_mul, s.rotations, s.plain_mul, s.const_mul
        );
    }
    let tot = clear.total();
    eprintln!(
        "  total: {} key switches ({} ct*ct, {} rotations), {} plain products",
        tot.key_switches(),
        tot.ct_mul,
        tot.rotations,
        tot.plain_mul
    );
    let mut enc = Encrypted::new(Evaluator::new(ctx.clone(), evk));
    let (mut agree_poly, mut agree_exact) = (0, 0);
    let (mut noise, mut approx) = ((0.0f64, 0.0f64), (0.0f64, 0.0f64));
    for i in 0..prompts {
        let prompt = sample_prompt(1234, i);
        let t = std::time::Instant::now();
        let inputs = encrypt_prompt(&ctx, &sk, &model, &prompt, &mut ent).unwrap();
        let t_enc = t.elapsed().as_secs_f64();
        let in_bytes: usize = inputs.iter().map(|c| wire::write_ciphertext(&ctx, c).len()).sum();
        enc.timings.clear();
        let t = std::time::Instant::now();
        let out = model.run(&mut enc, &inputs).unwrap();
        enc.finish();
        let t_run = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let got = decrypt_output(&ctx, &sk, &model, &out).unwrap();
        let t_dec = t.elapsed().as_secs_f64();
        let (poly, exact) = (model.polynomial(&prompt), model.exact(&prompt));
        agree_poly += (argmax(&got) == argmax(&poly)) as usize;
        agree_exact += (argmax(&got) == argmax(&exact)) as usize;
        let (a, b) = (diff(&got, &poly), diff(&got, &exact));
        noise = (noise.0.max(a.0), noise.1 + a.1 / prompts as f64);
        approx = (approx.0.max(b.0), approx.1 + b.1 / prompts as f64);
        if i == 0 {
            eprintln!(
                "request: {:.2} MB in {} ciphertexts, response: {:.2} MB",
                in_bytes as f64 / 1e6,
                inputs.len(),
                wire::write_ciphertext(&ctx, &out).len() as f64 / 1e6
            );
            eprintln!("encrypt {t_enc:.3}s, evaluate {t_run:.2}s, decrypt {t_dec:.3}s");
            for (name, s) in &enc.timings {
                eprintln!("  {name:32} {s:.2}s");
            }
        }
    }
    eprintln!("over {prompts} prompts:");
    eprintln!(
        "  encrypted vs polynomial model (the scheme's noise): max {:.2e}, mean {:.2e}, argmax agreement {agree_poly}/{prompts}",
        noise.0, noise.1
    );
    eprintln!(
        "  encrypted vs exact model (noise + approximation):   max {:.2e}, mean {:.2e}, argmax agreement {agree_exact}/{prompts}",
        approx.0, approx.1
    );
}

#[test]
#[ignore = "measurement on a secure parameter set: seconds to minutes"]
fn measure_mlp() {
    measure("mlp-v0", "ckks-n14-l5-128", 100);
}

#[test]
#[ignore = "measurement on a secure parameter set: minutes"]
fn measure_tiny_attn() {
    measure("tiny-attn-v0", "ckks-n15-l14-128", 40);
}

#[test]
#[ignore = "accuracy of the encrypted tiny transformer over many prompts, on the insecure test set"]
fn measure_tiny_attn_insecure() {
    measure("tiny-attn-v0", TEST_SET, 200);
}
