//! Tests of the scheme and the wire format, on the insecure test parameter set (fast). The
//! circuits and the models are in `circuit_tests.rs`.

use super::cipher::{Ciphertext, Evaluator, Plaintext, decrypt, encrypt, encrypt_public};
use super::context::{Backend, Context, CpuBackend};
use super::encode::C64;
use super::keys::{EvalKeys, KeyPlan, PublicKey, SecretKey, SwitchKey};
use super::params::Params;
use super::rng::SeedEntropy;
use super::wire;
use std::sync::Arc;

pub(super) const TEST_SET: &str = "insecure-n10-l14";

pub(super) fn ctx() -> Arc<Context> {
    Context::new(Params::named(TEST_SET).unwrap())
}

pub(super) struct Lcg(pub(super) u64);
impl Lcg {
    pub(super) fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
    pub(super) fn slots(&mut self, n: usize) -> Vec<C64> {
        (0..n).map(|_| C64::new(self.unit(), self.unit())).collect()
    }
    pub(super) fn reals(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.unit()).collect()
    }
}

pub(super) fn max_err(a: &[C64], b: &[C64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x.re - y.re).abs().max((x.im - y.im).abs()))
        .fold(0.0, f64::max)
}

pub(super) fn real(v: &[f64]) -> Vec<C64> {
    v.iter().map(|&x| C64::new(x, 0.0)).collect()
}

fn keys(ctx: &Context, sk: &SecretKey, rotations: &[usize], level: usize) -> EvalKeys {
    let plan = KeyPlan {
        relin: Some(level),
        rotations: rotations.iter().map(|&r| (r, level)).collect(),
    };
    EvalKeys::generate(ctx, sk, &plan, &mut SeedEntropy::new(b"eval keys"))
}

#[test]
fn encrypt_decrypt_within_the_error_bound() {
    let ctx = ctx();
    let mut ent = SeedEntropy::new(b"roundtrip");
    let sk = SecretKey::generate(&ctx, &mut ent);
    let pk = PublicKey::generate(&ctx, &sk, &mut ent);
    let mut r = Lcg(3);
    for level in [0, 1, 5, ctx.max_level()] {
        let z = r.slots(ctx.slots());
        let scale = (40f64).exp2();
        let pt = Plaintext::encode(&ctx, &z, level, scale).unwrap();
        // The encoding alone: half a unit per coefficient.
        assert!(max_err(&pt.decode(&ctx), &z) < 1e-8);
        for ct in [encrypt(&ctx, &sk, &pt, &mut ent), encrypt_public(&ctx, &pk, &pt, &mut ent)] {
            let got = decrypt(&ctx, &sk, &ct).unwrap().decode(&ctx);
            // The error is a few units per coefficient times at most N: far below 2^-20.
            let err = max_err(&got, &z);
            assert!(err < 1e-6, "level {level}: {err}");
            assert!(err > 0.0);
        }
    }
}

#[test]
fn another_key_decrypts_to_noise() {
    let ctx = ctx();
    let mut ent = SeedEntropy::new(b"wrong key");
    let (sk, other) = (SecretKey::generate(&ctx, &mut ent), SecretKey::generate(&ctx, &mut ent));
    let z = Lcg(4).slots(ctx.slots());
    let ct = encrypt(&ctx, &sk, &Plaintext::encode(&ctx, &z, 3, (40f64).exp2()).unwrap(), &mut ent);
    let got = decrypt(&ctx, &other, &ct).unwrap().decode(&ctx);
    // Values of the size of the modulus over the scale, not of the message.
    let big = got.iter().filter(|c| c.re.abs() > 1e6).count();
    assert!(big > ctx.slots() * 9 / 10, "{big}");
    // The same seed gives the same key.
    let again = SecretKey::from_seed(&ctx, *sk.seed());
    assert!(max_err(&decrypt(&ctx, &again, &ct).unwrap().decode(&ctx), &z) < 1e-6);
}

#[test]
fn additions_and_plaintext_products() {
    let ctx = ctx();
    let mut ent = SeedEntropy::new(b"linear");
    let sk = SecretKey::generate(&ctx, &mut ent);
    let ev = Evaluator::new(ctx.clone(), EvalKeys::default());
    let mut r = Lcg(5);
    let (a, b) = (r.slots(ctx.slots()), r.slots(ctx.slots()));
    let scale = (40f64).exp2();
    let enc = |z: &[C64], ent: &mut SeedEntropy| encrypt(&ctx, &sk, &Plaintext::encode(&ctx, z, 4, scale).unwrap(), ent);
    let (ca, cb) = (enc(&a, &mut ent), enc(&b, &mut ent));
    let dec = |c: &Ciphertext| decrypt(&ctx, &sk, c).unwrap().decode(&ctx);
    let sum: Vec<C64> = a.iter().zip(&b).map(|(x, y)| C64::new(x.re + y.re, x.im + y.im)).collect();
    assert!(max_err(&dec(&ev.add(&ca, &cb).unwrap()), &sum) < 1e-6);
    let diff: Vec<C64> = a.iter().zip(&b).map(|(x, y)| C64::new(x.re - y.re, x.im - y.im)).collect();
    assert!(max_err(&dec(&ev.sub(&ca, &cb).unwrap()), &diff) < 1e-6);
    let pb = Plaintext::encode(&ctx, &b, 4, scale).unwrap();
    assert!(max_err(&dec(&ev.add_plain(&ca, &pb).unwrap()), &sum) < 1e-6);
    // A plaintext product, then a rescale: the scale comes back near 2^40, one level down.
    let prod: Vec<C64> = a
        .iter()
        .zip(&b)
        .map(|(x, y)| C64::new(x.re * y.re - x.im * y.im, x.re * y.im + x.im * y.re))
        .collect();
    let p = ev.rescale(&ev.mul_plain(&ca, &pb).unwrap()).unwrap();
    assert_eq!(p.level, 3);
    assert!((p.scale.log2() - 40.0).abs() < 1e-3);
    assert!(max_err(&dec(&p), &prod) < 1e-6);
    // Constants.
    let c = ev.rescale(&ev.mul_const(&ca, -2.5, scale).unwrap()).unwrap();
    let want: Vec<C64> = a.iter().map(|x| C64::new(-2.5 * x.re + 0.25, -2.5 * x.im)).collect();
    assert!(max_err(&dec(&ev.add_const(&c, 0.25).unwrap()), &want) < 1e-6);
}

/// The product of two ciphertexts against integer arithmetic done without the scheme: the
/// decrypted polynomial is the negacyclic product of the two plaintext polynomials over the
/// integers (128-bit, exact), up to the noise.
#[test]
fn multiplication_matches_the_integer_reference() {
    let ctx = ctx();
    let n = ctx.n();
    let mut ent = SeedEntropy::new(b"mul reference");
    let sk = SecretKey::generate(&ctx, &mut ent);
    let ev = Evaluator::new(ctx.clone(), keys(&ctx, &sk, &[], ctx.max_level()));
    let mut r = Lcg(6);
    let level = ctx.max_level();
    // Plaintext polynomials with coefficients of about 30 bits.
    let scale = (30f64).exp2();
    let (za, zb) = (r.slots(ctx.slots()), r.slots(ctx.slots()));
    let (pa, pb) = (
        Plaintext::encode(&ctx, &za, level, scale).unwrap(),
        Plaintext::encode(&ctx, &zb, level, scale).unwrap(),
    );
    let ints = |p: &Plaintext| -> Vec<i128> {
        let mut c = p.limbs.clone();
        ctx.intt(&ctx.q_idx(level), &mut c);
        super::encode::centered(&ctx, &c).iter().map(|&x| x as i128).collect()
    };
    let (ia, ib) = (ints(&pa), ints(&pb));
    let mut want = vec![0i128; n];
    for i in 0..n {
        for j in 0..n {
            let p = ia[i] * ib[j];
            if i + j < n {
                want[i + j] += p;
            } else {
                want[i + j - n] -= p;
            }
        }
    }
    let prod = ev
        .mul(&encrypt(&ctx, &sk, &pa, &mut ent), &encrypt(&ctx, &sk, &pb, &mut ent))
        .unwrap();
    assert_eq!(prod.c.len(), 2);
    let mut got = decrypt(&ctx, &sk, &prod).unwrap().limbs;
    ctx.intt(&ctx.q_idx(level), &mut got);
    let got = super::encode::centered(&ctx, &got);
    // The products are around 2^65; the noise (message times fresh error, plus the key switch)
    // stays below 2^50.
    let worst = got.iter().zip(&want).map(|(g, &w)| (g - w as f64).abs()).fold(0.0, f64::max);
    let size = want.iter().map(|&w| (w as f64).abs()).fold(0.0, f64::max);
    eprintln!("products up to 2^{:.1}, largest difference 2^{:.1}", size.log2(), worst.log2());
    assert!(size > (50f64).exp2(), "{size}");
    assert!(worst < size / (1u64 << 12) as f64, "2^{:.1}", worst.log2());
    // And in the slots.
    let slots: Vec<C64> = za
        .iter()
        .zip(&zb)
        .map(|(x, y)| C64::new(x.re * y.re - x.im * y.im, x.re * y.im + x.im * y.re))
        .collect();
    assert!(max_err(&decrypt(&ctx, &sk, &prod).unwrap().decode(&ctx), &slots) < 1e-5);
}

#[test]
fn a_chain_of_squarings_down_to_level_zero() {
    let ctx = ctx();
    let mut ent = SeedEntropy::new(b"squarings");
    let sk = SecretKey::generate(&ctx, &mut ent);
    let ev = Evaluator::new(ctx.clone(), keys(&ctx, &sk, &[], ctx.max_level()));
    let x: Vec<f64> = Lcg(7).reals(ctx.slots()).iter().map(|v| 0.9 + 0.1 * v).collect();
    let top = ctx.max_level();
    let mut ct = encrypt(
        &ctx,
        &sk,
        &Plaintext::encode(&ctx, &real(&x), top, ctx.scale_at(top)).unwrap(),
        &mut ent,
    );
    let mut want = x.clone();
    for level in (0..top).rev() {
        ct = ev.rescale(&ev.mul(&ct, &ct).unwrap()).unwrap();
        want.iter_mut().for_each(|v| *v *= *v);
        assert_eq!(ct.level, level);
        // The scale follows the canonical chain.
        assert!((ct.scale / ctx.scale_at(level) - 1.0).abs() < 1e-12);
    }
    let got = decrypt(&ctx, &sk, &ct).unwrap().decode(&ctx);
    // x^(2^14): the relative error doubles at each squaring.
    assert!(max_err(&got, &real(&want)) < 1e-3, "{}", max_err(&got, &real(&want)));
    assert!(ev.rescale(&ct).is_err());
}

#[test]
fn rotation_and_conjugation() {
    let ctx = ctx();
    let mut ent = SeedEntropy::new(b"rotations");
    let sk = SecretKey::generate(&ctx, &mut ent);
    let n = ctx.slots();
    let mut k = keys(&ctx, &sk, &[1, 7, n - 1], ctx.max_level());
    k.insert(SwitchKey::galois(&ctx, &sk, ctx.galois_conjugate(), ctx.max_level(), &mut ent));
    let ev = Evaluator::new(ctx.clone(), k);
    let z = Lcg(8).slots(n);
    for level in [ctx.max_level(), 4, 0] {
        let ct = encrypt(&ctx, &sk, &Plaintext::encode(&ctx, &z, level, (40f64).exp2()).unwrap(), &mut ent);
        for r in [1usize, 7, n - 1] {
            let got = decrypt(&ctx, &sk, &ev.rotate(&ct, r).unwrap()).unwrap().decode(&ctx);
            let want: Vec<C64> = (0..n).map(|i| z[(i + r) % n]).collect();
            assert!(max_err(&got, &want) < 1e-6, "level {level} rotation {r}: {}", max_err(&got, &want));
        }
        let got = decrypt(&ctx, &sk, &ev.conjugate(&ct).unwrap()).unwrap().decode(&ctx);
        let want: Vec<C64> = z.iter().map(|c| C64::new(c.re, -c.im)).collect();
        assert!(max_err(&got, &want) < 1e-6);
        assert!(ev.rotate(&ct, 2).is_err(), "no key for a rotation by 2");
    }
}

/// A key made for a level serves that level and those below (including one that cuts its last
/// digit short), and is refused above.
#[test]
fn keys_are_made_for_a_level() {
    let ctx = ctx();
    let mut ent = SeedEntropy::new(b"levels");
    let sk = SecretKey::generate(&ctx, &mut ent);
    let ev = Evaluator::new(ctx.clone(), keys(&ctx, &sk, &[3], 4));
    assert_eq!(ev.keys.relin.as_ref().unwrap().b.len(), 2);
    assert_eq!(ev.keys.relin.as_ref().unwrap().b[0].len(), 5 + 3);
    let n = ctx.slots();
    let z = Lcg(9).reals(n);
    for level in 0..=5 {
        let ct = encrypt(
            &ctx,
            &sk,
            &Plaintext::encode(&ctx, &real(&z), level, ctx.scale_at(level)).unwrap(),
            &mut ent,
        );
        if level == 5 {
            assert!(ev.rotate(&ct, 3).is_err() && ev.mul(&ct, &ct).is_err());
            continue;
        }
        let got = decrypt(&ctx, &sk, &ev.rotate(&ct, 3).unwrap()).unwrap().decode(&ctx);
        let want: Vec<f64> = (0..n).map(|i| z[(i + 3) % n]).collect();
        assert!(max_err(&got, &real(&want)) < 1e-6, "level {level}");
        if level > 0 {
            let sq = ev.rescale(&ev.mul(&ct, &ct).unwrap()).unwrap();
            let want: Vec<f64> = z.iter().map(|v| v * v).collect();
            assert!(
                max_err(&decrypt(&ctx, &sk, &sq).unwrap().decode(&ctx), &real(&want)) < 1e-6,
                "level {level}"
            );
        }
    }
}

#[test]
fn mismatched_operands_are_errors() {
    let ctx = ctx();
    let mut ent = SeedEntropy::new(b"invariants");
    let sk = SecretKey::generate(&ctx, &mut ent);
    let ev = Evaluator::new(ctx.clone(), EvalKeys::default());
    let z = Lcg(10).slots(ctx.slots());
    let enc =
        |level: usize, scale: f64, ent: &mut SeedEntropy| encrypt(&ctx, &sk, &Plaintext::encode(&ctx, &z, level, scale).unwrap(), ent);
    let s = (40f64).exp2();
    let (a, lower, other) = (enc(3, s, &mut ent), enc(2, s, &mut ent), enc(3, s * 1.001, &mut ent));
    assert!(ev.add(&a, &lower).is_err());
    assert!(ev.add(&a, &other).is_err());
    assert!(ev.sub(&a, &other).is_err());
    assert!(ev.add(&a, &a).is_ok());
    assert!(ev.mul(&a, &a).is_err(), "no relinearisation key");
    assert!(ev.add_plain(&a, &Plaintext::encode(&ctx, &z, 3, s * 2.0).unwrap()).is_err());
    assert!(ev.mul_plain(&a, &Plaintext::encode(&ctx, &z, 2, s).unwrap()).is_err());
    assert!(ev.mod_drop(&a, 4).is_err());
    // A scale the modulus cannot hold.
    assert!(ev.mul_const(&enc(0, s, &mut ent), 1.0, s).is_err());
    assert!(Plaintext::encode(&ctx, &z[..3], 3, s).is_err());
    assert!(Plaintext::encode(&ctx, &z, ctx.max_level() + 1, s).is_err());
}

#[test]
fn base_conversion_is_exact_up_to_a_multiple_of_the_source() {
    let ctx = ctx();
    let from = [1usize, 2];
    let to = [0usize, 5, ctx.params.q.len()];
    let e = ctx.params.q[1] as u128 * ctx.params.q[2] as u128;
    let mut r = Lcg(11);
    let vals: Vec<u128> = (0..ctx.n())
        .map(|_| ((r.unit().abs() * 1e18) as u128 * (r.unit().abs() * 1e6) as u128) % e)
        .collect();
    let a: Vec<Vec<u64>> = from
        .iter()
        .map(|&i| vals.iter().map(|&v| (v % ctx.params.q[i] as u128) as u64).collect())
        .collect();
    let out = CpuBackend.base_convert(&ctx.tables, &from, &a, &to);
    for (k, &t) in to.iter().enumerate() {
        let q = ctx.modulus(t).q as u128;
        for (c, &v) in vals.iter().enumerate() {
            let got = out[k][c] as u128;
            assert!((0..2u128).any(|u| (v + u * e) % q == got), "target {t} coefficient {c}");
        }
    }
}

#[test]
fn wire_round_trips_and_rejects() {
    let ctx = ctx();
    let mut ent = SeedEntropy::new(b"wire");
    let sk = SecretKey::generate(&ctx, &mut ent);
    let z = Lcg(12).slots(ctx.slots());
    let fresh = encrypt(&ctx, &sk, &Plaintext::encode(&ctx, &z, 6, ctx.scale_at(6)).unwrap(), &mut ent);
    // Seeded: one polynomial and 32 bytes; the reader rebuilds the same ciphertext.
    let bytes = wire::write_ciphertext(&ctx, &fresh);
    assert_eq!(bytes.len(), wire::ciphertext_bytes(&ctx, 6, true));
    assert_eq!(wire::read_ciphertext(&ctx, &bytes).unwrap(), fresh);
    // The header, byte for byte: magic, version 0, kind 1, flags 1, reserved, the set's id,
    // level 6, two polynomials, reserved, the scale.
    assert_eq!(&bytes[..8], b"OXFH\x00\x01\x01\x00");
    assert_eq!(&bytes[8..16], &ctx.id()[..8]);
    assert_eq!(&bytes[16..20], &[6, 2, 0, 0]);
    assert_eq!(bytes[20..28], ctx.scale_at(6).to_le_bytes());
    // The first coefficient of c0 modulo q_0 (55 bits: 7 bytes).
    let mut c0 = fresh.c[0].clone();
    ctx.intt(&ctx.q_idx(6), &mut c0);
    assert_eq!(wire::coeff_bytes(&ctx, 0), 7);
    assert_eq!(bytes[28..35], c0[0][0].to_le_bytes()[..7]);
    assert_eq!(bytes[bytes.len() - 32..], fresh.seed.unwrap());
    // Unseeded.
    let mut plain = fresh.clone();
    plain.seed = None;
    let bytes2 = wire::write_ciphertext(&ctx, &plain);
    assert_eq!(bytes2.len(), wire::ciphertext_bytes(&ctx, 6, false));
    assert_eq!(wire::read_ciphertext(&ctx, &bytes2).unwrap(), plain);
    // Keys.
    let key = SwitchKey::galois(&ctx, &sk, ctx.galois_element(5), 7, &mut ent);
    let kb = wire::write_switch_key(&ctx, &key);
    assert_eq!(kb.len(), wire::switch_key_bytes(&ctx, 7));
    assert_eq!(wire::read_switch_key(&ctx, &kb).unwrap(), key);
    assert_eq!(wire::peek_switch_key(&kb).unwrap(), (7, ctx.galois_element(5) as u32));
    let pk = PublicKey::generate(&ctx, &sk, &mut ent);
    assert_eq!(wire::read_public_key(&ctx, &wire::write_public_key(&ctx, &pk)).unwrap(), pk);
    // Containers.
    let c = wire::write_container(&[bytes.clone(), kb.clone()]);
    assert_eq!(wire::read_container(&c).unwrap(), [&bytes[..], &kb[..]]);
    assert!(wire::read_container(&c[..c.len() - 1]).is_err());
    // What a reader refuses.
    let bad = |f: &dyn Fn(&mut Vec<u8>)| {
        let mut b = bytes.clone();
        f(&mut b);
        wire::read_ciphertext(&ctx, &b).is_err()
    };
    assert!(bad(&|b| b[0] = b'X'));
    assert!(bad(&|b| b[4] = 1));
    assert!(bad(&|b| b[5] = 2));
    assert!(bad(&|b| b[6] = 3));
    assert!(bad(&|b| b[7] = 1));
    assert!(bad(&|b| b[8] ^= 1));
    assert!(bad(&|b| b[16] = 14));
    assert!(bad(&|b| b[16] = 5), "a level that does not match the length");
    assert!(bad(&|b| b[17] = 3));
    assert!(bad(&|b| b[20..28].copy_from_slice(&f64::NAN.to_le_bytes())));
    assert!(bad(&|b| b[28..35].fill(0xff)), "a coefficient over its prime");
    assert!(bad(&|b| b.push(0)));
    assert!(bad(&|b| {
        b.pop();
    }));
    assert!(wire::read_switch_key(&ctx, &bytes).is_err());
    let mut k2 = kb.clone();
    k2[20] = 4;
    assert!(wire::read_switch_key(&ctx, &k2).is_err(), "an even Galois element");
    // Another parameter set does not read it.
    let other = Context::new(Params::named("ckks-n14-l5-128").unwrap());
    assert!(wire::read_ciphertext(&other, &bytes).is_err());
}

#[test]
fn flooded_decoding_adds_the_noise_asked_for() {
    let ctx = ctx();
    let mut ent = SeedEntropy::new(b"flood");
    let sk = SecretKey::generate(&ctx, &mut ent);
    let z = Lcg(13).slots(ctx.slots());
    let ct = encrypt(&ctx, &sk, &Plaintext::encode(&ctx, &z, 2, (40f64).exp2()).unwrap(), &mut ent);
    let pt = decrypt(&ctx, &sk, &ct).unwrap();
    let quiet = max_err(&pt.decode(&ctx), &z);
    // 2^20 per coefficient: about 2^-20 * sqrt(N) in the slots.
    let loud = max_err(&pt.decode_flooded(&ctx, (20f64).exp2(), &mut ent), &z);
    assert!(quiet < 1e-7 && loud > 1e-6 && loud < 1e-3, "{quiet} {loud}");
}
