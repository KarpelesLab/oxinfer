//! The wire format, version 0 (docs/fhe.md, "Wire format"): ciphertexts, switching keys, the
//! public key, and the container that carries several objects in one body.
//!
//! Every integer is little-endian. A polynomial travels as its coefficients (not its NTT values),
//! limb after limb in the order of the parameter set's primes, each coefficient in the fewest
//! whole bytes that hold its prime. A reader rejects anything that is not exactly what it
//! expects: the lengths, the reserved bytes, every coefficient against its prime.

use super::cipher::Ciphertext;
use super::context::{Context, Limbs};
use super::keys::{PublicKey, SwitchKey, uniform_ntt};
use anyhow::{Result, bail, ensure};

pub const MAGIC: &[u8; 4] = b"OXFH";
pub const CONTAINER_MAGIC: &[u8; 4] = b"OXFB";
pub const VERSION: u8 = 0;
pub const KIND_CIPHERTEXT: u8 = 1;
pub const KIND_SWITCH_KEY: u8 = 2;
pub const KIND_PUBLIC_KEY: u8 = 3;
/// Flag bit 0: the second polynomial of each pair is replaced by (or derived from) a 32-byte seed.
pub const FLAG_SEEDED: u8 = 1;
const HEADER: usize = 16;

/// Bytes per coefficient of the prime at index `i`.
pub fn coeff_bytes(ctx: &Context, i: usize) -> usize {
    (ctx.modulus(i).bits() as usize).div_ceil(8)
}

/// Bytes of a polynomial over the primes `idx`.
pub fn poly_bytes(ctx: &Context, idx: &[usize]) -> usize {
    idx.iter().map(|&i| coeff_bytes(ctx, i) * ctx.n()).sum()
}

/// Bytes of a serialized ciphertext at `level`.
pub fn ciphertext_bytes(ctx: &Context, level: usize, seeded: bool) -> usize {
    let p = poly_bytes(ctx, &ctx.q_idx(level));
    HEADER + 12 + p + if seeded { 32 } else { p }
}

/// Bytes of a serialized switching key for `max_level`.
pub fn switch_key_bytes(ctx: &Context, max_level: usize) -> usize {
    HEADER + 8 + 32 + ctx.params.digits(max_level) * poly_bytes(ctx, &ctx.qp_idx(max_level))
}

fn header(ctx: &Context, kind: u8, flags: u8) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&[VERSION, kind, flags, 0]);
    out.extend_from_slice(&ctx.id()[..8]);
    out
}

/// Checks the header, returns the flags and the rest.
fn open<'a>(ctx: &Context, bytes: &'a [u8], kind: u8) -> Result<(u8, &'a [u8])> {
    ensure!(bytes.len() >= HEADER, "truncated object");
    ensure!(&bytes[..4] == MAGIC, "not an oxinfer FHE object");
    ensure!(bytes[4] == VERSION, "format version {} (this build reads {VERSION})", bytes[4]);
    ensure!(bytes[5] == kind, "object kind {} where {kind} was expected", bytes[5]);
    ensure!(bytes[6] & !FLAG_SEEDED == 0 && bytes[7] == 0, "unknown flags or reserved bytes set");
    ensure!(bytes[8..16] == ctx.id()[..8], "made for another parameter set");
    Ok((bytes[6], &bytes[HEADER..]))
}

/// Appends a polynomial given in NTT values.
fn put_poly(ctx: &Context, idx: &[usize], ntt: &[Vec<u64>], out: &mut Vec<u8>) {
    let mut c = ntt.to_vec();
    ctx.intt(idx, &mut c);
    for (limb, &i) in c.iter().zip(idx) {
        let w = coeff_bytes(ctx, i);
        for &x in limb {
            out.extend_from_slice(&x.to_le_bytes()[..w]);
        }
    }
}

/// Reads a polynomial, to NTT values; advances `bytes`.
fn get_poly(ctx: &Context, idx: &[usize], bytes: &mut &[u8]) -> Result<Limbs> {
    let n = ctx.n();
    let mut limbs = Vec::with_capacity(idx.len());
    for &i in idx {
        let w = coeff_bytes(ctx, i);
        ensure!(bytes.len() >= w * n, "truncated polynomial");
        let (head, rest) = bytes.split_at(w * n);
        *bytes = rest;
        let q = ctx.modulus(i).q;
        let mut limb = Vec::with_capacity(n);
        let mut over = false;
        for c in head.chunks_exact(w) {
            let mut b = [0u8; 8];
            b[..w].copy_from_slice(c);
            let v = u64::from_le_bytes(b);
            over |= v >= q;
            limb.push(v);
        }
        ensure!(!over, "a coefficient is not below its prime");
        limbs.push(limb);
    }
    ctx.ntt(idx, &mut limbs);
    Ok(limbs)
}

fn take<'a>(bytes: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    ensure!(bytes.len() >= n, "truncated object");
    let (head, rest) = bytes.split_at(n);
    *bytes = rest;
    Ok(head)
}

pub fn write_ciphertext(ctx: &Context, ct: &Ciphertext) -> Vec<u8> {
    assert_eq!(ct.c.len(), 2);
    let idx = ctx.q_idx(ct.level);
    let mut out = header(ctx, KIND_CIPHERTEXT, if ct.seed.is_some() { FLAG_SEEDED } else { 0 });
    out.extend_from_slice(&[ct.level as u8, 2, 0, 0]);
    out.extend_from_slice(&ct.scale.to_le_bytes());
    put_poly(ctx, &idx, &ct.c[0], &mut out);
    match &ct.seed {
        Some(s) => out.extend_from_slice(s),
        None => put_poly(ctx, &idx, &ct.c[1], &mut out),
    }
    out
}

pub fn read_ciphertext(ctx: &Context, bytes: &[u8]) -> Result<Ciphertext> {
    let (flags, mut b) = open(ctx, bytes, KIND_CIPHERTEXT)?;
    let h = take(&mut b, 12)?;
    let level = h[0] as usize;
    ensure!(level <= ctx.max_level(), "level {level} is over the chain's {}", ctx.max_level());
    ensure!(h[1] == 2 && h[2] == 0 && h[3] == 0, "a ciphertext has two polynomials");
    let scale = f64::from_le_bytes(h[4..12].try_into().unwrap());
    let log_q: f64 = ctx.params.q[..=level].iter().map(|&q| (q as f64).log2()).sum();
    ensure!(
        scale.is_finite() && scale >= 1.0 && scale.log2() + 1.0 < log_q,
        "scale out of range"
    );
    let idx = ctx.q_idx(level);
    let c0 = get_poly(ctx, &idx, &mut b)?;
    let (c1, seed) = if flags & FLAG_SEEDED != 0 {
        let seed: [u8; 32] = take(&mut b, 32)?.try_into().unwrap();
        (uniform_ntt(ctx, &idx, &seed, 0), Some(seed))
    } else {
        (get_poly(ctx, &idx, &mut b)?, None)
    };
    ensure!(b.is_empty(), "{} bytes after the ciphertext", b.len());
    Ok(Ciphertext {
        c: vec![c0, c1],
        level,
        scale,
        seed,
    })
}

/// A switching key: always in the seeded form (the `b_j` only, the `a_j` from the seed).
pub fn write_switch_key(ctx: &Context, key: &SwitchKey) -> Vec<u8> {
    let idx = ctx.qp_idx(key.max_level);
    let mut out = header(ctx, KIND_SWITCH_KEY, FLAG_SEEDED);
    out.extend_from_slice(&[key.max_level as u8, key.b.len() as u8, 0, 0]);
    out.extend_from_slice(&key.galois.to_le_bytes());
    out.extend_from_slice(&key.seed);
    for b in &key.b {
        put_poly(ctx, &idx, b, &mut out);
    }
    out
}

pub fn read_switch_key(ctx: &Context, bytes: &[u8]) -> Result<SwitchKey> {
    let (flags, mut b) = open(ctx, bytes, KIND_SWITCH_KEY)?;
    ensure!(flags & FLAG_SEEDED != 0, "a switching key travels in the seeded form");
    let h = take(&mut b, 8)?;
    let max_level = h[0] as usize;
    ensure!(
        max_level <= ctx.max_level(),
        "level {max_level} is over the chain's {}",
        ctx.max_level()
    );
    ensure!(
        h[1] as usize == ctx.params.digits(max_level) && h[2] == 0 && h[3] == 0,
        "wrong number of digits"
    );
    let galois = u32::from_le_bytes(h[4..8].try_into().unwrap());
    ensure!(
        galois == 0 || (galois % 2 == 1 && (galois as usize) < 2 * ctx.n()),
        "{galois} is not a Galois element"
    );
    let seed: [u8; 32] = take(&mut b, 32)?.try_into().unwrap();
    let idx = ctx.qp_idx(max_level);
    ensure!(b.len() == h[1] as usize * poly_bytes(ctx, &idx), "wrong length for a switching key");
    let mut bs = Vec::with_capacity(h[1] as usize);
    for _ in 0..h[1] {
        bs.push(get_poly(ctx, &idx, &mut b)?);
    }
    Ok(SwitchKey {
        max_level,
        galois,
        seed,
        a: SwitchKey::expand_a(ctx, &seed, max_level),
        b: bs,
    })
}

pub fn write_public_key(ctx: &Context, key: &PublicKey) -> Vec<u8> {
    let mut out = header(ctx, KIND_PUBLIC_KEY, FLAG_SEEDED);
    out.extend_from_slice(&key.seed);
    put_poly(ctx, &ctx.q_idx(ctx.max_level()), &key.b, &mut out);
    out
}

pub fn read_public_key(ctx: &Context, bytes: &[u8]) -> Result<PublicKey> {
    let (flags, mut b) = open(ctx, bytes, KIND_PUBLIC_KEY)?;
    ensure!(flags & FLAG_SEEDED != 0, "a public key travels in the seeded form");
    let seed: [u8; 32] = take(&mut b, 32)?.try_into().unwrap();
    let idx = ctx.q_idx(ctx.max_level());
    let pb = get_poly(ctx, &idx, &mut b)?;
    ensure!(b.is_empty(), "{} bytes after the public key", b.len());
    Ok(PublicKey {
        seed,
        a: uniform_ntt(ctx, &idx, &seed, 0),
        b: pb,
    })
}

/// The kind and, for a switching key, the level and Galois element of an object, from its first
/// bytes alone (what a server checks before it stores an upload).
pub fn peek_switch_key(bytes: &[u8]) -> Result<(usize, u32)> {
    ensure!(bytes.len() >= HEADER + 8, "truncated object");
    ensure!(
        &bytes[..4] == MAGIC && bytes[4] == VERSION && bytes[5] == KIND_SWITCH_KEY,
        "not a switching key"
    );
    Ok((
        bytes[HEADER] as usize,
        u32::from_le_bytes(bytes[HEADER + 4..HEADER + 8].try_into().unwrap()),
    ))
}

/// Several objects in one body: `"OXFB"`, the version, the count, two zero bytes, then each
/// object after its length (u32).
pub fn write_container(objects: &[Vec<u8>]) -> Vec<u8> {
    assert!(objects.len() < 256);
    let mut out = Vec::with_capacity(8 + objects.iter().map(|o| o.len() + 4).sum::<usize>());
    out.extend_from_slice(CONTAINER_MAGIC);
    out.extend_from_slice(&[VERSION, objects.len() as u8, 0, 0]);
    for o in objects {
        out.extend_from_slice(&(o.len() as u32).to_le_bytes());
        out.extend_from_slice(o);
    }
    out
}

pub fn read_container(bytes: &[u8]) -> Result<Vec<&[u8]>> {
    ensure!(bytes.len() >= 8 && &bytes[..4] == CONTAINER_MAGIC, "not an oxinfer FHE container");
    ensure!(
        bytes[4] == VERSION && bytes[6] == 0 && bytes[7] == 0,
        "container version or reserved bytes"
    );
    let mut b = &bytes[8..];
    let mut out = Vec::with_capacity(bytes[5] as usize);
    for _ in 0..bytes[5] {
        let len = u32::from_le_bytes(take(&mut b, 4)?.try_into().unwrap()) as usize;
        out.push(take(&mut b, len)?);
    }
    if !b.is_empty() {
        bail!("{} bytes after the container's last object", b.len());
    }
    Ok(out)
}
