//! Parameter sets: ring degree, modulus chain, key-switching moduli, and what their security
//! claim rests on.

use super::math::ntt_primes;
use purecrypto::hash::{Digest, Sha256};

/// What a parameter set's security level is based on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Security {
    /// None: a set for tests. The ring is far too small for its modulus.
    Insecure,
    /// 128 bits (classical) by the parameter table: `log2(Q*P)` is at most the table's bound for
    /// the ring degree, for a uniform ternary secret and an error of standard deviation 3.19
    /// (Bossuat et al., "Security Guidelines for Implementing Homomorphic Encryption", IACR
    /// ePrint 2024/463, table 5.2). Not checked with the lattice estimator here, and the error
    /// used is a centered binomial of standard deviation 3.24, not a discrete Gaussian.
    Table128,
}

impl Security {
    pub fn as_str(self) -> &'static str {
        match self {
            Security::Insecure => "none",
            Security::Table128 => "128-bit-classical/table",
        }
    }
}

/// The largest `log2(Q*P)` for 128-bit classical security with a ternary secret, by `log2(N)`
/// (ePrint 2024/463, table 5.2; the HomomorphicEncryption.org standard of 2018 has 27, 54, 109,
/// 218, 438, 881 for `N = 2^10 .. 2^15`).
pub fn table_max_log_qp(log_n: u32) -> Option<u32> {
    Some(match log_n {
        10 => 26,
        11 => 53,
        12 => 106,
        13 => 214,
        14 => 430,
        15 => 868,
        16 => 1747,
        17 => 3523,
        _ => return None,
    })
}

/// The definition of a parameter set, from which the primes follow ([`ntt_primes`]).
#[derive(Clone, Copy, Debug)]
pub struct ParamSpec {
    pub name: &'static str,
    pub log_n: u32,
    /// Bits of the first prime, which is never rescaled away: it bounds the final message.
    pub q0_bits: u32,
    /// Bits of the other primes of the chain, and `log2` of the default scale.
    pub scale_bits: u32,
    /// Multiplicative levels: the chain has `levels + 1` primes.
    pub levels: usize,
    /// Bits and number of the key-switching primes; also the number of chain primes per
    /// key-switching digit.
    pub special_bits: u32,
    pub alpha: usize,
    pub security: Security,
}

/// The sets this build knows.
pub const SETS: &[ParamSpec] = &[
    ParamSpec {
        name: "insecure-n10-l14",
        log_n: 10,
        q0_bits: 55,
        scale_bits: 40,
        levels: 14,
        special_bits: 60,
        alpha: 3,
        security: Security::Insecure,
    },
    ParamSpec {
        name: "ckks-n14-l5-128",
        log_n: 14,
        q0_bits: 55,
        scale_bits: 40,
        levels: 5,
        special_bits: 60,
        alpha: 2,
        security: Security::Table128,
    },
    ParamSpec {
        name: "ckks-n15-l14-128",
        log_n: 15,
        q0_bits: 55,
        scale_bits: 40,
        levels: 14,
        special_bits: 60,
        alpha: 3,
        security: Security::Table128,
    },
];

/// A parameter set with its primes.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Params {
    pub name: String,
    pub log_n: u32,
    /// The chain `q_0 .. q_L`.
    pub q: Vec<u64>,
    /// The key-switching primes.
    pub p: Vec<u64>,
    pub alpha: usize,
    pub scale_bits: u32,
    pub security: Security,
}

impl Params {
    pub fn from_spec(s: &ParamSpec) -> Self {
        let n = 1usize << s.log_n;
        let mut q = ntt_primes(s.q0_bits, n, 1, &[]);
        q.extend(ntt_primes(s.scale_bits, n, s.levels, &q.clone()));
        let p = ntt_primes(s.special_bits, n, s.alpha, &q);
        let params = Self {
            name: s.name.to_string(),
            log_n: s.log_n,
            q,
            p,
            alpha: s.alpha,
            scale_bits: s.scale_bits,
            security: s.security,
        };
        params.validate().expect("a built-in parameter set is valid");
        params
    }

    pub fn named(name: &str) -> Option<Self> {
        SETS.iter().find(|s| s.name == name).map(Self::from_spec)
    }

    pub fn n(&self) -> usize {
        1 << self.log_n
    }

    pub fn max_level(&self) -> usize {
        self.q.len() - 1
    }

    /// `log2` of the product of every prime: what the security tables bound.
    pub fn log_qp(&self) -> f64 {
        self.q.iter().chain(&self.p).map(|&x| (x as f64).log2()).sum()
    }

    /// The chain primes of key-switching digit `j` at `level`: `q_{j*alpha} ..`, at most `alpha`
    /// of them, none above `level`.
    pub fn digit(&self, j: usize, level: usize) -> std::ops::Range<usize> {
        j * self.alpha..((j + 1) * self.alpha).min(level + 1)
    }

    pub fn digits(&self, level: usize) -> usize {
        (level + 1).div_ceil(self.alpha)
    }

    /// The invariants the arithmetic relies on, and for a set that claims a security level, the
    /// table's bound.
    pub fn validate(&self) -> Result<(), String> {
        let m = 2 * self.n() as u64;
        let all: Vec<u64> = self.q.iter().chain(&self.p).copied().collect();
        if self.q.is_empty() || self.p.len() != self.alpha || self.alpha == 0 {
            return Err("empty chain or wrong number of key-switching primes".into());
        }
        for (i, &x) in all.iter().enumerate() {
            if !super::math::is_prime(x) || x % m != 1 || x >= 1 << super::math::MAX_MODULUS_BITS {
                return Err(format!("{x} is not a prime below 2^61 that is 1 mod 2N"));
            }
            if all[..i].contains(&x) {
                return Err(format!("{x} is listed twice"));
            }
        }
        // Key switching divides by P: the noise it adds is small only when P is larger than
        // every digit's product.
        let log_p: f64 = self.p.iter().map(|&x| (x as f64).log2()).sum();
        for j in 0..self.digits(self.max_level()) {
            let log_d: f64 = self.q[self.digit(j, self.max_level())].iter().map(|&x| (x as f64).log2()).sum();
            if log_d + 8.0 > log_p {
                return Err(format!("digit {j} ({log_d:.0} bits) is not well below P ({log_p:.0} bits)"));
            }
        }
        if self.security == Security::Table128 {
            let max = table_max_log_qp(self.log_n).ok_or("no table entry for this ring degree")?;
            if self.log_qp() > max as f64 {
                return Err(format!("log2(QP) = {:.1} is over the table's {max}", self.log_qp()));
            }
        }
        Ok(())
    }

    /// The canonical description the identifier is the SHA-256 of.
    pub fn describe(&self) -> String {
        let list = |v: &[u64]| v.iter().map(u64::to_string).collect::<Vec<_>>().join(",");
        format!(
            "oxinfer-fhe/0;ckks-rns;n={};q={};p={};alpha={};secret=ternary;error=cbd{}",
            self.n(),
            list(&self.q),
            list(&self.p),
            self.alpha,
            super::rng::ERROR_ETA
        )
    }

    /// The identifier: SHA-256 of [`Params::describe`]. Its first 8 bytes are in every
    /// serialized object.
    pub fn id(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(self.describe().as_bytes());
        h.finalize()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sets_are_valid_and_within_the_table() {
        for s in SETS {
            let p = Params::from_spec(s);
            p.validate().unwrap();
            assert_eq!(p.q.len(), s.levels + 1);
            if s.security == Security::Table128 {
                assert!(p.log_qp() <= table_max_log_qp(s.log_n).unwrap() as f64, "{}", s.name);
            }
            // The digits cover the chain once.
            let covered: Vec<usize> = (0..p.digits(p.max_level())).flat_map(|j| p.digit(j, p.max_level())).collect();
            assert_eq!(covered, (0..p.q.len()).collect::<Vec<_>>());
        }
        // The primes and identifiers as an independent script computed them (Python: the same
        // search order with its own Miller-Rabin, hashlib for the SHA-256 of the description).
        let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
        for (name, id, q0, q1, p_last) in [
            (
                "insecure-n10-l14",
                "a8580c2c107fe0dfd823935614eded0b5decf151db5674cea684c7747ddedcf8",
                36028797018972161u64,
                1099511592961u64,
                1152921504606902273u64,
            ),
            (
                "ckks-n14-l5-128",
                "7cfb7900ed178611d71f044fd8b93afef40d1f8db5062d587d577869442a3e1a",
                36028797019389953,
                1099511922689,
                1152921504606683137,
            ),
            (
                "ckks-n15-l14-128",
                "7035c1b04757e2060dce707c009b236145c7197dd3f7d8d8865c2d6007eb27b3",
                36028797019488257,
                1099512938497,
                1152921504614055937,
            ),
        ] {
            let p = Params::named(name).unwrap();
            assert_eq!((p.q[0], p.q[1], *p.p.last().unwrap()), (q0, q1, p_last), "{name}");
            assert_eq!(hex(&p.id()), id, "{name}");
        }
        // The test set would not pass as a secure one.
        let mut t = Params::named("insecure-n10-l14").unwrap();
        t.security = Security::Table128;
        assert!(t.validate().is_err());
    }
}
