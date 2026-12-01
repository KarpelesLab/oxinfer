//! Inference over fully homomorphic encryption: an experimental track (docs/fhe.md).
//!
//! **Research code, unaudited. Do not use it for data that needs protection.**
//!
//! The client encrypts its input, the server computes on ciphertexts with the model's weights in
//! the clear, the client decrypts the result; the server never holds the secret key. The scheme
//! is CKKS in its RNS variant, leveled (no bootstrapping), written here in plain Rust:
//!
//! - [`math`]: modular arithmetic and the negacyclic NTT.
//! - [`params`]: the parameter sets and what their security claim rests on.
//! - [`rng`]: entropy, seed expansion (SHAKE256) and the samplers.
//! - [`context`]: a parameter set with its tables, and the [`context::Backend`] seam (NTT, base
//!   conversion, key switching) where a GPU or an external library would come in.
//! - [`encode`]: the canonical embedding (slots).
//! - [`keys`], [`cipher`]: key generation, encryption, decryption, the homomorphic operations.
//! - [`wire`]: the byte format of docs/fhe.md.
//! - [`circuit`]: computing on encrypted vectors with plaintext weights (linear maps by
//!   diagonals, polynomial activations and their fitting, depth and key accounting), written once
//!   over an [`circuit::Engine`] that is either the real evaluator, a plaintext reference or a
//!   tracer.
//! - [`model`]: the prototype models.
//!
//! Only the client side (encode, encrypt, decrypt, key generation) and the evaluation are here;
//! the HTTP endpoints are `oxinfer::server::fhe`, the client command `oxinfer fhe`.

pub mod cipher;
pub mod circuit;
pub mod context;
pub mod encode;
pub mod keys;
pub mod math;
pub mod model;
pub mod params;
pub mod rng;
pub mod wire;

#[cfg(test)]
mod circuit_tests;
#[cfg(test)]
mod tests;

pub use cipher::{Ciphertext, Evaluator, Plaintext, decrypt, encrypt, encrypt_public};
pub use context::{Backend, Context, CpuBackend};
pub use encode::C64;
pub use keys::{EvalKeys, KeyPlan, PublicKey, SecretKey, SwitchKey};
pub use params::{Params, Security};

/// The protocol's name and version (docs/fhe.md).
pub const PROTOCOL: &str = "oxinfer-fhe/0";
