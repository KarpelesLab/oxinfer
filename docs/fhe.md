# Inference over fully homomorphic encryption (experimental)

> **This is experimental research code. It has not been audited or reviewed by a
> cryptographer. Do not use it for data that needs protection.** The scheme is implemented in
> this repository from the papers, the parameter sets take their security level from a published
> table and were not checked with the lattice estimator, the code is not constant-time
> throughout, and the protocol is version 0 and will change. It is off by default: it is not in
> the default features, not in the release binaries, and a server serves nothing of it unless it
> is built with the `fhe` cargo feature **and** started with `--fhe`.

The idea: the client encrypts its request, the server computes on ciphertexts with the model's
weights in the clear, the client decrypts the answer. The server never holds a key that
decrypts, and at the inference level has no idea what was asked or what it answered.

What exists today:

- a CKKS implementation (RNS variant, leveled, no bootstrapping) in `src/fhe/`, in plain Rust
  with no dependency beyond the hash and random generator oxinfer already uses;
- an "encrypted circuits" layer over it: linear maps with plaintext weights, polynomial
  activations fitted to measured ranges, depth and key accounting;
- two tiny prototype models that run under encryption end to end, one of them a one-block
  transformer evaluated at its last position (attention with a softmax, an MLP, the
  unembedding), with **random weights**: it demonstrates the machinery, not a useful model;
- a protocol, [version 0](#the-protocol), with its [wire format](#wire-format), served under
  `/v1/fhe` and spoken by the `oxinfer fhe` client.

What does not exist: bootstrapping (so the depth is bounded by the parameter set), a real
language model, generation of more than one token, sampling under encryption, a GPU backend,
any protection against a server that deviates from the protocol. See [the roadmap](#roadmap).

Contents: [Try it](#try-it) · [Survey](#survey-what-exists) · [Threat model](#threat-model) ·
[The scheme and its parameter sets](#the-scheme-and-its-parameter-sets) ·
[Wire format](#wire-format) · [The protocol](#the-protocol) ·
[Encrypted circuits](#encrypted-circuits) · [The prototype models](#the-prototype-models) ·
[Measurements](#measurements) · [Cost model](#cost-model) ·
[How it fits oxinfer](#how-it-fits-oxinfer) · [The code](#the-code) · [Roadmap](#roadmap) ·
[References](#references)

## Try it

```sh
cargo build --release --features fhe

# The server: holds evaluation keys and computes; it never has the secret key.
oxinfer serve --port 8080 --fhe

# The client, in another terminal (or on another machine, with --server and --api-key).
oxinfer fhe info
oxinfer fhe run -p "hello world" --check
```

The first `run` makes a secret key (32 bytes under `~/.config/oxinfer/fhe/`, mode 0600),
generates the evaluation keys the model needs (183 MB for `tiny-attn-v0`), uploads them, then
encrypts the prompt, submits it, waits, and decrypts the 256 scores. Later runs reuse the keys.
`--check` also runs the model in the clear on the client (the weights are public) and prints
how far the decrypted scores are from it. `--model mlp-v0` is the smaller model. A server
started with `--fhe-insecure` also offers the test parameter set (`--params insecure-n10-l14`:
kilobytes and milliseconds, and no security at all).

## Survey: what exists

Written on 2026-12-01. **How to read it:** the facts below were collected by fetching the
cited pages on that date through a tool that summarises pages; they were not re-read at the
source by a person. Items marked *(from memory)* were not fetched at all. Check a number at its
source before relying on it.

### Belfort Bel-0

Announced 2026-11-30, closed source. From its public pages
([about](https://bel.belfortlabs.com/about) and the sub-pages `how-bel-0-works`, `fhe`,
`transformers`, `five-challenges`, `limitations`, `results`, `appendix`):

- Llama 3.1 8B Instruct with its original weights, no retraining, under CKKS (the pages say
  their GPU library "Cyclops" is "for CKKS"; no sentence says "Bel-0 uses CKKS" in so many
  words), at a stated 128-bit security "measured with the lattice estimator against the actual
  ring dimensions and secret distributions in use".
- Weights in the clear on the server; prompt tokens, activations, KV cache, logits and output
  tokens encrypted. The client tokenizes and "encrypts those tokens" (whether as ids, one-hot
  vectors or embeddings is not disclosed), the server computes the output embedding and the
  token selection under encryption and feeds the encrypted token back: no round trip to the
  client per token. The text says tokens are "sampled homomorphically"; the accuracy evaluation
  uses greedy decoding; the algorithm is not disclosed.
- Softmax, SwiGLU, RMSNorm and token selection are polynomial approximations "fitted layer by
  layer" to the observed value ranges (degrees not given); "a handful" of bootstraps per layer.
  Ring dimension, modulus chain and level count are not given ("32-bit arithmetic throughout").
- 4.8 s to the first token and 1.7 tokens/s on 8 NVIDIA B200 for 128-token prompts; 513 tokens
  per request, single turn, one user at a time; about 45 GB of evaluation keys per secret key;
  about 0.5 MB of traffic per request. In the preview all users share one secret key ("test
  data only"). Metadata is visible and there is no proof of correct computation. Reported
  accuracy: 85 of 304,061 tokens differ from the float64 plaintext model.

Nothing here tries to match that. What Bel-0 shows is that the route (plaintext weights,
encrypted activations, fitted polynomials, planned bootstraps) reaches a real model, at a cost
of eight top-end GPUs for one user.

### Libraries

Pure Rust:

| Crate | Schemes | Licence | CKKS bootstrapping | Note |
|---|---|---|---|---|
| `tfhe` (TFHE-rs, Zama) | TFHE (booleans, integers) | BSD-3-Clause-Clear; the README says commercial use needs Zama's patent licence | no CKKS | last release 1.8.2, 2026-10-19 |
| `concrete` (Zama) | TFHE compiler | BSD-3-Clause-Clear | no CKKS | last release 2025 |
| `fhe` (fhe.rs) | BFV *(from memory)* | MIT | no | exact integers, not approximate reals |
| `poulpy-ckks` (Poulpy) | CKKS, plus binary FHE in sibling crates | Apache-2.0 | yes, per its API docs | bivariate torus representation with base-2^k digits, not RNS; scalar, AVX2, AVX-512, NEON backends; 0.10.0, 2026-11-01; no audit or security claim in its docs |
| `ckks-engine` | toy CKKS | MIT or Apache-2.0 | none seen | last release 2024 |
| `phantom-zone` | multi-party FHEW-style | MIT | no CKKS | 2024 |
| `sunscreen` | BFV compiler | AGPL-3.0 | no | 2023 |

Other languages:

| Library | Licence | CKKS bootstrapping | Runs on |
|---|---|---|---|
| OpenFHE (C++) | BSD-2-Clause | yes | CPU |
| Lattigo (Go) | Apache-2.0 | yes | CPU |
| Microsoft SEAL (C++) | MIT | no *(from memory)* | CPU |
| HElib (C++) | Apache-2.0 | BGV bootstrapping; CKKS not stated | CPU |
| HEaaN (CryptoLab) | proprietary | yes *(from memory)* | CPU, GPU |
| Phantom | GPL-3.0 | not yet (roadmap) | CUDA |
| FIDESlib | MIT | yes | CUDA, multi-GPU; bit-exact with a patched OpenFHE |
| Cheddar | MIT | yes per its paper *(from memory)* | CUDA, 32-bit words |
| HEonGPU | Apache-2.0 | yes | CUDA |
| Troy-Nova | MIT | not stated | CUDA |

**What we built ourselves and why.** oxinfer is pure Rust and ships a static Linux binary
without libc, so the C++ and Go libraries are out as dependencies (they remain candidates
behind the [backend seam](#the-backend-seam), as an external process or a GPU service). Among
the Rust crates only Poulpy does CKKS with bootstrapping; it is young, uses a representation
(torus digits) unlike the RNS chain every GPU library and most of the literature use, and
pulling it would tie the wire format and the GPU plans to its internals. `purecrypto`, which
oxinfer already depends on, has hashes, a CSPRNG, big integers and the post-quantum signature
and KEM schemes, but no homomorphic scheme and no reusable NTT of the right shape. So the CKKS
core here (about 2,500 lines, tests apart) is written in this repository: word-sized
modular arithmetic, the NTT, RNS key switching, the canonical embedding. Its only dependency
is `purecrypto` for SHA-256, SHAKE256 and the operating system's random generator. Poulpy is
the first thing to look at again when bootstrapping is needed.

### Transformers under FHE: published approaches

| Work | Setting | Non-linearities | Output |
|---|---|---|---|
| THE-X (Chen et al., ACL Findings 2022, arXiv 2206.00216) | CKKS, **interactive**: the client decrypts, applies ReLU, re-encrypts | GELU replaced by ReLU, softmax by a ReLU-based form with a learned reciprocal, LayerNorm by a distilled affine map | client |
| Iron (Hao et al., NeurIPS 2022), BOLT (Pang et al., S&P 2024, ePrint 2023/1893), BumbleBee (Lu et al., ePrint 2023/1678) | **two-party computation** (HE for the matrix products, secret sharing for the rest): interactive, many rounds | exact or piecewise protocols | shared |
| Zama's GPT-2 demonstration (2023) | TFHE; one attention head under FHE, 4-bit quantised; the client runs the rest | table lookups (programmable bootstraps) | client |
| Zimerman et al. (2023, arXiv 2311.08610) | CKKS, non-interactive | attention without softmax (pointwise activation and scaling), polynomial GELU after range-reducing training, BatchNorm or a polynomial inverse square root | client decrypts |
| NEXUS (Zhang et al., NDSS 2025, ePrint 2024/136) | RNS-CKKS, non-interactive, BERT-base | polynomial approximations; argmax under encryption | encrypted |
| Rho et al. (2024, arXiv 2410.02486) | CKKS, non-interactive | Gaussian-kernel attention without normalisation; LoRA to avoid ciphertext-ciphertext matrix products | client decrypts |
| Powerformer (Park, Lee, Lee, ACL 2025, ePrint 2024/1429) | CKKS, BERT-base | softmax and LayerNorm replaced by power and linear functions through distillation | |
| THOR (Moon et al., CCS 2025, ePrint 2024/1881) | CKKS, non-interactive, BERT-base at 128 tokens in about 10 minutes on one GPU | polynomial | |
| Sylph (arXiv 2601.18511), Odin (arXiv 2609.12378), Cerium (arXiv 2512.11269) | CKKS on GPUs, Llama-3-8B forward passes (Odin: 128 tokens in 366 s on one H100) | minimax polynomials | |
| Bel-0 (2026) | CKKS on GPUs, autoregressive with no client round trip | fitted per layer | encrypted, selected under encryption |

Two families of softmax replacement: change the model (train or distil an architecture whose
attention needs no division), or keep the model and approximate `exp` and the division by
polynomials over the ranges the model actually produces. The prototype here does the second,
because the stated goal (as Bel-0's) is unmodified weights; it has the cost that an input
outside the measured ranges is silently wrong.

### The CKKS caveat: never give decryptions away

CKKS is approximate: a decryption is the message plus a small error that depends on the secret
key. Li and Micciancio (ePrint 2020/1533, EUROCRYPT 2021) showed that someone who sees a
ciphertext **and its decryption** can recover the secret key by linear algebra, and defined the
IND-CPA-D notion that captures this. The standard mitigation is to add noise to a decrypted
value before releasing it ("noise flooding"; Li, Micciancio, Schultz, Sorrell, ePrint 2022/816,
give bounds), or not to release raw decryptions at all. Later results: flooding sized for the
average case can still be broken (Guo et al., USENIX Security 2024); the "exact" schemes are
vulnerable in the same model when decryption can fail (Cheon et al., ePrint 2024/127; Checri
et al., ePrint 2024/116).

Consequences here are in [the threat model](#what-the-client-must-never-do).
`Plaintext::decode_flooded` adds Gaussian noise before decoding; what standard deviation is
enough for a given circuit is **not established** in this repository.

### Parameters for 128 bits

Security rests on the ring-LWE problem with ring degree `N`, total modulus `Q*P` (the chain and
the key-switching primes together), a ternary secret and an error of standard deviation about
3.2. For a given `N` the modulus must not exceed a bound:

| `N` | 2^10 | 2^11 | 2^12 | 2^13 | 2^14 | 2^15 | 2^16 | 2^17 |
|---|---|---|---|---|---|---|---|---|
| max `log2(QP)`, HE Standard v1.1 (2018), table 1 | 27 | 54 | 109 | 218 | 438 | 881 | | |
| max `log2(QP)`, Bossuat et al. (ePrint 2024/463), table 5.2 | 26 | 53 | 106 | 214 | 430 | 868 | 1747 | 3523 |

Both for 128-bit classical security, ternary secret. This repository uses the second, stricter
row. The lattice estimator (<https://github.com/malb/lattice-estimator>) is what such tables
are produced with; **it was not run here** (it needs SageMath, which this machine lacks).

## Threat model

The server is **honest but curious** (semi-honest): it runs the protocol as written and tries
to learn from what it sees.

Hidden from the server, to the extent the scheme and this implementation hold:

- the prompt (it sees only ciphertexts of the embedded prompt);
- every intermediate activation;
- the output scores, and so the predicted token.

**Not** hidden:

- which model and which parameter set are used; the model's weights are public by design (the
  client needs the embedding tables, and nothing here hides weights from the client);
- sizes and timing: the number of requests, when, how long each took, the size of every
  message. In version 0 a prompt is always the model's fixed context (shorter prompts are
  padded by the client), so the request size does not depend on the prompt; a future
  variable-length protocol would leak the token count;
- the account (API key) and network address of the client;
- that the same secret key is behind two requests (the key set id).

A **malicious** server, which this version does not defend against, can:

- return garbage, or the output of another computation than the one advertised. There is no
  proof of correct evaluation. The client cannot tell a wrong answer from a right one except by
  its plausibility;
- send crafted ciphertexts where the client expects results. In version 0 the client only ever
  decrypts and keeps the result, so this gains nothing by itself; it becomes an attack as soon
  as anything derived from a decryption flows back (see below);
- lie in the discovery document about what the circuit computes. The circuit hash lets a client
  pin what it expects; it does not prove the server ran it.

Others: a network attacker sees what TLS shows (sizes and timing). Someone who obtains the
evaluation keys learns nothing about the plaintexts under the scheme's assumptions (they are
encryptions under the secret key, which assumes circular security, as every such scheme does),
but can run computations on the client's ciphertexts. Someone who obtains the client's 32-byte
secret seed decrypts everything, past and future, for that key.

### What the client must never do

1. **Never send the secret key or its seed anywhere.** The `oxinfer fhe` client writes it to a
   private file and uses it only locally.
2. **Never reveal a decrypted value, or anything computed from one, to the server or to anyone
   who may talk to it**, unless noise was added first (and even then, see the caveat above).
   This includes the decrypted scores, a token sampled from them, an error message that depends
   on them ("value out of range"), and timing that depends on them. With a ciphertext and its
   approximate decryption an attacker recovers the secret key (Li, Micciancio).
3. In an interactive mode (designed below, not implemented), re-encryptions are fresh
   ciphertexts and reveal nothing by themselves, but the client then answers the server's
   queries with a function of its decryptions: it must behave identically whatever it decrypts
   (no abort, no data-dependent timing), or it becomes a decryption oracle.
4. Use one secret key per server, and delete the key set on the server (`oxinfer fhe
   delete-keys`) when done.
5. Do not treat the insecure parameter set as protecting anything.

## The scheme and its parameter sets

CKKS (Cheon, Kim, Kim, Song, 2017) in its full-RNS form (Cheon, Han, Kim, Kim, Song, 2018),
with hybrid key switching (Han, Ki, 2020).

- **Ring.** `R = Z[X]/(X^N + 1)`, `N` a power of two. A polynomial is held modulo each prime of
  a chain `q_0, ..., q_L` (the "limbs"); a ciphertext at level `l` has the limbs `0..=l`.
- **Secret.** `s` with coefficients uniform in `{-1, 0, 1}`. It is a function of a 32-byte
  seed: `ternary(SHAKE256("OXFH-sk" || seed))` (a byte below 255 gives `byte mod 3 - 1`, 255 is
  skipped). A compatible client may derive its secret differently: the server never sees it.
- **Error.** Centered binomial: the number of set bits among 21 random bits minus that among 21
  others, standard deviation `sqrt(21/2) = 3.24`. The tables assume a discrete Gaussian of
  3.19; treating the two as equivalent for security is common practice and **not verified
  here**.
- **Slots.** `N/2` complex numbers. Slot `j` of a real polynomial `m` is `m(zeta^(5^j))` with
  `zeta = exp(2*pi*i / 2N)`. A plaintext is `round(scale * m)`, reduced modulo each prime.
- **Ciphertext.** `(c0, c1)` with `c0 + c1*s = scale*m + e (mod q_0...q_l)`. A fresh one is
  `c1 = a` uniform, `c0 = -a*s + e + scale*m`.
- **Operations.** Addition; product with a plaintext; product of two ciphertexts followed by
  relinearisation; rescaling (division by the last prime of the chain, which drops a level and
  divides the scale by that prime); rotation of the slots by `r` (the automorphism `X ->
  X^(5^r mod 2N)`, then a key switch) and conjugation (`X -> X^(2N-1)`).
- **Key switching.** The chain is cut into digits of `alpha` consecutive primes; there are
  `alpha` extra primes `p_k` of product `P`. A switching key from `s'` to `s` is, for each digit
  `j`, a pair `(b_j, a_j)` over the chain and the extra primes with `b_j = -a_j*s + e_j +
  P*g_j*s'`, where `g_j` is 1 modulo the primes of digit `j` and 0 modulo every other prime.
  The relinearisation key has `s' = s^2`; the Galois key of element `g` has `s' = s(X^g)`. A
  key is made for a maximum level and serves every level below it: keys used only deep in a
  circuit are small.
- **Scale discipline.** Every ciphertext a circuit handles at level `l` has the scale
  `Delta_l`, with `Delta_top = 2^scale_bits` at the top of the chain and `Delta_(l-1) =
  Delta_l^2 / q_l` below. Plaintext factors are encoded at the scale that makes the product
  land on `Delta_(l-1)` after the rescale. Operations check levels and scales and fail rather
  than compute something wrong.

### Parameter sets

A set is defined by `log2 N`, the bit sizes, the level count and `alpha`. Its primes are the
primes `q = 1 (mod 2N)` nearest to `2^bits`, taken in the order `2^bits + 1 + k*2N`, `2^bits +
1 - k*2N` for `k = 0, 1, 2, ...` (the candidate above first), skipping primes already taken:
first `q_0` at 55 bits, then the `L` chain primes at 40 bits, then the `alpha` key-switching
primes at 60 bits. The set's identifier is the SHA-256 of the string

```
oxinfer-fhe/0;ckks-rns;n=<N>;q=<q_0>,<q_1>,...;p=<p_0>,...;alpha=<alpha>;secret=ternary;error=cbd21
```

(decimal numbers, no spaces); its first 8 bytes are in every serialized object. The discovery
endpoint lists the primes. The identifiers below were recomputed with an independent Python
script and are asserted by the tests.

| Set | `N` | Levels | `alpha` | `log2(QP)` | Table bound | Security claim |
|---|---|---|---|---|---|---|
| `insecure-n10-l14` | 1024 | 14 | 3 | 795.0 | 26 | **none**: for tests |
| `ckks-n14-l5-128` | 16384 | 5 | 2 | 375.0 | 430 | 128-bit classical, **from the table**, not verified with the estimator |
| `ckks-n15-l14-128` | 32768 | 14 | 3 | 795.0 | 868 | 128-bit classical, **from the table**, not verified with the estimator |

Identifiers:

- `insecure-n10-l14`: `a8580c2c107fe0dfd823935614eded0b5decf151db5674cea684c7747ddedcf8`
- `ckks-n14-l5-128`: `7cfb7900ed178611d71f044fd8b93afef40d1f8db5062d587d577869442a3e1a`
- `ckks-n15-l14-128`: `7035c1b04757e2060dce707c009b236145c7197dd3f7d8d8865c2d6007eb27b3`

For example `ckks-n14-l5-128` has `q = 36028797019389953, 1099511922689, 1099512938497,
1099510054913, 1099514314753, 1099514478593` and `p = 1152921504606748673,
1152921504606683137`.

The basis of the "128-bit" claim is exactly this: `log2(QP)` is below the bound of table 5.2 of
ePrint 2024/463 for the ring degree, with a uniform ternary secret. The code refuses to build a
set that claims the level and exceeds the bound. Nothing else was checked.

## Wire format

Version 0. Every integer is little-endian. A polynomial travels as its **coefficients** (not
its NTT values, so no convention about roots of unity is shared), limb after limb in the order
of the parameter set's primes; each coefficient is in `[0, q_i)` and takes `w_i =
ceil(bitlength(q_i) / 8)` bytes (7 for the 55-bit prime; 5 or 6 for a prime just below or just
above `2^40`; 8 for the 60-bit primes). A reader rejects any object that is not exactly as
specified: lengths, reserved bytes, every coefficient against its prime.

Common header, 16 bytes:

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | magic `OXFH` |
| 4 | 1 | format version, `0` |
| 5 | 1 | kind: `1` ciphertext, `2` switching key, `3` public key |
| 6 | 1 | flags: bit 0 = seeded form; the other bits are zero |
| 7 | 1 | zero |
| 8 | 8 | the first 8 bytes of the parameter set's identifier |

**Ciphertext** (kind 1):

| Offset | Size | Field |
|---|---|---|
| 16 | 1 | level `l` |
| 17 | 1 | number of polynomials, `2` |
| 18 | 2 | zero |
| 20 | 8 | scale, IEEE 754 binary64 |
| 28 | `N * sum(w_i, i <= l)` | `c0`: limbs `0..=l`, each `N` coefficients |
| then | same, or 32 | `c1` in the same layout; in the seeded form, a 32-byte seed in its place |

**Seed expansion.** The uniform polynomial of a seed, for the prime at index `i` of the set's
list (the chain primes, then the key-switching primes) and the digit `j` (0 for a ciphertext),
is, coefficient by coefficient in order: read `SHAKE256("OXFH-a" || seed || j as u16 || i as
u16)` in 8-byte words, as little-endian integers masked to `bitlength(q_i)` bits; a value
below `q_i` is the next coefficient, any other is skipped. (A known-answer test checks this
against Python's `hashlib`.) Clients that hold the secret key should send fresh ciphertexts in
the seeded form: half the size.

**Switching key** (kind 2), always in the seeded form:

| Offset | Size | Field |
|---|---|---|
| 16 | 1 | maximum level `l` |
| 17 | 1 | number of digits, `ceil((l + 1) / alpha)` |
| 18 | 2 | zero |
| 20 | 4 | Galois element `g` (odd, below `2N`), or `0` for the relinearisation key |
| 24 | 32 | seed of the `a_j` |
| 56 | digits × `N * (sum(w_i, i <= l) + sum(w of the p_k))` | the `b_j`, digit after digit; each over the limbs `q_0..q_l` then `p_0..p_(alpha-1)` |

**Public key** (kind 3; not used by the protocol yet): a 32-byte seed for `a`, then `b = -a*s +
e` over the whole chain.

**Container**, for a request or response body that carries several objects: magic `OXFB`, the
version byte `0`, the object count (one byte), two zero bytes, then for each object its length
(u32) and its bytes.

## The protocol

`oxinfer-fhe/0`. It is described as messages; the mapping onto oxinfer's HTTP server follows
each. JSON bodies are `application/json`; binary bodies are `application/octet-stream` (the
version 0 server does not check the content type of a binary body, and the `oxinfer fhe` client
sends them through the same helper as its JSON, labelled `application/json`: a known wart).
Authentication is oxinfer's (`Authorization: Bearer KEY`), over the server's TLS.

### 1. Discovery: `GET /v1/fhe`

Everything a client needs to choose parameters and prepare keys:

```json
{
  "protocol": "oxinfer-fhe/0",
  "experimental": "research code, unaudited: not for data that needs protection",
  "wire_format": 0,
  "modes": ["non-interactive"],
  "parameter_sets": [{
    "id": "ckks-n15-l14-128", "sha256": "7035c1b0...", "scheme": "ckks-rns",
    "n": 32768, "slots": 16384, "q": ["36028797019488257", "..."], "p": ["..."],
    "digit_size": 3, "max_level": 14, "scale_bits": 40, "log2_qp": 795.0,
    "secret": "uniform ternary", "error": "centered binomial, eta = 21",
    "security": "128-bit-classical/table", "insecure": false
  }],
  "models": [{
    "id": "tiny-attn-v0", "parameter_set": "ckks-n15-l14-128", "mode": "non-interactive",
    "circuit": {
      "depth": 14,
      "input": { "kind": "embeddings", "ciphertexts": 2, "level": 14, "scale": 1099511627776.0,
                 "bytes_each": 2752572, "layout": "..." },
      "output": { "values": 256, "level": 0, "bytes": 458780, "layout": "slot i = output i; ..." },
      "vocabulary": "bytes", "context": 8,
      "polynomials": [{ "replaces": "exp (softmax numerator)", "degree": 7, "depth": 3,
                        "range": [-1.75, 1.93], "max_error_on_range": 3.7e-5,
                        "coefficients": ["..."] }],
      "weights": { "generator": "lcg64", "seed": "0x6f78696e66657231", "sha256": "..." },
      "sha256": "..."
    },
    "evaluation_keys": {
      "relinearisation": { "max_level": 13, "bytes": 16875576 },
      "rotations": [{ "rotation": 1, "galois_element": 5, "max_level": 9, "bytes": 10747960 }],
      "bytes": 182879552
    }
  }],
  "limits": { "chunk_bytes": 8388608, "request_bytes": 16777216, "key_set_bytes": 4294967296,
              "key_store_bytes": 17179869184, "key_sets": 16, "objects_per_key_set": 512,
              "jobs_pending": 4, "wait_seconds": 25.0 }
}
```

(Lists abbreviated.) Primes are decimal strings (they exceed what a JSON number holds
exactly). The **circuit** says what is computed: its depth, the exact layout and scale of the
inputs, the polynomials that stand for the non-linearities with their coefficients, ranges and
errors, and two hashes: `weights.sha256` (every weight as a little-endian `f32`, in the
generator's order: reproducible anywhere) and `sha256` (the model id, the weights' hash and the
polynomial coefficients as the server fitted them: a client can pin it, and it changes if the
server changes what it computes; it may differ between platforms in the last bits of the
coefficients, so it is not a constant of the model). `evaluation_keys` is the exact list of keys
the circuit needs: the relinearisation key's level, and each rotation with the highest level it
is used at. A client generates exactly these.

### 2. Evaluation keys

Keys are large (megabytes to gigabytes; tens of gigabytes for a real model). They are
**content-addressed objects** (a serialized switching key, named by its SHA-256) grouped in a
**key set**, uploaded in chunks, resumable.

- `POST /v1/fhe/keys` with `{"parameter_set": ID, "objects": [{"sha256": HEX, "size": N}, ...]}`
  creates a set and returns it: `{"id": "fk_...", "parameter_set", "owner", "created", "bytes",
  "complete": false, "chunk_bytes", "objects": [{"sha256", "size", "received", "complete"}]}`.
  Sizes are checked against the parameter set and the quotas before a byte is accepted.
- `POST /v1/fhe/keys/ID/objects/SHA256?offset=N`, body: the next bytes of the object (at most
  `chunk_bytes`). The offset must be the number of bytes already received; otherwise the answer
  is 409 with the right offset in its message, and `GET /v1/fhe/keys/ID` shows `received` for
  each object: that is how an interrupted upload resumes. When the last byte arrives the server
  checks the SHA-256, the header and the length the key's level implies; an object that fails is
  discarded (422) and can be sent again. A chunk for a complete object is accepted and ignored.
- `GET /v1/fhe/keys` lists the sets, `GET /v1/fhe/keys/ID` shows one, `DELETE /v1/fhe/keys/ID`
  removes it and its files.
- **Rotation** of keys is: register a new set (for a new secret key), then delete the old one.
  There is no in-place update.

On disk: `<fhe dir>/keys/<set id>/<sha256>.bin` and `meta.json`, the directories mode 0700 and
the files 0600, under `--fhe-dir` (default `~/.cache/oxinfer/fhe`). The set records an `owner`
(a hash of the API key that created it, or `local`); version 0 lets any admin use any set.

### 3. Sessions

Version 0 has no session object: a job names its model and key set, and that is all the state
there is. A session (`POST /v1/fhe/sessions` with a model and a key set, returning an id that
jobs then name) is reserved for what needs state between requests: an encrypted KV cache for
generation of several tokens, an interactive exchange. It is designed here so that the path is
`/v1/fhe/sessions/ID/...` when it comes; it is **not implemented**.

### 4. An encrypted request: `POST /v1/fhe/jobs?model=ID&key=SET[&parameter_set=ID]`

The body is a container of the input ciphertexts, in the order and layout the circuit
describes. The server checks the container, the count and the sizes at once (400 on failure),
then answers **202** with a job: `{"id": "fj_...", "object": "fhe.job", "status": "queued",
"model", "parameter_set", "key", "created", "seconds", "stages", "output_bytes", "error"}`.
Inference under FHE takes seconds to hours, so it is a job, not a blocking request.

**What is encrypted: embeddings, computed by the client.** The alternatives were token ids as
one-hot vectors (the server multiplies by the embedding matrix) or encrypted integer ids
(needing a lookup under encryption). The embedding table is a public weight, so the client can
do the lookup itself, in the clear, at no cost in levels, and send `d` values per token instead
of a vocabulary-sized vector. The leak is the same (none). The price: the client must have the
embedding table (megabytes to gigabytes for a real model, a download like any weight). The
`input.kind` field leaves room for `"one-hot"` later.

- `GET /v1/fhe/jobs/ID[?wait=SECONDS]` returns the job; with `wait` (at most 25) the server
  answers when the job has ended or after that long. `status` is `queued`, `running`, `done` or
  `failed`; `stages` gives the seconds each stage of the circuit took; `error` says why a job
  failed (a ciphertext at the wrong scale, a missing rotation key).
- `GET /v1/fhe/jobs/ID/output` is the result: a container with one ciphertext, at level 0, the
  model's outputs in its first slots (`application/octet-stream`). 409 while the job runs.
- `DELETE /v1/fhe/jobs/ID` forgets it. `GET /v1/fhe/jobs` lists them.

**The response: encrypted scores, not an encrypted token.** The client decrypts all the
model's output scores and picks (or samples) the token itself. Selecting the token under
encryption (an argmax or a sampler as a circuit, as NEXUS and Bel-0 do) hides the scores from
nobody (the client would see them anyway) but is what an autoregressive loop **without** client
round trips needs: it is on the roadmap, with the `output.kind` field to say which one a model
gives.

**Streaming.** Reserved: a generation job would produce several outputs; `GET
/v1/fhe/jobs/ID/output?index=K&wait=S` returns the `K`-th when it exists. Not implemented (the
prototype produces one output).

### 5. Modes

`modes` in the discovery says what a server offers; each model says which it needs.

**`non-interactive`** (implemented, within the leveled budget). One request, one response. The
circuit's depth must fit the parameter set's levels. For a deeper circuit the same message flow
holds once the server **bootstraps** (refreshes ciphertexts under encryption): the discovery's
`evaluation_keys` then also lists the bootstrapping keys, and the circuit says where it
bootstraps. Nothing changes for the client but the size of its keys. Bootstrapping is not
implemented.

**`client-refresh`** (designed, **not implemented**). When the circuit runs out of levels, the
job stops in status `needs_client` and offers ciphertexts at `GET /v1/fhe/jobs/ID/refresh`; the
client decrypts each, re-encrypts it at the level the server asks for, and posts them back
(`POST /v1/fhe/jobs/ID/refresh`); the job continues. This is "client-aided bootstrapping": it
replaces the most expensive server operation with a round trip. A variant, `client-function`,
lets the client also apply a named non-linearity (a softmax, a sampler) to the decrypted
values before re-encrypting, which removes the polynomial approximations. **Leakage and
caveats:**

- The server learns nothing more from fresh re-encryptions, *if* the client's behaviour does
  not depend on what it decrypts ([rule 3](#what-the-client-must-never-do)). A malicious server
  can submit any ciphertext it likes for refresh: the client is a re-encryption oracle, which is
  harmless only under that condition, and only while no decryption ever leaves the client.
- The client sees intermediate activations. They are functions of its own input and of public
  weights, so this reveals nothing it could not compute, but a service that wants to keep its
  **weights** private cannot use this mode (and no mode here hides weights from the client,
  which needs the embeddings).
- For plain refreshes the server should add a random mask under encryption before sending and
  remove it after (`Enc(x + r)`, then subtract `r`): the client then sees only masked values.
  This does not work across a non-linear function.
- It costs a round trip and client compute per refresh, and the latency of the client's link.

The split between the two modes is the reason the protocol has jobs with a status rather than
a single request and response.

### Errors, limits, versioning

Errors have oxinfer's shape: `{"error": {"message", "type", "param", "code"}}`. Codes specific
to these endpoints:

| Status | `code` | Meaning |
|---|---|---|
| 404 | `fhe_not_found` | no such key set, object, job, model or parameter set (also: the endpoints are off) |
| 409 | `fhe_offset` | a chunk at the wrong offset; the message has the right one |
| 409 | `fhe_key_incomplete`, `fhe_key_mismatch` | the key set is not fully uploaded, or is of another parameter set |
| 409 | `fhe_job_pending`, `fhe_job_failed` | the output is not there (yet, or ever) |
| 413 | `fhe_too_large`, `fhe_quota` | an object, a chunk or a key set over its limit |
| 422 | `fhe_bad_object` | an uploaded object is not what its name or its header says |
| 400 | `fhe_bad_object` | a request body that is not a container of the expected ciphertexts |
| 503 | `fhe_busy` | too many jobs waiting |
| 507 | `fhe_quota` | the key store is full |
| 403 | | not an admin, or over a cluster link |

Limits (constants in version 0, reported in the discovery): 8 MiB per chunk (and never more
than the server's `--max-body-mb`, default 16, which also bounds a job's body); 512 objects and
4 GiB per key set; 16 key sets and 16 GiB in the store; 4 jobs waiting or running, one
computing at a time; 32 jobs remembered.

Versioning and extension points:

- `protocol` (`oxinfer-fhe/<n>`) and the wire format's version byte change together with any
  incompatible change. A client must refuse a protocol it does not know.
- **Other schemes**: `parameter_sets[].scheme` (`ckks-rns` today); a BFV or TFHE set would
  bring its own object kinds (the kind byte) under the same key store and jobs.
- **Other backends**: nothing in the protocol depends on where the arithmetic runs; a
  parameter set may gain a `backend` note for information.
- **An external FHE provider as a peer**: the discovery document is self-contained (parameters,
  circuit, keys needed), and the key store is content-addressed, so a server could forward a
  job and the key objects it lacks to another service that speaks the same protocol. Not
  implemented; see [the cluster](#how-it-fits-oxinfer).
- Unknown JSON fields must be ignored by clients; new optional fields do not change the
  version.

## Encrypted circuits

A circuit is written once, over an `Engine` trait, and run by three things: the real evaluator
on ciphertexts; a plaintext engine that performs the same operations on plain vectors (the
reference a decryption is compared with) while counting operations, levels and the rotation
keys needed (this is where the discovery's `evaluation_keys` list comes from); and, through
the same plaintext engine with no input, the planner.

**Vectors are periodic.** A vector of length `P` (a power of two dividing the `N/2` slots) is
tiled over the slots, so a rotation of the slots is a cyclic rotation of the vector.

**Linear maps: the diagonal method, with baby steps and giant steps.** `out[i] = sum_k
diag_k[i] * in[i + k]`: one plaintext product and one rotation per non-zero generalized
diagonal `k` (Halevi, Shoup). With `k = giant + baby`, the input is rotated once per baby step
and each partial sum once per giant step: a matrix with `D` non-zero diagonals costs `D`
plaintext products, about `2*sqrt(D)` rotations and **one level**, whatever its size. The
alternative, column packing (one ciphertext per column, or the columns of the matrix times
replicated inputs), needs no rotation keys but as many ciphertexts or slots as the matrix has
columns; the diagonal method keeps a whole layer in one ciphertext and makes structure pay: a
map applied to every token (`W (x) I`) on a layout with the token index innermost has only `d`
diagonals for `d*T` values. Layouts are chosen so that the matrices that follow have few
diagonals, and matrices that are composed in the model are multiplied in the clear first
(`W1*Wo`, `Wu*W2`), so each residual branch costs one level, not two.

**Polynomials.** A degree `d` is evaluated in the power basis by a balanced recursion (`p =
lo + x^(2^k) * hi`, the powers `x^(2^k)` by repeated squaring) in `ceil(log2(d + 1))` levels:
2 for a cubic, 3 for degrees 4 to 7. Paterson-Stockmeyer's saving in ciphertext products only
matters at higher degrees. Coefficients are in the function's own variable (no affine
change of variable to pay a level for).

**Fitting.** `fit(f, a, b, degree)` returns the polynomial that interpolates `f` at the
Chebyshev nodes of `[a, b]`: within a small factor of the best uniform approximation (it is
not the Remez optimum), with its largest error over the range. The ranges are **measured**: the
model is run in the clear over a calibration set (4,096 pseudo-random prompts) and each
non-linearity's input range is widened by a tenth on each side.

**Depth accounting.** The plaintext engine tracks the level of every value exactly as the
evaluator does and fails the same way when a circuit is too deep, so a circuit's depth, its
operation counts per stage and its key list are computed, not estimated.

## The prototype models

Both have **random weights** from a fixed-seed generator (the 64-bit LCG of `inkling::tiny`):
never trained, their outputs mean nothing. They are the smallest things that exercise each
operation a transformer needs. The task's other candidate, `oxinfer::inkling::tiny`, was not
used: it is 12 layers of which 6 loop three times (30 layer evaluations), with mixture-of-
experts routing (a top-2 selection, which is an argmax under encryption), convolutions on
keys and values and normalisation layers. That is far beyond a leveled budget and needs
bootstrapping plus comparison circuits; it is a good target for the next stage, not the first.

**`mlp-v0`** (validates the stack). The mean over positions of the embedded last 8 bytes of the
prompt (16 values) -> a 32-wide hidden layer with SiLU -> 8 scores. Under encryption: one
linear map (16 diagonals), a degree-7 polynomial for SiLU over the measured range `[-5.06,
5.24]` (largest error 0.039), one linear map. Depth 5.

**`tiny-attn-v0`** (one transformer block at the last position). Context 8 bytes, width 16,
one attention head, MLP width 32, vocabulary 256 (bytes), no normalisation layers:

```
x_t   = embed[byte_t] + pos[t]                       (client, in the clear)
s_t   = (Wq x_7) . (Wk x_t) / sqrt(16)               scores of the last position
a     = softmax(s)
ctx   = sum_t a_t * (Wv x_t)
h     = x_7 + Wo ctx
out   = h + W2 silu(W1 h + b1) + b2
logits = Wu out                                       256 values: the next byte
```

Under encryption (the client sends two ciphertexts: the sequence, and the last position
repeated, both with slot `j*8 + t` holding feature `j` of position `t`):

| Stage | Levels | What happens | Approximation |
|---|---|---|---|
| keys, values, query | 14 -> 13 | three linear maps `W (x) I` (16 diagonals each) | exact |
| scores | 13 -> 12 | one ciphertext product `q * k`, summed over the 16 features by 4 rotations | exact |
| softmax: exp | 12 -> 9 | degree-7 polynomial | `exp` over `[-1.75, 1.93]`, max error 3.7e-5 |
| softmax: 1/sum | 9 -> 6 | sum over the 8 positions (3 rotations), degree-7 polynomial | `1/x` over `[4.17, 15.5]`, max error 4.9e-5 |
| context | -> 5 | `exp(s) * v`, summed over positions, times `1/sum` | exact |
| MLP input | 5 -> 4 | two linear maps (`W1*Wo` on the context, `W1` on `x_7`) | exact |
| MLP activation | 4 -> 1 | degree-7 polynomial | SiLU over `[-2.37, 2.62]`, max error 8.5e-4 |
| unembedding | 1 -> 0 | three linear maps into 256 slots (128 diagonals each) | exact |

So what is approximated is exactly: `exp` and the reciprocal that make the softmax, and SiLU,
each by a degree-7 polynomial valid on the stated range; plus the scheme's own noise. What is
**not** computed under encryption: the embedding lookup (client side, public weights), the
choice of the token from the scores (client side, after decryption), anything for positions
other than the last (a single block needs no more for one next-token prediction), and any
normalisation layer (the model has none; RMSNorm needs an inverse square root, one more
polynomial). An input whose values leave the measured ranges gets a wrong answer with no error:
the polynomials diverge outside their range.

## Measurements

On one machine: AMD Ryzen Threadripper 9970X (32 cores), Linux, the `ci` profile (release
optimisation), 32 threads (oxinfer's pool, one per core) unless said otherwise, scalar code (no
SIMD, no GPU). Produced by the ignored tests of `src/fhe/circuit_tests.rs`:

```sh
cargo test --profile ci --features fhe --lib fhe::circuit_tests::measure -- --ignored --nocapture --test-threads=1
```

(`OXINFER_FHE_THREADS=1` for one thread, `OXINFER_FHE_PROMPTS=N` for another number of
prompts.)

Three references are compared: the **encrypted** result after decryption; the **polynomial
model** (the same model with the three polynomials in place of the functions, computed
directly in double precision); the **exact model** (real softmax and SiLU).

| | `mlp-v0` on `ckks-n14-l5-128` | `tiny-attn-v0` on `ckks-n15-l14-128` | `tiny-attn-v0` on `insecure-n10-l14` |
|---|---|---|---|
| ring degree, `log2(QP)` | 16384, 375 | 32768, 795 | 1024, 795 (no security) |
| evaluation keys | 11 keys, 19.5 MB | 24 keys, 182.9 MB | 24 keys, 5.6 MB |
| key generation (secret and evaluation keys) | 0.20 s | 1.50 s | 0.12 s |
| request | 1 ciphertext, 0.59 MB | 2 ciphertexts, 5.51 MB | 0.17 MB |
| response | 0.23 MB | 0.46 MB | 0.01 MB |
| encrypt | 0.008 s | 0.053 s | 0.004 s |
| **evaluate (server)** | **0.35 s** | **5.35 s** | 0.41 s |
| decrypt | 0.001 s | 0.002 s | under 0.001 s |
| prompts measured | 100 | 40 | 200 |
| encrypted vs polynomial model: largest, mean error | 6.0e-6, 1.7e-7 | 5.2e-2, 2.6e-3 | 1.3e-2, 1.0e-4 |
| encrypted vs exact model: largest, mean error | 0.11, 0.030 | 5.1e-2, 2.7e-3 | 1.3e-2, 5.5e-4 |
| same best score as the polynomial model | 100 of 100 | 40 of 40 | 200 of 200 |
| same best score as the exact model | 99 of 100 | 40 of 40 | 199 of 200 |

The stages of `tiny-attn-v0` on the secure set (seconds, 32 threads): keys, values and query
1.62; scores 0.35; exp 0.45; 1/sum 0.48; context 0.24; MLP input 0.63; MLP activation 0.19;
unembedding 1.39.

On **one thread** (2 prompts): `tiny-attn-v0` evaluates in 17.7 s (key generation 5.1 s,
encryption 0.15 s), `mlp-v0` in 0.69 s. Thirty-two threads are only 3.3 times faster than one:
the only parallelism is across the limbs of one polynomial (at most 18), and the plaintext
encoding and the pointwise products are serial.

Through the HTTP endpoints, two processes on this machine (`oxinfer serve --fhe` and `oxinfer
fhe run --check`, loopback): `tiny-attn-v0` on the secure set took 9.6 s for the first run
(1.6 s to generate the keys, 1.0 s to upload 183 MB, 6.6 s on the server, which includes
reading the keys from disk) and 5.9 s for the next (5.5 s on the server); `mlp-v0` 0.44 s on
the server. This was run by hand once, not by a test; the endpoint tests run the same flow in
one process on the insecure set.

The approximation alone, in the clear (no encryption involved), over 2,000 prompts that are
not the calibration set: `tiny-attn-v0` picks the same byte as the exact model on 99.8% of
them, with a largest score error of 0.0036; `mlp-v0` picks the same class on 96.5%, with a
largest error of 0.15 (its SiLU range is wider).

Reading these numbers: the scores of these random models are close together (the best and
second-best byte often differ by a few hundredths), so argmax agreement is a strict test. On
the secure set the scheme's noise, not the polynomials, dominates the error of `tiny-attn-v0`:
40-bit scales through a degree-7 reciprocal amplify it. A wider scale would fix that and does
not fit the 868-bit budget of `N = 2^15` at depth 14; the remedy is `N = 2^16` or
bootstrapping.

## Cost model

With `w_i` the bytes per coefficient of prime `i`, `W(l) = sum(w_i, i <= l)`, `W_P` the same
over the key-switching primes, and `d(l) = ceil((l + 1) / alpha)` digits:

| Object | Bytes |
|---|---|
| fresh ciphertext at level `l` (seeded) | `28 + N * W(l) + 32` |
| ciphertext at level `l` | `28 + 2 * N * W(l)` |
| switching key for level `l` | `56 + d(l) * N * (W(l) + W_P)` |
| evaluation keys of a circuit | the sum over its relinearisation key and one key per distinct rotation, each at the highest level it is used at |

Operation counts, in NTTs of size `N` (the unit of cost; a product of limbs is `N`
multiplications and is small beside them):

| Operation at level `l` | NTTs |
|---|---|
| key switch | `(l + 1)` to decompose, `d(l) * (l + 1 + alpha)` for the lifted digits, `2 * alpha + 2 * (l + 1)` to divide by `P` |
| ciphertext product | a key switch |
| rotation | a key switch, plus `2 * (l + 1)` (the automorphism is applied on coefficients) |
| rescale | `2 * l + 2` |
| plaintext product | `l + 1` to encode the plaintext (plus one complex FFT of size `N/2`) |
| linear map with `D` diagonals | `D` plaintext products, about `2 * sqrt(D)` rotations, one rescale |
| polynomial of degree 7 | 5 ciphertext products, 7 constant products, 3 levels |

For the prototype's sets (`w` = 7, then 5 or 6, then 8 bytes):

| | `ckks-n14-l5-128` | `ckks-n15-l14-128` |
|---|---|---|
| fresh ciphertext, top level | 0.59 MB (level 5) | 2.75 MB (level 14) |
| output ciphertext, level 0 | 0.23 MB | 0.46 MB |
| switching key, top level | 2.6 MB | 17.7 MB |
| switching key, level 1 | 0.48 MB | 1.2 MB |
| evaluation keys of the model | 19.5 MB (`mlp-v0`: 11 keys) | 182.9 MB (`tiny-attn-v0`: 24 keys) |
| key switches per inference | 21 | 132 (18 products, 114 rotations) |
| plaintext products | 48 | 496 |

### Extrapolation to a real small language model

This is an order-of-magnitude argument, not a measurement. Assumptions are stated; several
are from memory of the literature and unverified.

- A model of the BERT-base or GPT-2-small class (12 layers, width 768, 12 heads, 128 tokens)
  needs bootstrapping: its depth is hundreds of levels. That means `N = 2^16` (the table allows
  1747 bits there), about twice the limbs of our largest set, so each key switch costs about 4
  to 8 times ours, and bootstrapping keys add gigabytes.
- Published GPU systems, as cited above, report: THOR, BERT-base on 128 tokens in about 10
  minutes on one GPU; Odin, Llama-3-8B on 128 tokens in 366 s on one H100; Bel-0, 1.7 tokens/s
  on 8 B200 for Llama 3.1 8B.
- Our measured rate is about 25 key switches per second at `N = 2^15`, levels 14 down to 1,
  on 32 CPU cores with scalar code (132 in about 5.4 s, including the plaintext work). GPU
  CKKS libraries report one to two orders of magnitude over multi-threaded CPU code for these
  operations *(from memory)*, and their algorithms (hoisted rotations, better matrix products)
  are ahead of this prototype's.

Taking THOR's 10 GPU-minutes as the workload and 100 to 1000 times as the gap between that
system and this code today gives **roughly one day to one week per forward pass of a
BERT-base-class model** on this machine, if bootstrapping existed here. Keys would be of the
order of 10 to 50 GB (Bel-0 states 45 GB for its 8B model). The useful conclusion is where the
factors are: a GPU NTT and key switch behind the backend seam (10 to 100 times), hoisting and
NTT-domain automorphisms (2 to 4 times on rotations), and bootstrapping (which decides whether
a real model runs at all).

## How it fits oxinfer

**Off by default.** Three gates: the cargo feature `fhe` (not in the default features, not in
`.github/workflows/release-binaries.yml`'s feature list: release binaries do not contain it);
the server option `--fhe` (key `fhe`); and admin rights. A build without the feature has the
option names but refuses to start with `fhe` set, and has no `oxinfer fhe` command. A server
without `--fhe` answers 404 on `/v1/fhe` like on any unknown path. Nothing else changes for
anyone who does not opt in. `--fhe-insecure` additionally offers the test parameter set.

**API keys and roles.** Version 0: **admin keys only** (and the server's own machine, by
oxinfer's usual rule for loopback requests). A user key gets 403: it runs inference on
downloaded models and nothing else, and these endpoints write gigabytes to the server's disk
and take all its cores. The intended next step is a per-key right to use FHE with per-key
quotas; key sets already record their owner for it. Requests over a cluster link or forwarded
by another server are refused.

**The cluster.** Evaluation keys are **per member**: a key set lives on the member it was
uploaded to, a job runs there, and nothing FHE is forwarded or gossiped. A client talks to one
member. This is deliberate for a first version: the keys are large, and "sessions pinned to a
member" is the natural shape. Because objects are content-addressed, replication later is "ask
the peer which hashes it lacks, send those", and placement can prefer the member that already
holds a key set (and, one day, a GPU).

**The catalog.** An FHE-capable model is a distinct artefact: weights, the approximation
tables (the fitted polynomials with their ranges, per layer) and a parameter set, identified
by the circuit hash. The two prototypes are built into the binary and do not appear in
`/v1/models`; a real one would be a catalog entry of its own kind, calibrated offline, never a
flag on an ordinary model.

**TLS.** The existing listener (HTTPS and HTTP on one port, self-signed or ACME) is used as
is. FHE protects the payload from the server; TLS still protects the API key and hides the
ciphertexts from the network.

**Logging.** The server logs, like for any request, the method, the path (which contains key
set ids, job ids and object hashes), the status and the time; and one line when a key set is
created or deleted and when a job ends (its id, model and duration). It never logs a body, a
ciphertext, a key, or a query string. Ciphertexts of a job are held in memory until the job is
deleted or pushed out by newer ones; evaluation keys are on disk until deleted.

**Storage.** Under `--fhe-dir` (default `~/.cache/oxinfer/fhe`), private to the server's user;
quotas as [above](#errors-limits-versioning). The client keeps its secret seed under
`~/.config/oxinfer/fhe/` (`--key-dir`), mode 0600.

## The code

| Path | What |
|---|---|
| `src/fhe/math.rs` | modular arithmetic (Barrett, Shoup), primality, prime search, the negacyclic NTT |
| `src/fhe/params.rs` | parameter sets, their validation against the table, their identifier |
| `src/fhe/rng.rs` | entropy (`purecrypto`'s `OsRng`), SHAKE256 expansion, the ternary and binomial samplers |
| `src/fhe/context.rs` | a set with its tables; the `Backend` trait; base conversion; key switching |
| `src/fhe/encode.rs` | the canonical embedding (slots) |
| `src/fhe/keys.rs` | secret, public, relinearisation and Galois keys; key plans |
| `src/fhe/cipher.rs` | encryption, decryption, the homomorphic operations with their checks |
| `src/fhe/wire.rs` | the wire format |
| `src/fhe/circuit.rs` | the `Engine` trait, the plaintext and encrypted engines, linear maps, polynomials, fitting |
| `src/fhe/model.rs` | the two prototype models |
| `src/server/fhe.rs` | the `/v1/fhe` endpoints (with the `server` feature) |
| `src/fhe_cli.rs` | the `oxinfer fhe` client |

### The backend seam

`fhe::Backend` is where a GPU implementation or an external library comes in. Its operations
are the hot ones:

- `ntt` / `intt`: the transforms, over a list of limbs (nearly all the time is here);
- `base_convert`: fast base conversion between sets of primes (used twice per key switch);
- `key_switch`: built from the three above by default, and overridable as a whole, since a GPU
  wants to keep the lifted digits on the device.

`CpuBackend` is scalar Rust with the limbs spread over oxinfer's thread pool. The repository's
CUDA, Metal and Vulkan infrastructure is not used yet.

### Randomness and constant time

Every random value comes from 32-byte seeds drawn from the operating system through
`purecrypto::rng::OsRng` (the generator the rest of oxinfer uses), expanded with SHAKE256. The
modular arithmetic is branch-free, the ternary sampler rejects on a value that is independent
of what it keeps, and the error sampler is a population count. **Not constant-time:** the
floating-point encoding and decoding (the client's own data), and whatever the compiler does
with the rest: no measurement or tooling backs a constant-time claim. The secret key is zeroed
on drop on a best-effort basis.

### WebAssembly

The client side (encode, encrypt, decrypt, key generation) is written without threads or
operating-system calls and takes its entropy through a trait (`rng::Entropy`), so that a
browser can supply `crypto.getRandomValues` (`rng::SeedEntropy` expands 32 such bytes). The
library with the `fhe` feature alone compiles and passes clippy for `wasm32-wasip1` (`cargo
clippy --release --lib --no-default-features --features fhe --target wasm32-wasip1`); it was
**not run** on a WebAssembly runtime, and nothing in the browser GUI uses it yet. The server
endpoints and the `oxinfer fhe` command need the `server` feature and are not for wasm.

## Roadmap

What the prototype does: leveled CKKS; plaintext-weight linear algebra and polynomial
activations on encrypted vectors; one transformer block at one position, non-interactively,
on a 128-bit (by the table) parameter set; the key store, jobs and client of protocol
version 0.

Next steps, in the order they unblock things:

1. **Verify the parameters** with the lattice estimator, and have the scheme code reviewed.
   Until then every security statement here is "from the table".
2. **A GPU NTT and key switch** behind the backend seam (CUDA first: the kernels are small),
   with hoisted rotations and automorphisms in the NTT domain.
3. **Bootstrapping** (or, first, the `client-refresh` mode, which exercises the same circuit
   boundaries at none of the cost): without one of them the depth stays at one block.
4. **Approximations fitted per layer** on a trained model: a calibration tool that records
   ranges layer by layer, composite polynomials for wide ranges, RMSNorm's inverse square root.
5. **Every position, several blocks**: ciphertext-ciphertext attention over all positions with
   a causal mask, an encrypted KV cache, sessions.
6. **Token selection under encryption** (argmax first, then sampling), which makes generation
   of several tokens possible without the client.
7. Per-key rights and quotas; key replication in the cluster; the browser client.

What is research rather than engineering: making a real model's value ranges small and stable
enough for low-degree polynomials without retraining (Bel-0's central claim); sampling under
encryption with a distribution close to the model's; any defence against a malicious server
(verifiable computation over FHE is far from practical); and noise flooding parameters that
make releasing a decryption safe.

## References

- J. H. Cheon, A. Kim, M. Kim, Y. Song. *Homomorphic Encryption for Arithmetic of Approximate
  Numbers.* ASIACRYPT 2017.
- J. H. Cheon, K. Han, A. Kim, M. Kim, Y. Song. *A Full RNS Variant of Approximate Homomorphic
  Encryption.* SAC 2018.
- K. Han, D. Ki. *Better Bootstrapping for Approximate Homomorphic Encryption.* CT-RSA 2020
  (hybrid key switching).
- S. Halevi, Y. Polyakov, V. Shoup. *An Improved RNS Variant of the BFV Homomorphic Encryption
  Scheme.* CT-RSA 2019 (fast base conversion).
- S. Halevi, V. Shoup. *Algorithms in HElib.* CRYPTO 2014 (linear maps by diagonals).
- B. Li, D. Micciancio. *On the Security of Homomorphic Encryption on Approximate Numbers.*
  EUROCRYPT 2021, ePrint 2020/1533.
- B. Li, D. Micciancio, M. Schultz, J. Sorrell. *Securing Approximate Homomorphic Encryption
  Using Differential Privacy.* CRYPTO 2022, ePrint 2022/816.
- Q. Guo, D. Nabokov, E. Suvanto, T. Johansson. *Key Recovery Attacks on Approximate
  Homomorphic Encryption with Non-Worst-Case Noise Flooding Countermeasures.* USENIX Security
  2024.
- J. H. Cheon, H. Choe, A. Passelègue, D. Stehlé, E. Suvanto. *Attacks Against the IND-CPA-D
  Security of Exact FHE Schemes.* CCS 2024, ePrint 2024/127.
- M. Checri, R. Sirdey, A. Boudguiga, J.-P. Bultel. *On the Practical CPA-D Security of
  "Exact" and Threshold FHE Schemes and Libraries.* CRYPTO 2024, ePrint 2024/116.
- M. Albrecht et al. *Homomorphic Encryption Standard*, v1.1, HomomorphicEncryption.org, 2018.
- J.-P. Bossuat et al. *Security Guidelines for Implementing Homomorphic Encryption.* IACR
  Communications in Cryptology 1(4), ePrint 2024/463.
- The Lattice Estimator: <https://github.com/malb/lattice-estimator>.
- Belfort, Bel-0: <https://bel.belfortlabs.com/about> and its sub-pages (fetched 2026-12-01).
- The transformer papers are cited in [the survey](#transformers-under-fhe-published-approaches)
  with their identifiers.
