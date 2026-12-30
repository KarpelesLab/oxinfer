//! Prompt-lookup speculative decoding: drafts copied from the context itself, with no draft
//! model. When the last tokens of the conversation (prompt and reply so far) occurred before, the
//! tokens that followed that earlier occurrence are proposed as the continuation, and the target
//! verifies them in one multi-token pass ([`crate::dspark::Target::forward_verify`]). Replies that
//! quote, edit or summarize their prompt (code edits, refactors, extraction, rewrites, repeated
//! structure) accept long runs of such drafts; free prose rarely finds a match, and the round is
//! then a plain one-token step, so the drafter costs next to nothing there.
//!
//! - **Matching** ([`Lookup::draft`]): an index from each bigram of the context to its positions;
//!   the candidates of the last two tokens (the most recent ones first) are extended backwards to
//!   their full match length, and the longest match wins (the most recent among equals). The
//!   draft is what followed it, up to [`LookupOptions::max_draft`] tokens. Other occurrences
//!   that agree on the next token add confidence ("consensus").
//! - **Verification-outcome memory** ([`LookupOptions::memory`]): a small direct-mapped table,
//!   keyed by a hash of the four tokens before a position, remembers the draft the target last
//!   rejected there and the token it chose instead. A draft token the target refuted in the same
//!   context, and has not accepted there since, ends the draft (a veto), so the drafter does not
//!   repeat a continuation it was just told is wrong.
//! - **Cost-aware length** ([`LookupOptions::cost_aware`]): each draft token's chance of being
//!   accepted (when the ones before it were) is estimated per match class (match length,
//!   consensus, depth in the draft), calibrated online from verification outcomes; together with
//!   the measured time of verifying each number of drafts, the round verifies the length with the
//!   most expected tokens per second, which is 0 (a plain step) when nothing is worth it.
//!
//! Verification is exact: greedy decoding gives the plain greedy tokens (bit for bit with
//! [`LookupOptions::fast_verify`] off; with it, the GPU's batched kernels may round differently,
//! as for DSpark and MTP), and sampling is speculative sampling with a draft distribution of
//! one token, which keeps the model's distribution. The test is made with the draws of plain
//! decoding ([`accept`]): a seed gives the tokens it gives without the drafter, whatever lengths
//! the measured times chose. The DSpark and MTP decoders make the same test, for their own
//! drafts and for the lookup drafts their rounds take.
//!
//! The drafter runs on its own over any [`crate::dspark::Target`] ([`LookupRounds`]), or inside
//! the DSpark and MTP decoders, where a long context match supplies a round's drafts in place of
//! the draft model's when it promises more accepted tokens.

use crate::dspark::Target;
use crate::qwen_mtp::MtpStats;
use crate::sampler::Sampler;
use std::collections::HashMap;

/// Prompt-lookup settings.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct LookupOptions {
    /// Most draft tokens per round (at most [`crate::qwen_mtp::MAX_DRAFT`]).
    pub max_draft: usize,
    /// Shortest match (in tokens, at least 2) that may give a draft.
    pub min_match: usize,
    /// Veto draft tokens the target refuted in the same context ([`Memory`]).
    pub memory: bool,
    /// Verify the length with the most expected tokens per second (0: a plain step) from the
    /// measured verification costs and the calibrated acceptance of each match class; off,
    /// every match is verified to its full length.
    pub cost_aware: bool,
    /// Verify with the GPU's fast batched kernels (see
    /// [`crate::dspark::DsparkOptions::fast_verify`]).
    pub fast_verify: bool,
    /// Tokens that end generation: nothing after one is committed within a round.
    pub stop: Vec<u32>,
}

impl Default for LookupOptions {
    fn default() -> Self {
        Self {
            max_draft: DEFAULT_MAX_DRAFT,
            min_match: 2,
            memory: true,
            cost_aware: true,
            fast_verify: true,
            stop: Vec::new(),
        }
    }
}

/// Default most draft tokens per round.
pub const DEFAULT_MAX_DRAFT: usize = 10;

/// Whether the engine uses prompt lookup unless told otherwise (`lookup` option).
pub const BY_DEFAULT: bool = true;

/// Shortest context match whose draft replaces a draft model's round ([`Lookup::draft_over`]).
pub const LONG_MATCH: usize = 8;

/// Most recent occurrences of a bigram examined per lookup.
const MAX_CANDIDATES: usize = 48;
/// Match lengths are counted up to this.
const MAX_MATCH: usize = 64;
/// Context tokens hashed for the verification-outcome memory.
const MEMORY_CONTEXT: usize = 4;
/// Entries of the memory (a power of two).
const MEMORY_SLOTS: usize = 4096;

/// A proposed draft.
#[derive(Clone, Debug, Default)]
pub struct LookupDraft {
    pub tokens: Vec<u32>,
    /// Each token's estimated chance of acceptance, given the ones before it were accepted.
    pub chances: Vec<f64>,
    /// Length of the context match the draft continues (0: no draft).
    pub matched: usize,
    /// The draft was cut by the memory's veto.
    pub vetoed: bool,
    /// Calibration class of each token.
    class: Vec<usize>,
}

impl LookupDraft {
    /// Expected tokens a round verifying the whole draft commits (the bonus token included).
    pub fn expected(&self) -> f64 {
        expected(&self.chances, self.chances.len())
    }
}

fn expected(chances: &[f64], k: usize) -> f64 {
    let (mut e, mut p) = (1.0, 1.0);
    for &c in &chances[..k] {
        p *= c;
        e += p;
    }
    e
}

/// Drafter statistics.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct LookupStats {
    /// Rounds that looked up a draft, and those that found a match.
    pub lookups: usize,
    pub matches: usize,
    /// Rounds that verified lookup drafts, and the drafts verified and accepted.
    pub rounds: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// Drafts the memory cut short.
    pub vetoed: usize,
}

/// The verification-outcome memory: per context (a hash of the last `MEMORY_CONTEXT` tokens,
/// direct-mapped, tagged), the draft token the target last rejected there and the token it
/// produced instead.
#[derive(Clone)]
pub struct Memory {
    slots: Vec<Slot>,
}

#[derive(Clone, Copy, Default)]
struct Slot {
    /// Upper half of the context hash (0: empty).
    tag: u32,
    /// The refuted draft token (`u32::MAX`: none).
    refuted: u32,
    /// The token the target produced the last time.
    best: u32,
}

impl Default for Memory {
    fn default() -> Self {
        Self {
            slots: vec![Slot::default(); MEMORY_SLOTS],
        }
    }
}

impl Memory {
    fn hash(ctx: &[u32]) -> u64 {
        // FNV-1a over whole 32-bit tokens, then a SplitMix64 finalizer to spread the bits.
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &t in ctx {
            h ^= u64::from(t);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^ (h >> 31)
    }

    fn slot(&mut self, ctx: &[u32]) -> (&mut Slot, u32) {
        let h = Self::hash(ctx);
        let tag = ((h >> 32) as u32).max(1);
        (&mut self.slots[h as usize & (MEMORY_SLOTS - 1)], tag)
    }

    /// Whether the target refuted `token` after `ctx` and has not accepted it there since.
    pub fn refuted(&self, ctx: &[u32], token: u32) -> bool {
        let h = Self::hash(ctx);
        let s = &self.slots[h as usize & (MEMORY_SLOTS - 1)];
        s.tag == ((h >> 32) as u32).max(1) && s.refuted == token && s.best != token
    }

    /// The target produced `actual` after `ctx`, where the draft proposed `drafted`.
    pub fn observe(&mut self, ctx: &[u32], drafted: u32, actual: u32) {
        let (s, tag) = self.slot(ctx);
        if s.tag != tag {
            *s = Slot {
                tag,
                refuted: u32::MAX,
                best: actual,
            };
        }
        s.best = actual;
        if drafted != actual {
            s.refuted = drafted;
        } else if s.refuted == actual {
            s.refuted = u32::MAX;
        }
    }

    pub fn clear(&mut self) {
        self.slots.fill(Slot::default());
    }
}

/// Match classes of the calibration: match length buckets x consensus x depth in the draft.
const LEN_BUCKETS: usize = 6;
const DEPTHS: usize = 4;
const CLASSES: usize = LEN_BUCKETS * 2 * DEPTHS;

fn len_bucket(m: usize) -> usize {
    match m {
        0..=2 => 0,
        3 => 1,
        4 => 2,
        5..=7 => 3,
        8..=15 => 4,
        _ => 5,
    }
}

/// Prior acceptance chance of a class before any outcome is measured.
fn prior(class: usize) -> f64 {
    let (b, rest) = (class / (2 * DEPTHS), class % (2 * DEPTHS));
    let (cons, depth) = (rest / DEPTHS, rest % DEPTHS);
    let base = [0.3, 0.45, 0.55, 0.65, 0.75, 0.85][b];
    (base + 0.05 * cons as f64 + if depth > 0 { 0.1 } else { 0.0 }).min(0.95)
}

/// The cost-aware length policy: verification costs by number of drafts and acceptance by class.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Policy {
    /// Moving averages of a round's verification time with `k` drafts (0: a plain step), with the
    /// number of samples.
    pub verify: Vec<(f64, usize)>,
    /// Decayed (accepted, verified) counts per class.
    pub classes: Vec<(f64, f64)>,
    /// Rounds in a row with a match but no draft verified.
    pub idle: usize,
    /// The shape of verification costs by length where they are not measured.
    pub prior: crate::spec_cost::CostPrior,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            verify: Vec::new(),
            classes: vec![(0.0, 0.0); CLASSES],
            idle: 0,
            prior: crate::spec_cost::CostPrior::default(),
        }
    }
}

impl Policy {
    const DECAY: f64 = 0.8;
    const PRIOR: f64 = 2.0;
    const CLASS_DECAY: f64 = 0.995;

    fn chance(&self, class: usize) -> f64 {
        let (a, n) = self.classes[class];
        (a + Self::PRIOR * prior(class)) / (n + Self::PRIOR)
    }

    /// Records a round's verification time with `k` drafts (a moving average whose second
    /// sample replaces the first, which may include compiling a GPU plan).
    pub fn record_time(&mut self, k: usize, secs: f64) {
        if self.verify.len() <= k {
            self.verify.resize(k + 1, (0.0, 0));
        }
        let e = &mut self.verify[k];
        *e = (
            if e.1 < 2 {
                secs
            } else {
                Self::DECAY * e.0 + (1.0 - Self::DECAY) * secs
            },
            e.1 + 1,
        );
    }

    fn record_outcome(&mut self, class: &[usize], accepted: usize) {
        for (j, &c) in class.iter().enumerate().take(accepted + 1) {
            for e in &mut self.classes {
                e.0 *= Self::CLASS_DECAY;
                e.1 *= Self::CLASS_DECAY;
            }
            self.classes[c].0 += f64::from(u8::from(j < accepted));
            self.classes[c].1 += 1.0;
        }
    }

    /// Verification time of `k` drafts: measured, else estimated from the measured lengths
    /// through the backend's prior ([`crate::spec_cost::CostPrior::verify_time`]); unknown
    /// before a plain step was measured.
    fn verify_time(&self, k: usize) -> Option<f64> {
        self.verify.first().filter(|e| e.1 > 0)?;
        self.prior.verify_time(&self.verify, k)
    }

    /// How many of the draft's tokens to verify: the length with the most expected tokens per
    /// second (0 = a plain step, also until a plain step was measured).
    pub fn cut(&self, chances: &[f64]) -> usize {
        let mut best = (0, 0.0);
        for k in 0..=chances.len() {
            let Some(v) = self.verify_time(k) else { return 0 };
            let rate = expected(chances, k) / v.max(1e-9);
            if rate > best.1 {
                best = (k, rate);
            }
        }
        best.0
    }
}

/// The drafter: the context tokens with their bigram index, the memory and the length policy.
#[derive(Clone)]
pub struct Lookup {
    toks: Vec<u32>,
    /// Bigram `(a << 32) | b` to the last position of `b`.
    index: HashMap<u64, u32>,
    /// Previous end position of the same bigram. Zero cannot end
    /// a bigram and marks the end of the chain.
    previous: Vec<u32>,
    memory: Memory,
    pub policy: Policy,
    pub opts: LookupOptions,
    pub stats: LookupStats,
}

fn bigram(a: u32, b: u32) -> u64 {
    (u64::from(a) << 32) | u64::from(b)
}

/// Right-align the last tokens. The caller waits for a full window
/// before consulting the verification memory.
fn memory_context(tokens: &[u32]) -> [u32; MEMORY_CONTEXT] {
    let mut ctx = [0; MEMORY_CONTEXT];
    let tail = &tokens[tokens.len().saturating_sub(MEMORY_CONTEXT)..];
    ctx[MEMORY_CONTEXT - tail.len()..].copy_from_slice(tail);
    ctx
}

impl Lookup {
    pub fn new(opts: LookupOptions) -> Self {
        let opts = LookupOptions {
            max_draft: opts.max_draft.min(crate::qwen_mtp::MAX_DRAFT),
            min_match: opts.min_match.max(2),
            ..opts
        };
        Self {
            toks: Vec::new(),
            index: HashMap::new(),
            previous: Vec::new(),
            memory: Memory::default(),
            policy: Policy {
                prior: crate::spec_cost::CostPrior::detect(opts.fast_verify),
                ..Policy::default()
            },
            opts,
            stats: LookupStats::default(),
        }
    }

    /// Most drafts a round verifies. A verification on the GPU's decode plans takes up to
    /// [`LookupOptions::max_draft`]; on the CPU, more tokens than the batch-invariant decode
    /// kernels take ([`crate::kernels::decode_max_tokens`], 7 by default) would go through the
    /// prefill GEMM, whose rounding differs from one-token decoding, so with fast verification
    /// (where that is acceptable) the drafts are capped to stay exact on the CPU without changing
    /// the process-wide limit; exact verification raises the limit instead ([`Lookup::prepare`]).
    fn round_cap(&self) -> usize {
        let gpu = crate::gpu::active().is_some() && crate::gpu::decode_enabled();
        if gpu || !self.opts.fast_verify {
            self.opts.max_draft
        } else {
            self.opts.max_draft.min(crate::kernels::decode_max_tokens().saturating_sub(1))
        }
    }

    /// With exact verification, keeps verifications of up to [`LookupOptions::max_draft`] drafts
    /// on the batch-invariant decode kernels (raises the process-wide
    /// [`crate::kernels::set_decode_max_tokens`], as the DSpark and MTP decoders do).
    pub fn prepare(&self) {
        if !self.opts.fast_verify {
            exact_up_to(self.opts.max_draft + 1);
        }
    }

    /// The context tokens.
    pub fn tokens(&self) -> &[u32] {
        &self.toks
    }

    pub fn len(&self) -> usize {
        self.toks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.toks.is_empty()
    }

    /// Complete the index after an append or a long rewind. Each
    /// token adds one link regardless of how frequent its bigram is.
    fn index_tail(&mut self) {
        self.previous.reserve(self.toks.len() - self.previous.len());
        if self.previous.is_empty() && !self.toks.is_empty() {
            self.previous.push(0);
        }
        for i in self.previous.len()..self.toks.len() {
            let k = bigram(self.toks[i - 1], self.toks[i]);
            self.previous.push(self.index.insert(k, i as u32).unwrap_or(0));
        }
    }

    /// Appends tokens to the context.
    pub fn extend(&mut self, tokens: &[u32]) {
        self.toks.extend_from_slice(tokens);
        self.index_tail();
    }

    /// Drops the context from position `len` on.
    pub fn truncate(&mut self, len: usize) {
        if len >= self.toks.len() {
            return;
        }
        if len < self.toks.len() - len {
            self.toks.truncate(len);
            self.index.clear();
            self.previous.clear();
            self.index_tail();
            return;
        }
        for i in (len..self.toks.len()).rev() {
            let k = bigram(self.toks[i - 1], self.toks[i]);
            let head = match self.previous[i] {
                0 => self.index.remove(&k),
                p => self.index.insert(k, p),
            };
            debug_assert_eq!(head, Some(i as u32));
        }
        self.toks.truncate(len);
        self.previous.truncate(len);
    }

    /// A new conversation: the context and the memory are cleared (the calibration and the
    /// measured verification costs are kept: they describe the model and the machine).
    pub fn reset(&mut self) {
        self.toks.clear();
        self.previous.clear();
        self.index.clear();
        self.memory.clear();
    }

    /// Replaces the context (a restored session).
    pub fn set_tokens(&mut self, tokens: &[u32]) {
        let n = self.toks.len().min(tokens.len());
        let common = if self.toks[..n] == tokens[..n] {
            n
        } else {
            self.toks.iter().zip(tokens).take_while(|(a, b)| a == b).count()
        };
        self.truncate(common);
        self.extend(&tokens[common..]);
    }

    /// The longest earlier match of the context's suffix: `(position of its last token, match
    /// length, occurrences agreeing on the next token)`.
    fn find(&self) -> Option<(usize, usize, usize)> {
        let n = self.toks.len();
        if n < 3 {
            return None;
        }
        // The suffix itself is the head, so its first predecessor
        // starts the search directly, with no hash lookup.
        let mut prior = self.previous[n - 1] as usize;
        let mut best: Option<(usize, usize)> = None;
        let mut found = [(0u32, 0u8); MAX_CANDIDATES];
        let mut count = 0;
        for _ in 0..MAX_CANDIDATES {
            if prior == 0 {
                break;
            }
            let p = prior;
            prior = self.previous[p] as usize;
            let mut m = 2;
            while m < MAX_MATCH && m <= p && self.toks[p - m] == self.toks[n - 1 - m] {
                m += 1;
            }
            if m < self.opts.min_match {
                continue;
            }
            found[count] = (self.toks[p + 1], m as u8);
            count += 1;
            if best.is_none_or(|b| m > b.1) {
                best = Some((p, m));
            }
        }
        let (p, m) = best?;
        let next = self.toks[p + 1];
        let floor = m.min(4) as u8;
        let agree = found[..count].iter().filter(|&&(token, mq)| mq >= floor && token == next).count();
        Some((p, m, agree))
    }

    /// The draft for the context (whose last token is the one the target runs next), at most
    /// `k_max` tokens, with each token's calibrated chance of acceptance; empty without a match.
    pub fn draft(&mut self, k_max: usize) -> LookupDraft {
        self.stats.lookups += 1;
        let k_max = k_max.min(self.round_cap());
        let mut d = LookupDraft::default();
        if k_max == 0 {
            return d;
        }
        let Some((p, m, agree)) = self.find() else { return d };
        self.stats.matches += 1;
        d.matched = m;
        let n = self.toks.len();
        let cons = usize::from(agree >= 2);
        let mut ctx = memory_context(&self.toks);
        let proposal = &self.toks[p + 1..n.min(p + 1 + k_max)];
        d.tokens.reserve_exact(proposal.len());
        d.chances.reserve_exact(proposal.len());
        d.class.reserve_exact(proposal.len());
        for (i, &t) in proposal.iter().enumerate() {
            if self.opts.memory && n + i >= MEMORY_CONTEXT && self.memory.refuted(&ctx, t) {
                d.vetoed = true;
                self.stats.vetoed += 1;
                break;
            }
            let class = (len_bucket(m) * 2 + cons) * DEPTHS + i.min(DEPTHS - 1);
            d.tokens.push(t);
            d.chances.push(self.policy.chance(class));
            d.class.push(class);
            ctx.rotate_left(1);
            ctx[MEMORY_CONTEXT - 1] = t;
        }
        d
    }

    /// How many of a draft's tokens to verify (see [`LookupOptions::cost_aware`]).
    pub fn cut(&mut self, d: &LookupDraft) -> usize {
        if d.tokens.is_empty() {
            return 0;
        }
        if !self.opts.cost_aware {
            return d.tokens.len();
        }
        let k = self.policy.cut(&d.chances);
        if k > 0 {
            self.policy.idle = 0;
            return k;
        }
        // Probe now and then so that a poor early estimate does not stick: up to 2 drafts, once
        // the plain steps since the last probe have earned its expected loss (after 8 while
        // plain steps are not measured: chained greedy steps record theirs when the chain ends).
        self.policy.idle += 1;
        let k = d.tokens.len().min(2);
        let p = &self.policy;
        let due = match (p.verify_time(0), p.verify_time(k)) {
            (Some(plain), Some(v)) => {
                let samples = p.verify.iter().skip(1).map(|e| e.1).sum();
                crate::spec_cost::probe_due(p.idle, v - expected(&d.chances, k) * plain, plain, samples)
            }
            _ => p.idle >= 8,
        };
        if due {
            self.policy.idle = 0;
            return k;
        }
        0
    }

    /// Records a verification round: `drafts` (the verified part of a draft, `class` its
    /// calibration classes, empty for drafts of another source), the committed tokens `out`
    /// (`accepted` drafts, then the target's own token if any), before `out` joins the context
    /// (whose last token is the one the round ran first).
    fn observe(&mut self, drafts: &[u32], class: &[usize], out: &[u32], accepted: usize) {
        if !class.is_empty() {
            self.policy.record_outcome(class, accepted);
            self.stats.rounds += 1;
            self.stats.drafted += drafts.len();
            self.stats.accepted += accepted;
        }
        if !self.opts.memory || drafts.is_empty() {
            return;
        }
        let n = self.toks.len();
        let mut ctx = memory_context(&self.toks);
        for (j, &d) in drafts.iter().enumerate().take(accepted + 1) {
            let Some(&actual) = out.get(j) else { break };
            if n + j >= MEMORY_CONTEXT {
                self.memory.observe(&ctx, d, actual);
            }
            ctx.rotate_left(1);
            ctx[MEMORY_CONTEXT - 1] = actual;
        }
    }

    /// For a decoder with its own draft source: the lookup draft to verify this round instead
    /// (its tokens and calibration classes), if the context match is long (at least
    /// [`LONG_MATCH`] tokens: shorter ones are where draft models do better) and it promises more
    /// tokens per second than the other source's round would (`other_tokens` committed in
    /// `other_secs`; 0 seconds: compare tokens only).
    pub fn draft_over(&mut self, k_max: usize, other_tokens: f64, other_secs: f64) -> Option<(Vec<u32>, Vec<usize>)> {
        self.prepare();
        let mut d = self.draft(k_max);
        if d.matched < LONG_MATCH {
            return None;
        }
        let k = self.cut(&d);
        if k == 0 {
            return None;
        }
        let e = expected(&d.chances, k);
        let better = match self.policy.verify_time(k) {
            Some(v) if other_secs > 0.0 => e / v.max(1e-9) > other_tokens / other_secs,
            _ => e > other_tokens,
        };
        if !better {
            return None;
        }
        d.tokens.truncate(k);
        d.class.truncate(k);
        Some((d.tokens, d.class))
    }

    /// For a decoder with its own draft source, in a round its source does not draft (a plain
    /// round otherwise): the lookup draft to verify instead, as [`LookupRounds`] chooses it (any
    /// match whose cost-aware cut keeps a token), and the length of the context match found (0:
    /// none).
    pub fn draft_plain(&mut self, k_max: usize) -> (Option<crate::dspark::LookupPick>, usize) {
        self.prepare();
        let mut d = self.draft(k_max);
        let m = d.matched;
        let k = self.cut(&d);
        if k == 0 {
            return (None, m);
        }
        d.tokens.truncate(k);
        d.class.truncate(k);
        (Some((d.tokens, d.class)), m)
    }

    /// Records a round of a decoder that verified `drafts` (from this drafter when `class` is
    /// not empty) and committed `out`, then appends `out` to the context.
    pub fn commit(&mut self, drafts: &[u32], class: &[usize], out: &[u32], accepted: usize) {
        self.observe(drafts, class, out, accepted);
        self.extend(out);
    }
}

/// Keeps verification passes of up to `t` tokens on the batch-invariant decode kernels (the
/// process-wide [`crate::kernels::set_decode_max_tokens`], which never lowers it).
pub fn exact_up_to(t: usize) {
    if t > crate::kernels::decode_max_tokens() {
        crate::kernels::set_decode_max_tokens(t);
    }
}

/// The speculative test of `drafts` (prompt lookup's, each proposed with probability 1, or a
/// draft model's) against the target's
/// `logits` (`[drafts + 1, vocab]`): the committed tokens (ending at the first stop token, if any)
/// and the number of drafts accepted. With a repetition penalty, the accepted tokens count as
/// seen for the next positions, as one-token decoding would have it.
///
/// Each position's token is the one [`Sampler::sample`] draws from the target's logits there,
/// and a draft is accepted when it is that token. For a draft proposed with probability 1 this
/// is the speculative sampling test (accepted with the target's probability of the draft, else
/// a token of the rest of its distribution), with the draws of plain decoding: one per token,
/// whatever was drafted. So a reply does not depend on which drafts were verified (their
/// lengths follow measured times, [`LookupOptions::cost_aware`]): the same seed gives the
/// tokens of plain decoding. The same holds for a draft model's drafts, however they were chosen
/// (the committed tokens are the sampler's, never the drafts'): the DSpark and MTP decoders draw
/// theirs with the uniforms these draws will take ([`Sampler::peek_uniform`]), so that a draft
/// is the token drawn here wherever the draft's distribution is the target's.
pub fn accept(sampler: &mut Sampler, logits: &[f32], v: usize, drafts: &[u32], stop: &[u32]) -> (Vec<u32>, usize) {
    let mut out = Vec::with_capacity(drafts.len() + 1);
    let mut accepted = 0;
    for (j, &d) in drafts.iter().enumerate() {
        let t = sampler.sample(&logits[j * v..(j + 1) * v]);
        out.push(t);
        if t != d {
            break;
        }
        accepted += 1;
        if stop.contains(&d) {
            break;
        }
    }
    if accepted == drafts.len() && !out.last().is_some_and(|t| stop.contains(t)) {
        out.push(sampler.sample(&logits[drafts.len() * v..(drafts.len() + 1) * v]));
    }
    if let Some(i) = out.iter().position(|t| stop.contains(t)) {
        out.truncate(i + 1);
    }
    (out, accepted)
}

/// Prompt-lookup speculative decoding over a target model's session ([`crate::generate::RoundDecoder`];
/// see the module docs). The drafter's context should end with the session's tokens (drafts
/// are looked up in it): the decoder appends the tokens it commits, and when dropped removes the
/// last committed one again if the target has not run it.
pub struct LookupRounds<'a, M: Target> {
    model: &'a M,
    pub sess: &'a mut M::Sess,
    pub lookup: &'a mut Lookup,
    next: Option<u32>,
    /// Context length and session length when the rounds started.
    base: (usize, usize),
    pub stats: MtpStats,
}

impl<'a, M: Target> LookupRounds<'a, M> {
    pub fn new(model: &'a M, sess: &'a mut M::Sess, lookup: &'a mut Lookup) -> Self {
        let base = (lookup.len(), model.session_len(sess));
        lookup.prepare();
        Self {
            model,
            sess,
            lookup,
            next: None,
            base,
            stats: MtpStats::default(),
        }
    }
}

impl<M: Target> Drop for LookupRounds<'_, M> {
    fn drop(&mut self) {
        let n = self.model.session_len(self.sess);
        self.lookup.truncate(self.base.0 + n.saturating_sub(self.base.1));
    }
}

impl<M: Target> crate::generate::RoundDecoder for LookupRounds<'_, M> {
    fn push(&mut self, token: u32) {
        assert!(self.next.is_none(), "push follows prefill; step commits its own tokens");
        self.next = Some(token);
        self.lookup.extend(&[token]);
    }

    fn step(&mut self, sampler: &mut Sampler, max_new: usize) -> Vec<u32> {
        self.step_emit(sampler, max_new, &mut |_| true)
    }

    fn step_emit(&mut self, sampler: &mut Sampler, max_new: usize, emit: &mut dyn FnMut(u32) -> bool) -> Vec<u32> {
        let next = self.next.expect("push a first token before step");
        let model = self.model;
        let n = model.session_len(self.sess);
        let t0 = crate::clock::Instant::now();
        let mut d = self.lookup.draft(max_new.max(1) - 1);
        let k = self.lookup.cut(&d);
        d.tokens.truncate(k);
        d.class.truncate(k);
        let draft_secs = t0.elapsed().as_secs_f64();
        // No draft worth verifying: greedy passes chained on the device (where the model has them),
        // each token committed and streamed as it comes, until a draft is worth verifying (the
        // pass already queued then still runs: its token is the next round's first).
        if k == 0 && sampler.chainable() && max_new > 0 {
            let (sess, lookup) = (&mut *self.sess, &mut *self.lookup);
            let stop = lookup.opts.stop.clone();
            let mut out: Vec<u32> = Vec::new();
            let taken = std::cell::Cell::new(0usize);
            let mut on = |t: u32| -> crate::generate::Chain {
                use crate::generate::Chain;
                out.push(t);
                taken.set(out.len());
                lookup.extend(&[t]);
                if !emit(t) || stop.contains(&t) {
                    return Chain::Stop;
                }
                let d = lookup.draft((max_new - out.len()).saturating_sub(1));
                if lookup.cut(&d) > 0 { Chain::Last } else { Chain::Go }
            };
            if let Some(kept) = crate::generate::decode_chain(model, sess, sampler, next, max_new, &mut on, &|| taken.get()) {
                let secs = t0.elapsed().as_secs_f64();
                if std::env::var_os("OXINFER_DEBUG_DRAFT").is_some() {
                    eprintln!("[lookup: chained {kept} plain steps; ms: {:.1}]", secs * 1e3);
                }
                if kept > 0 {
                    self.lookup.policy.record_time(0, (secs - draft_secs) / kept as f64);
                }
                self.next = out.last().copied();
                let st = &mut self.stats;
                st.rounds += kept;
                st.emitted += out.len();
                if st.per_round.is_empty() {
                    st.per_round.resize(1, 0);
                }
                st.per_round[0] += kept;
                st.draft_secs += draft_secs;
                st.verify_secs += secs - draft_secs;
                return out;
            }
        }
        let v = model.vocab_size();
        let stop = std::mem::take(&mut self.lookup.opts.stop);
        let (out, accepted) = if k == 0 {
            // A round without a draft is a one-token step, on the threads of one
            // (`pool::decode_scope`, as plain decoding's steps: on an M3 Ultra the efficiency
            // cores' shares of a short region finish last, and such a round of Qwen4-35B-A3B
            // UD-Q4_K_M took 31 ms on the CPU where plain decoding's step took 25).
            let _decode = crate::pool::decode_scope();
            let logits = model.forward(self.sess, &[next]);
            let t = sampler.sample(&logits);
            (vec![t], 0)
        } else {
            let mut seq = Vec::with_capacity(k + 1);
            seq.push(next);
            seq.extend_from_slice(&d.tokens);
            let logits = model.forward_verify(self.sess, &seq, &[], &mut Vec::new(), self.lookup.opts.fast_verify);
            let (out, a) = accept(sampler, &logits, v, &d.tokens, &stop);
            model.truncate(self.sess, n + out.len());
            (out, a)
        };
        self.lookup.opts.stop = stop;
        let secs = t0.elapsed().as_secs_f64();
        self.lookup.policy.record_time(k, secs - draft_secs);
        self.lookup.commit(&d.tokens, &d.class, &out, accepted);
        self.next = out.last().copied();
        let st = &mut self.stats;
        st.rounds += 1;
        st.drafted += k;
        st.accepted += accepted;
        st.emitted += out.len();
        if st.per_round.len() <= accepted {
            st.per_round.resize(accepted + 1, 0);
        }
        st.per_round[accepted] += 1;
        st.draft_secs += draft_secs;
        st.verify_secs += secs - draft_secs;
        if std::env::var_os("OXINFER_DEBUG_DRAFT").is_some() && k > 0 {
            eprintln!(
                "[lookup: match {} k {k} accepted {accepted}{}; {:.1} ms]",
                d.matched,
                if d.vetoed { " (vetoed)" } else { "" },
                (secs - draft_secs) * 1e3
            );
        }
        for &t in &out {
            emit(t);
        }
        out
    }

    fn rounds(&self) -> usize {
        self.stats.rounds
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::{Flow, RoundDecoder, TextLm};

    const V: usize = 50;
    const H: usize = 4;

    /// A toy target whose greedy continuation is a function of the last three tokens (so text
    /// repeats and prompt lookup matches), with some spread for sampling.
    struct Toy;

    #[derive(Clone, Default)]
    struct ToySess(Vec<u32>);

    fn next_of(ctx: &[u32]) -> u32 {
        let n = ctx.len();
        let (a, b, c) = (ctx[n.saturating_sub(3)], ctx[n.saturating_sub(2)], ctx[n - 1]);
        // Mostly a cycle through the prompt's material, sometimes a jump.
        if (a + b + c) % 7 == 0 {
            (c * 3 + 1) % V as u32
        } else {
            (c + 1) % 12
        }
    }

    impl TextLm for Toy {
        type Sess = ToySess;
        fn new_session(&self) -> ToySess {
            ToySess::default()
        }
        fn hidden_size(&self) -> usize {
            H
        }
        fn n_layers(&self) -> usize {
            1
        }
        fn session_len(&self, s: &ToySess) -> usize {
            s.0.len()
        }
        fn forward_hidden_mm(&self, s: &mut ToySess, tokens: &[u32], _mm: &[(usize, &[f32])]) -> Vec<f32> {
            let mut out = vec![0f32; tokens.len() * H];
            for (i, &t) in tokens.iter().enumerate() {
                s.0.push(t);
                out[i * H] = next_of(&s.0) as f32;
                out[i * H + 1] = s.0.len() as f32;
            }
            out
        }
        fn logits(&self, hidden: &[f32], t: usize) -> Vec<f32> {
            let mut l = vec![0f32; t * V];
            for i in 0..t {
                let (next, pos) = (hidden[i * H] as usize, hidden[i * H + 1] as usize);
                for (j, x) in l[i * V..(i + 1) * V].iter_mut().enumerate() {
                    *x = ((j * 7 + pos * 3) % 11) as f32 * 0.1;
                }
                l[i * V + next] += 2.5;
            }
            l
        }
    }

    impl Target for Toy {
        fn forward_feats(
            &self,
            s: &mut ToySess,
            tokens: &[u32],
            mm: &[(usize, &[f32])],
            _layers: &[usize],
            feats: &mut Vec<f32>,
        ) -> Vec<f32> {
            feats.clear();
            self.forward_hidden_mm(s, tokens, mm)
        }
        fn embed_row(&self, _token: u32, out: &mut [f32]) {
            out.fill(0.0);
        }
        fn head_raw(&self, hidden: &[f32], t: usize) -> Vec<f32> {
            self.logits(hidden, t)
        }
        fn vocab_size(&self) -> usize {
            V
        }
        fn truncate(&self, s: &mut ToySess, len: usize) {
            s.0.truncate(len);
        }
    }

    #[test]
    fn index_and_matching() {
        let mut lk = Lookup::new(LookupOptions::default());
        lk.extend(&[1, 2, 3, 4, 5, 9, 9, 1, 2, 3]);
        let d = lk.draft(4);
        assert_eq!(d.tokens, [4, 5, 9, 9]);
        assert_eq!(d.matched, 3);
        lk.truncate(8);
        assert_eq!(lk.tokens(), [1, 2, 3, 4, 5, 9, 9, 1]);
        lk.extend(&[2, 7]);
        assert!(lk.draft(4).tokens.is_empty());
        // The longest match wins over a more recent shorter one.
        let mut lk = Lookup::new(LookupOptions::default());
        lk.extend(&[8, 1, 2, 3, 40, 0, 5, 2, 3, 41, 0, 8, 1, 2, 3]);
        assert_eq!(lk.draft(2).tokens, [40, 0]);
        lk.set_tokens(&[8, 1, 2, 3, 40, 0, 5, 2, 3]);
        assert_eq!(lk.draft(2).tokens, [40, 0]);
    }

    #[test]
    fn occurrence_chains_follow_rewinds_and_restores() {
        // Slow reference without an index. Include more matches than
        // the candidate cap, ties and overlapping repeated suffixes.
        fn reference(t: &[u32], minimum: usize) -> Option<(usize, usize, usize)> {
            let n = t.len();
            if n < 3 {
                return None;
            }
            let matches: Vec<_> = t[..n - 1]
                .windows(2)
                .enumerate()
                .rev()
                .filter(|(_, w)| *w == &t[n - 2..])
                .take(MAX_CANDIDATES)
                .filter_map(|(i, _)| {
                    let m = t[..i + 2]
                        .iter()
                        .rev()
                        .zip(t.iter().rev())
                        .take(MAX_MATCH)
                        .take_while(|(a, b)| a == b)
                        .count();
                    (m >= minimum).then_some((i + 1, m))
                })
                .collect();
            let &(p, m) = matches.iter().max_by_key(|&&(p, m)| (m, p))?;
            let agree = matches.iter().filter(|&&(q, k)| k >= m.min(4) && t[q + 1] == t[p + 1]).count();
            Some((p, m, agree))
        }
        let mut lk = Lookup::new(LookupOptions::default());
        let mut seed = 99u32;
        for width in [1, 2, 7, 65] {
            let tokens: Vec<_> = (0..600)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 8) % width
                })
                .collect();
            for min in [2, 4, 32, 65] {
                lk.opts.min_match = min;
                lk.reset();
                for &end in &[0, 1, 3, 20, 180, 520, 510, 315, 2, 0, 99, 512] {
                    lk.set_tokens(&tokens[..end]);
                    assert_eq!(lk.tokens(), &tokens[..end]);
                    assert_eq!(lk.find(), reference(lk.tokens(), min));
                    let mut branch = lk.clone();
                    branch.truncate(end.saturating_sub(4));
                    branch.extend(&tokens[100..106]);
                    assert_eq!(branch.find(), reference(branch.tokens(), min));
                    for &t in &tokens[end..end + 8] {
                        lk.extend(&[t]);
                        assert_eq!(lk.find(), reference(lk.tokens(), min));
                    }
                }
            }
        }
    }

    #[test]
    fn memory_vetoes_refuted_drafts() {
        let mut lk = Lookup::new(LookupOptions::default());
        lk.extend(&[10, 11, 12, 13, 14, 15, 10, 11, 12, 13]);
        assert_eq!(lk.draft(2).tokens, [14, 15]);
        // The target refuted 14 after [10, 11, 12, 13] and produced 20.
        let ctx = [10, 11, 12, 13];
        lk.memory.observe(&ctx, 14, 20);
        let d = lk.draft(2);
        assert!(d.tokens.is_empty() && d.vetoed);
        // Accepted there later: no veto any more.
        lk.memory.observe(&ctx, 14, 14);
        assert_eq!(lk.draft(2).tokens, [14, 15]);
        lk.opts.memory = false;
        lk.memory.observe(&ctx, 14, 20);
        assert_eq!(lk.draft(2).tokens, [14, 15]);
    }

    fn plain(prompt: &[u32], s: &mut Sampler, n: usize) -> Vec<u32> {
        let toy = Toy;
        let mut ps = toy.new_session();
        let hs = crate::generate::prefill(&toy, &mut ps, prompt, 3, &[]);
        let lg = toy.logits(&hs[hs.len() - H..], 1);
        crate::generate::decode(&toy, &mut ps, lg, s, &[], n, &mut |_| Flow::Continue).tokens
    }

    /// Greedy prompt-lookup decoding gives the plain greedy tokens, with every option, and keeps
    /// the context in step with the session.
    #[test]
    fn greedy_lookup_matches_plain_decoding() {
        let prompt: Vec<u32> = (0..12).chain(0..12).chain([3, 4, 5]).collect();
        let want = plain(&prompt, &mut Sampler::new(0.0, 0, 1.0, 1), 150);
        for (cost_aware, memory) in [(false, false), (false, true), (true, true), (true, false)] {
            let toy = Toy;
            let mut sess = toy.new_session();
            // The toy target is exact either way; fast verification leaves the process-wide
            // decode-kernel limit alone for the tests running alongside.
            let mut lk = Lookup::new(LookupOptions {
                cost_aware,
                memory,
                ..Default::default()
            });
            let hs = crate::generate::prefill(&toy, &mut sess, &prompt, 3, &[]);
            lk.extend(&prompt);
            let lg = toy.logits(&hs[hs.len() - H..], 1);
            let mut s = Sampler::new(0.0, 0, 1.0, 1);
            let (d, st) = {
                let mut dec = LookupRounds::new(&toy, &mut sess, &mut lk);
                let d = crate::generate::decode_rounds(&mut dec, &lg, &mut s, &[], 150, &mut |_| Flow::Continue);
                (d, dec.stats.clone())
            };
            assert_eq!(d.tokens, want, "cost_aware {cost_aware} memory {memory}");
            assert_eq!(lk.tokens(), &sess.0[..], "context in step");
            // With `cost_aware` the draft lengths follow measured times, which on the toy are a
            // few microseconds of noise: only the tokens are checked then.
            if !cost_aware {
                assert!(st.accepted > 50 && st.rounds < 120, "{st:?}");
                assert!(st.accepted < st.drafted, "some drafts rejected: {st:?}");
            }
        }
    }

    /// Sampled prompt-lookup decoding gives the tokens plain decoding samples with the same
    /// seed, whatever was drafted (cost-aware lengths follow measured times; drafts are
    /// accepted and rejected along the way): every token takes one draw of the generator, the
    /// one plain decoding takes there. With top-k / top-p cuts and a repetition penalty too.
    #[test]
    fn sampled_lookup_matches_plain_decoding() {
        let prompt: Vec<u32> = (0..12).chain(0..12).chain([3, 4, 5]).collect();
        let samplers: [&dyn Fn(u64) -> Sampler; 3] = [
            &|seed| Sampler::new(0.3, 0, 1.0, seed),
            &|seed| Sampler::new(0.5, 8, 0.9, seed),
            &|seed| Sampler::new(0.3, 0, 1.0, seed).with_repetition_penalty(1.1),
        ];
        let (mut drafted, mut accepted) = (0, 0);
        for (i, sampler) in samplers.iter().enumerate() {
            for seed in 1..6 {
                let want = plain(&prompt, &mut sampler(seed), 120);
                for (cost_aware, memory) in [(false, false), (false, true), (true, true)] {
                    let toy = Toy;
                    let mut sess = toy.new_session();
                    let mut lk = Lookup::new(LookupOptions {
                        cost_aware,
                        memory,
                        ..Default::default()
                    });
                    let hs = crate::generate::prefill(&toy, &mut sess, &prompt, 3, &[]);
                    lk.extend(&prompt);
                    let lg = toy.logits(&hs[hs.len() - H..], 1);
                    let mut s = sampler(seed);
                    let mut dec = LookupRounds::new(&toy, &mut sess, &mut lk);
                    let d = crate::generate::decode_rounds(&mut dec, &lg, &mut s, &[], 120, &mut |_| Flow::Continue);
                    assert_eq!(d.tokens, want, "sampler {i} seed {seed} cost_aware {cost_aware} memory {memory}");
                    if !cost_aware {
                        drafted += dec.stats.drafted;
                        accepted += dec.stats.accepted;
                    }
                }
            }
        }
        // (The test would pass trivially without drafts, or with none rejected.)
        assert!(accepted > 0 && accepted < drafted, "{accepted} accepted of {drafted}");
    }

    /// A filter whose mask depends on the token before: forbids the tokens whose sum with it is
    /// a multiple of 5 (the toy's usual successor of 2 and 7 among them).
    #[derive(Clone)]
    struct NotLikeLast(u32);
    impl crate::sampler::TokenFilter for NotLikeLast {
        fn mask(&mut self, logits: &mut [f32]) {
            for (i, l) in logits.iter_mut().enumerate() {
                if (i as u32 + self.0).is_multiple_of(5) {
                    *l = f32::NEG_INFINITY;
                }
            }
        }
        fn accept(&mut self, token: u32) {
            self.0 = token;
        }
        fn fork(&self) -> Box<dyn crate::sampler::TokenFilter> {
            Box::new(self.clone())
        }
        fn complete(&self) -> bool {
            true
        }
    }

    /// With a filter and a log-probability record on the sampler (constrained decoding),
    /// prompt-lookup rounds give the tokens and the record of plain decoding under the same
    /// filter: verification masks every position, and drafts outside the filter are rejected.
    #[test]
    fn guided_lookup_matches_guided_plain_decoding() {
        let prompt: Vec<u32> = (0..12).chain(0..12).chain([3, 4, 5]).collect();
        let guided = || {
            let mut s = Sampler::new(0.0, 0, 1.0, 1);
            let log = s.set_guide(Some(Box::new(NotLikeLast(5))), Some(2));
            (s, log)
        };
        let (mut s, want_log) = guided();
        let want = plain(&prompt, &mut s, 150);
        assert_eq!(s.take_guide().unwrap().tokens, want);
        assert!(want.windows(2).all(|w| !(w[0] + w[1]).is_multiple_of(5)) && !want[0].is_multiple_of(5));
        // The filter changes the reply: the test would pass trivially otherwise.
        assert_ne!(want, plain(&prompt, &mut Sampler::new(0.0, 0, 1.0, 1), 150));

        let toy = Toy;
        let mut sess = toy.new_session();
        let mut lk = Lookup::new(LookupOptions {
            cost_aware: false,
            ..Default::default()
        });
        let hs = crate::generate::prefill(&toy, &mut sess, &prompt, 3, &[]);
        lk.extend(&prompt);
        let lg = toy.logits(&hs[hs.len() - H..], 1);
        let (mut s, log) = guided();
        let (d, st) = {
            let mut dec = LookupRounds::new(&toy, &mut sess, &mut lk);
            let d = crate::generate::decode_rounds(&mut dec, &lg, &mut s, &[], 150, &mut |_| Flow::Continue);
            (d, dec.stats.clone())
        };
        assert_eq!(d.tokens, want);
        assert_eq!(s.take_guide().unwrap().tokens, want, "every committed token reached the guide");
        assert_eq!(*log.lock().unwrap(), *want_log.lock().unwrap());
        assert!(
            st.drafted > 0 && st.accepted > 0 && st.accepted < st.drafted,
            "drafts accepted and rejected: {st:?}"
        );
    }

    /// Sampled prompt-lookup decoding keeps the target's distribution: the first token after a
    /// prompt whose lookup always proposes the same continuation.
    #[test]
    fn sampled_lookup_keeps_the_distribution() {
        let prompt: Vec<u32> = (0..12).chain(0..5).collect();
        let toy = Toy;
        // Two samples of the same distribution over 50 tokens differ by about 0.02 in total
        // variation at this size.
        let n = 40_000;
        let (mut hist, mut want) = (vec![0usize; V], vec![0usize; V]);
        let mut s = Sampler::new(1.0, 0, 1.0, 11);
        for _ in 0..n {
            want[plain(&prompt, &mut s, 2)[1] as usize] += 1;
        }
        for _ in 0..n {
            let mut sess = toy.new_session();
            let mut lk = Lookup::new(LookupOptions {
                cost_aware: false,
                ..Default::default()
            });
            let hs = crate::generate::prefill(&toy, &mut sess, &prompt, 4, &[]);
            lk.extend(&prompt);
            let lg = toy.logits(&hs[hs.len() - H..], 1);
            let mut dec = LookupRounds::new(&toy, &mut sess, &mut lk);
            let first = s.sample(&lg);
            dec.push(first);
            let out = dec.step(&mut s, 3);
            hist[out[0] as usize] += 1;
        }
        let tv: f64 = hist.iter().zip(&want).map(|(&a, &b)| (a as f64 - b as f64).abs()).sum::<f64>() / (2.0 * n as f64);
        assert!(tv < 0.035, "total variation {tv}");
    }

    #[test]
    fn cost_aware_cut() {
        let mut p = Policy {
            prior: crate::spec_cost::CostPrior::new(crate::spec_cost::VerifyBackend::MetalExact),
            ..Policy::default()
        };
        assert_eq!(p.cut(&[0.9, 0.9]), 0, "unmeasured: a plain step first");
        p.record_time(0, 0.010);
        p.record_time(0, 0.010);
        // No verification measured yet: the backend's prior (Metal, exact kernels: 2 tokens cost
        // 1.15 plain steps, 5 tokens 2).
        assert_eq!(p.cut(&[0.1, 0.1]), 0);
        assert_eq!(p.cut(&[0.5, 0.5]), 1);
        assert_eq!(p.cut(&[0.99, 0.99, 0.99, 0.99]), 4);
        p.record_time(4, 0.030);
        p.record_time(4, 0.030);
        // Verifying 4 costs 3 plain steps: only worth it with high chances, and 3 drafts (22.6 ms
        // between the measured lengths in the prior's shape) are worth more.
        assert_eq!(p.cut(&[0.2, 0.2, 0.2, 0.2]), 0);
        assert_eq!(p.cut(&[0.99, 0.99, 0.99, 0.99]), 3);
        p.record_time(3, 0.026);
        p.record_time(3, 0.026);
        assert_eq!(p.cut(&[0.99, 0.99, 0.99, 0.99]), 4);
    }
}
