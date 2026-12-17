//! The cost model shared by the speculative decoding policies (DSpark's [`crate::dspark::Adaptive`],
//! prompt lookup's [`crate::lookup::Policy`], MTP's [`crate::qwen_mtp::DraftCosts`] and the Gemma 4
//! assistant's [`ChainPolicy`]): what verifying `k` drafts costs, as a multiple of a plain
//! one-token step.
//!
//! Each policy measures the verification passes it runs (a moving average per number of drafts),
//! and a length it has not measured is estimated from the measured ones through the shape of a
//! small prior table, keyed on where the passes run ([`VerifyBackend`]): a pass of `t` tokens on
//! the exact multi-token matvecs of the Metal decode library costs far more per token than on its
//! fast batched kernels, and the CPU's are different again. A policy therefore needs only a plain
//! step measured to price every length, and its first measurement of a length replaces the
//! guess. The tables are measured on an M5 Max (Qwen3-8B Q4_K_M and Q8_0 verification passes,
//! the mean of the two formats; see docs/performance.md, `OXINFER_SPEC_SWEEP`), the CUDA ones
//! on an RTX 5080 (Qwen3-8B, two formats) and a DGX Spark (one model): online measurements
//! correct them within a few rounds of each length.

/// Where verification passes run, for [`CostPrior::detect`].
///
/// A new backend goes at the end: the value of a variant does not change between releases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VerifyBackend {
    /// Metal decode plans, exact multi-token matvecs (`fast_verify` off).
    MetalExact,
    /// Metal decode plans, fast batched kernels (`fast_verify`, the default).
    MetalFast,
    /// CUDA decode plans.
    Cuda,
    /// The CPU kernels (also any other backend without decode plans).
    Cpu,
    /// CUDA decode plans on a unified-memory device, where a one-token step is bound by the
    /// read of the weights and a multi-token step reads them once
    /// ([`crate::gpu::Backend::steps_bound_by_reads`]): the exact sweeps, or the prefill GEMMs
    /// when those are asked for ([`crate::gpu::Backend::fast_rows_from`]).
    CudaFast,
}

impl VerifyBackend {
    /// The backend verification passes run on in this process, with fast verification asked
    /// for (`fast`) or not.
    pub fn detect(fast: bool) -> Self {
        match crate::gpu::active() {
            Some(b) if crate::gpu::decode_enabled() && b.decodes() => {
                if b.name() == "metal" {
                    if fast { Self::MetalFast } else { Self::MetalExact }
                } else if b.name().starts_with("cuda") {
                    if b.steps_bound_by_reads() || (fast && b.fast_rows_from().is_some()) {
                        Self::CudaFast
                    } else {
                        Self::Cuda
                    }
                } else {
                    Self::Cpu
                }
            }
            _ => Self::Cpu,
        }
    }
}

/// A drafter, for [`fast_verify_for`].
///
/// A new drafter goes at the end: the value of a variant does not change between releases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DraftSource {
    /// A DSpark / DFlash draft model ([`crate::dspark`]).
    Dspark,
    /// The checkpoint's multi-token prediction layer ([`crate::qwen_mtp`]).
    Mtp,
    /// Prompt lookup on its own ([`crate::lookup::LookupRounds`]).
    Lookup,
}

/// Whether the device's fast verification kernels are not its one-token kernels in rounding,
/// so that a reply verified on them follows the lengths of its rounds: Metal's decode plans
/// (`metal_fastv.metal`, and the one-token plan a round without drafts runs on). CUDA's
/// multi-token steps are its one-token steps bit for bit unless `OXINFER_CUDA_MULTI_FAST=1`
/// asks for the GEMMs, and the CPU's are within the decode kernels' token limit.
pub fn fast_verify_rounds_by_length() -> bool {
    crate::gpu::decode_enabled() && crate::gpu::active().is_some_and(|b| b.decodes() && b.name() == "metal")
}

/// Whether the rounds of `drafter` verify on the device's fast batched kernels
/// ([`crate::dspark::DsparkOptions::fast_verify`]): with fast verification asked for or left
/// at its default (`fast`), and either asked for every drafter (`all`) or a drafter whose
/// rounds it pays for.
///
/// Where a fast round rounds by its length ([`fast_verify_rounds_by_length`]) a reply follows
/// its rounds, and so what its session measured and decided for the replies before: fast
/// verification is then the default only where exact verification costs much. Measured on an
/// M3 Ultra (docs/performance.md, "What exact verification costs on Metal"): an MTP layer's
/// rounds (at most 4 tokens by default) and prompt lookup's own cost nothing to 3% more on
/// the exact kernels, and are verified on them unless `all`; a DSpark draft's blocks of 8
/// tokens decode 14% to 17% slower there (22% to 44% on an M5 Max), below plain decoding,
/// and keep the fast kernels.
pub fn fast_verify_for(drafter: DraftSource, fast: bool, all: bool) -> bool {
    fast && (all || drafter == DraftSource::Dspark || !fast_verify_rounds_by_length())
}

/// Prior cost of a verification pass of `t` tokens (`TABLE[t - 1]`, t = 1 to 16) as a multiple
/// of a one-token step (see the module docs). Measured up to 8 tokens (the mean of Qwen3-8B
/// Q4_K_M and Q8_0, whose own ratios differ by up to 1.6 times: Q4_K's exact multi-token rows
/// cost the most per token), extended at the last measured growth per token beyond.
const METAL_EXACT: [f64; 16] = [
    1.0, 1.15, 1.36, 1.63, 2.0, 2.4, 2.87, 3.39, 3.94, 4.49, 5.04, 5.59, 6.14, 6.69, 7.24, 7.79,
];
/// The fast batched kernels: a step from one token to two (the matrix kernels replace the
/// one-token ones; Q4_K_M 1.92, Q8_0 1.26), then nearly flat up to 8 tokens; beyond, a guess.
const METAL_FAST: [f64; 16] = [
    1.0, 1.59, 1.61, 1.62, 1.63, 1.64, 1.66, 1.68, 1.9, 1.97, 2.04, 2.11, 2.18, 2.25, 2.32, 2.4,
];
/// CUDA decode plans on a discrete card: the exact multi-token sweeps, which read each weight
/// once for a step's tokens. Measured up to 8 tokens on an RTX 5080 (Qwen3-8B with its DSpark
/// draft, `--spec-draft-fixed --draft-tokens 1..7`, the median verification of 120 tokens of
/// a prose reply, two runs each; nothing to rewind, the model has no recurrent state): Q4_K_M
/// 7.5 to 7.6, 7.9 to 8.4, 8.6, 9.3 to 9.7, 10.4 to 10.8, 11.7 to 12.3 and 13.3 ms against
/// 7.2 for a plain step (137 to 139 tok/s), Q5_K_M 8.3 to 8.4, 8.8 to 9.7, 9.4 to 10.3, 10.2,
/// 10.7 to 11.8, 11.8 to 12.0 and 12.8 to 13.5 against 7.8 (125 to 130 tok/s); the table is
/// the mean of the two files' ratios, extended at 0.15 a token beyond (docs/performance.md).
/// A model of routed experts pays each token's own experts and costs more: the table before
/// was Qwen4-35B-A3B UD-Q4_K_M with its MTP layer on an RTX PRO 6000 (`--mtp-fixed
/// --draft-tokens 1..7`: 6.56, 7.32, 8.14, 8.75, 9.59, 10.38 and 11.19 ms against 4.71 for a
/// one-token round, 1.39 to 2.38), which a dense model's passes were 24% to 30% under, and
/// Inkling-2 Mini UD-IQ2_XXS with its DSpark draft on the RTX 5080 measures 12.5, 15.5, 19.6,
/// 22.5, 25.2, 27.8 and 30.2 ms against 9.0 (1.39 to 3.36; the policy then drafts in 14 of
/// 370 rounds, 106.5 tok/s for 110.3 plain). A prior that is too low is put right by the
/// first round of each length; one that is too high keeps a policy from trying the length
/// at all.
const CUDA: [f64; 16] = [
    1.0, 1.06, 1.15, 1.22, 1.31, 1.45, 1.59, 1.76, 1.91, 2.06, 2.21, 2.36, 2.51, 2.66, 2.81, 2.96,
];
/// Multi-token steps on a unified-memory device, where a step of several tokens reads each
/// weight once, which is most of a one-token step there. Measured up to 8 tokens on a DGX
/// Spark on the exact sweeps (Qwen3.8-27B UD-Q4_K_M with its DSpark draft, `--spec-draft-fixed
/// --draft-tokens 1..7`, the median verification of 120 tokens with the mean of what a round
/// rewinds: 77.7, 80.1, 82.7, 84.8, 86.5, 88.2 and 90.6 ms against 72.5 for a plain step;
/// docs/performance.md), extended at 0.03 a token beyond. (On the prompt's GEMMs, which
/// those steps took before: 100 to 111 ms against 88.4, 1.13 to 1.26.)
const CUDA_FAST: [f64; 16] = [
    1.0, 1.07, 1.1, 1.14, 1.17, 1.19, 1.22, 1.25, 1.28, 1.31, 1.34, 1.37, 1.4, 1.43, 1.46, 1.49,
];
/// The CPU's batch-invariant decode kernels (8 threads, Q4_K_M and Q8_0 as above).
const CPU: [f64; 16] = [
    1.0, 1.05, 1.35, 1.53, 1.88, 2.06, 2.41, 2.57, 2.87, 3.17, 3.47, 3.77, 4.07, 4.37, 4.67, 4.97,
];

/// The prior shape of verification costs by token count ([`VerifyBackend`]'s table).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct CostPrior {
    pub backend: VerifyBackend,
}

impl Default for CostPrior {
    /// The prior of the active backend with fast verification (the default).
    fn default() -> Self {
        Self::detect(true)
    }
}

impl CostPrior {
    pub fn new(backend: VerifyBackend) -> Self {
        Self { backend }
    }

    /// [`VerifyBackend::detect`]'s prior.
    pub fn detect(fast: bool) -> Self {
        Self::new(VerifyBackend::detect(fast))
    }

    fn table(&self) -> &'static [f64; 16] {
        match self.backend {
            VerifyBackend::MetalExact => &METAL_EXACT,
            VerifyBackend::MetalFast => &METAL_FAST,
            VerifyBackend::Cuda => &CUDA,
            VerifyBackend::CudaFast => &CUDA_FAST,
            VerifyBackend::Cpu => &CPU,
        }
    }

    /// A pass of `t` tokens (at least 1) as a multiple of a one-token step; beyond the table,
    /// its last step per token.
    pub fn ratio(&self, t: usize) -> f64 {
        let r = self.table();
        let t = t.max(1);
        if t <= r.len() {
            return r[t - 1];
        }
        let n = r.len();
        r[n - 1] + (r[n - 1] - r[n - 2]) * (t - n) as f64
    }

    /// The time of verifying `k` drafts (a pass of `k + 1` tokens) from measured times
    /// `measured[j] = (moving average, count)` of `j` drafts: the measurement, else between the
    /// nearest measured lengths in the prior's shape, else the nearest one scaled by the prior.
    /// None when nothing is measured.
    pub fn verify_time(&self, measured: &[(f64, usize)], k: usize) -> Option<f64> {
        if let Some(&(t, n)) = measured.get(k)
            && n > 0
        {
            return Some(t);
        }
        let mut lo = None;
        let mut hi = None;
        for (j, e) in measured.iter().enumerate().filter(|e| e.1.1 > 0) {
            if j < k {
                lo = Some((j, e.0));
            } else if hi.is_none() {
                hi = Some((j, e.0));
            }
        }
        let r = |j: usize| self.ratio(j + 1);
        match (lo, hi) {
            (Some(a), Some(b)) => {
                let f = (r(k) - r(a.0)) / (r(b.0) - r(a.0)).max(1e-9);
                Some(a.1 + (b.1 - a.1) * f)
            }
            (Some(a), None) | (None, Some(a)) => Some(a.1 * r(k) / r(a.0)),
            (None, None) => None,
        }
    }
}

/// The recent cost of a plain one-token step, which a policy holds its draft rounds against:
/// the median of the last [`PlainCost::WINDOW`] samples (the lower of the two middle ones of
/// an even number, so that of the first two, of which one may have built a plan, the faster
/// counts).
///
/// A moving average is the wrong estimate here. A step that another process held up once (an
/// M3 Ultra beside its cluster server: one step of 97 ms among steps of 10) moved an average
/// of weight 0.2 from 10 to 28 ms, draft rounds at 14 ms a token then won against it, and
/// since a policy that drafts every round runs no plain step, nothing measured it again: 650
/// rounds to the end of the session at 84 tok/s, where plain decoding gave 106. One sample
/// does not move a median; three in a row do, which a machine that has become slower gives.
/// A policy that drafts round after round also takes a plain step every
/// [`PlainCost::EVERY`] rounds ([`PlainCost::due`]), and two more at once when that one is
/// not near the estimate ([`PlainCost::recheck`]), so that an estimate from before the
/// machine's load changed does not stay.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct PlainCost {
    last: [f64; Self::WINDOW],
    n: usize,
    /// Rounds with drafts since the last sample.
    draft_run: usize,
    /// Plain steps still to take at once ([`PlainCost::recheck`]).
    again: usize,
}

impl PlainCost {
    pub const WINDOW: usize = 5;
    /// Rounds with drafts in a row before a plain step is taken to measure it again: at a
    /// third faster than plain steps, such a step costs a drafter 0.4% of its rate.
    pub const EVERY: usize = 64;
    /// How far from the estimate a sample taken after rounds with drafts may be before more
    /// are taken at once.
    const NEAR: f64 = 1.25;

    /// Records a plain step of `secs`; the estimate after it.
    pub fn push(&mut self, secs: f64) -> f64 {
        // A sample after rounds with drafts that is not near the estimate: two more at once,
        // which with it decide a median of five.
        let far = self.get().is_some_and(|e| secs > e * Self::NEAR || secs * Self::NEAR < e);
        self.again = if self.draft_run > 0 && self.n >= 2 && far {
            Self::WINDOW / 2
        } else {
            self.again.saturating_sub(1)
        };
        self.draft_run = 0;
        self.last[self.n % Self::WINDOW] = secs;
        self.n += 1;
        self.get().unwrap_or(secs)
    }

    /// Records a round with drafts.
    pub fn drafted(&mut self) {
        self.draft_run += 1;
    }

    /// The estimate; None before the first sample.
    pub fn get(&self) -> Option<f64> {
        let m = self.n.min(Self::WINDOW);
        let mut v = self.last;
        v[..m].sort_by(f64::total_cmp);
        (m > 0).then(|| v[(m - 1) / 2])
    }

    /// Samples so far.
    pub fn samples(&self) -> usize {
        self.n
    }

    /// Whether a policy that would draft takes a plain step instead: every
    /// [`PlainCost::EVERY`] rounds with drafts in a row.
    pub fn due(&self) -> bool {
        self.draft_run >= Self::EVERY
    }

    /// Whether the next round is a plain step whatever the rates say: the sample taken after
    /// rounds with drafts was not near the estimate.
    pub fn recheck(&self) -> bool {
        self.again > 0
    }
}

/// A decayed acceptance count per draft position: `(accepted, verified)` of the drafts at each
/// position that were verified after the ones before them were accepted.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct SlotRates {
    pub slots: Vec<(f64, f64)>,
}

impl SlotRates {
    /// Records a round that verified `verified` drafts and accepted the first `accepted`.
    pub fn record(&mut self, verified: usize, accepted: usize, decay: f64) {
        if self.slots.len() < verified {
            self.slots.resize(verified, (0.0, 0.0));
        }
        for (j, s) in self.slots.iter_mut().enumerate() {
            s.0 *= decay;
            s.1 *= decay;
            if j < verified.min(accepted + 1) {
                s.0 += f64::from(u8::from(j < accepted));
                s.1 += 1.0;
            }
        }
    }

    /// Verified drafts recorded at the first position (decayed).
    pub fn weight(&self) -> f64 {
        self.slots.first().map_or(0.0, |s| s.1)
    }

    /// Expected tokens a round with `k` drafts commits (the target's own token included): each
    /// position's rate given the ones before it were accepted, with one pseudo-count at the
    /// previous position's rate (`first` before the first), so that a position rarely reached
    /// keeps a rate near the one before it.
    pub fn expected(&self, k: usize, first: f64) -> f64 {
        let (mut e, mut p, mut rate) = (1.0, 1.0, first);
        for j in 0..k {
            let (a, n) = self.slots.get(j).copied().unwrap_or((0.0, 0.0));
            rate = (a + rate) / (n + 1.0);
            p *= rate;
            e += p;
        }
        e
    }
}

/// The draft length policy of a drafter that drafts token after token (the Gemma 4 assistant,
/// whose `k` drafts cost `k` steps): each round, the length (0 = a plain step) with the most
/// expected tokens per second, from the measured cost of a draft step and of verifying each
/// length ([`CostPrior::verify_time`]) and the running acceptance rate of each draft position.
/// While plain steps win it drafts again now and then, as rarely as keeps the time spent on
/// such probes within [`ChainPolicy::PROBE_BUDGET`] of the plain steps' time; while drafting,
/// one round in 8 drafts one more than the best length, so that the next length's cost and
/// acceptance stay measured.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ChainPolicy {
    pub prior: CostPrior,
    /// Moving average of verifying (and committing) `k` drafts, with the number of samples.
    pub verify: Vec<(f64, usize)>,
    /// Moving average of one draft step.
    pub step: (f64, usize),
    pub rates: SlotRates,
    /// Plain rounds since the last round with drafts.
    pub plain_run: usize,
    /// Rounds with drafts so far.
    pub rounds: usize,
}

impl ChainPolicy {
    const DECAY: f64 = 0.8;
    /// Decay of the per-position acceptance counts per round with drafts (a window of about 30
    /// rounds).
    const RATE_DECAY: f64 = 0.97;
    /// Share of the plain steps' time the probes of a drafter that loses may cost.
    pub const PROBE_BUDGET: f64 = 0.02;
    /// Acceptance assumed at the first position before any is measured.
    const FIRST: f64 = 0.6;

    pub fn new(prior: CostPrior) -> Self {
        Self {
            prior,
            verify: Vec::new(),
            step: (0.0, 0),
            rates: SlotRates::default(),
            plain_run: 0,
            rounds: 0,
        }
    }

    /// A moving average whose second sample replaces the first (which may include compiling a
    /// GPU plan or warming caches).
    pub fn ema(e: &mut (f64, usize), v: f64) {
        *e = (if e.1 < 2 { v } else { Self::DECAY * e.0 + (1.0 - Self::DECAY) * v }, e.1 + 1);
    }

    /// Records a round: `k` drafts (taking `draft_secs` in all), `accepted` of them, verified in
    /// `verify_secs`.
    pub fn record(&mut self, k: usize, accepted: usize, draft_secs: f64, verify_secs: f64) {
        if self.verify.len() <= k {
            self.verify.resize(k + 1, (0.0, 0));
        }
        Self::ema(&mut self.verify[k], verify_secs);
        if k == 0 {
            self.plain_run += 1;
            return;
        }
        Self::ema(&mut self.step, draft_secs / k as f64);
        self.rates.record(k, accepted, Self::RATE_DECAY);
        self.plain_run = 0;
        self.rounds += 1;
    }

    /// Expected tokens per second of a round with `k` drafts (None: not measured enough).
    fn rate(&self, k: usize) -> Option<f64> {
        let v = self.prior.verify_time(&self.verify, k)?;
        let d = if k > 0 { self.step.0 * k as f64 } else { 0.0 };
        Some(self.rates.expected(k, Self::FIRST) / (d + v).max(1e-9))
    }

    /// The next round's number of drafts, 0 to `k_max`: `k_start` until a round with drafts
    /// and a plain step have been measured twice each.
    pub fn choose(&self, k_max: usize, k_start: usize) -> usize {
        if k_max == 0 {
            return 0;
        }
        if self.step.1 < 2 {
            return k_start.clamp(1, k_max);
        }
        if self.verify.first().is_none_or(|e| e.1 < 2) {
            return 0;
        }
        let mut best = (0, 0.0);
        for k in 0..=k_max {
            let Some(r) = self.rate(k) else { return k_start.clamp(1, k_max) };
            if r > best.1 {
                best = (k, r);
            }
        }
        if best.0 > 0 {
            return if self.rounds % 8 == 7 { (best.0 + 1).min(k_max) } else { best.0 };
        }
        // Plain steps win: probe with the length that loses least, once the plain steps since
        // the last probe have earned its expected loss.
        let plain = self.verify[0].0;
        let (mut k_probe, mut loss) = (1, f64::INFINITY);
        for k in 1..=k_max {
            let v = self.prior.verify_time(&self.verify, k).unwrap_or(plain);
            let l = self.step.0 * k as f64 + v - self.rates.expected(k, Self::FIRST) * plain;
            if l < loss {
                (k_probe, loss) = (k, l);
            }
        }
        if probe_due(self.plain_run, loss, plain, self.rounds) {
            k_probe
        } else {
            0
        }
    }
}

/// Whether `plain_run` plain steps of `plain` seconds have earned a probe expected to lose
/// `loss` seconds against plain steps, at [`ChainPolicy::PROBE_BUDGET`] (at least every 4 and at
/// most every 256 steps), when the loss was estimated from `samples` rounds with drafts: at most
/// every `4 * samples` steps, since a loss measured on a few rounds (the first of which may also
/// compile a GPU plan) is no reason to stop looking.
pub fn probe_due(plain_run: usize, loss: f64, plain: f64, samples: usize) -> bool {
    probe_due_every(plain_run, loss, plain, samples, 4)
}

/// [`probe_due`] with at most every `per_sample * samples` steps (at least every `per_sample`)
/// instead of 4: a drafter whose probes cost a whole draft pass explores less eagerly.
pub fn probe_due_every(plain_run: usize, loss: f64, plain: f64, samples: usize, per_sample: usize) -> bool {
    let every = (loss.max(0.0) / (ChainPolicy::PROBE_BUDGET * plain).max(1e-12)).ceil();
    let most = (per_sample * samples).clamp(per_sample, 256) as f64;
    plain_run as f64 >= every.clamp(4.0, most.max(4.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_time_follows_the_prior_between_and_beyond_measurements() {
        let p = CostPrior::new(VerifyBackend::MetalExact);
        let mut m = vec![(0.0, 0); 8];
        assert_eq!(p.verify_time(&m, 3), None);
        m[0] = (10.0, 3);
        // One plain step measured: every length from the prior.
        assert!((p.verify_time(&m, 3).unwrap() - 10.0 * p.ratio(4)).abs() < 1e-9);
        m[7] = (40.0, 2);
        let v3 = p.verify_time(&m, 3).unwrap();
        assert!(v3 > 10.0 && v3 < 40.0);
        // Measured lengths are returned as they are; beyond the last one, scaled.
        assert_eq!(p.verify_time(&m, 7), Some(40.0));
        let v9 = p.verify_time(&m[..8], 9).unwrap();
        assert!((v9 - 40.0 * p.ratio(10) / p.ratio(8)).abs() < 1e-9);
    }

    #[test]
    fn a_plain_step_held_up_once_does_not_move_its_cost() {
        let mut p = PlainCost::default();
        assert_eq!(p.get(), None);
        // The first of two built a plan: the faster one counts.
        assert_eq!(p.push(0.030), 0.030);
        assert_eq!(p.push(0.010), 0.010);
        for _ in 0..6 {
            p.push(0.010);
        }
        // One step held up, then two: the estimate stays; a third moves it.
        assert_eq!(p.push(0.097), 0.010);
        assert_eq!(p.push(0.010), 0.010);
        assert_eq!(p.push(0.050), 0.010);
        assert_eq!(p.push(0.050), 0.050);
        // After rounds with drafts a plain step is due, and one that is not near the estimate
        // asks for two more at once.
        for _ in 0..5 {
            p.push(0.010);
        }
        assert!(!p.due() && !p.recheck());
        for _ in 0..PlainCost::EVERY {
            assert!(!p.due());
            p.drafted();
        }
        assert!(p.due());
        assert_eq!(p.push(0.0105), 0.010);
        assert!(!p.due() && !p.recheck());
        p.drafted();
        assert_eq!(p.push(0.020), 0.010);
        assert!(p.recheck());
        assert_eq!(p.push(0.020), 0.0105);
        assert!(p.recheck());
        assert_eq!(p.push(0.020), 0.020);
        assert!(!p.recheck());
    }

    #[test]
    fn chain_policy_drafts_when_accepted_and_probes_rarely_when_not() {
        let mut c = ChainPolicy::new(CostPrior::new(VerifyBackend::MetalFast));
        // Cheap drafts, nearly always accepted: drafts.
        for _ in 0..10 {
            c.record(3, 3, 0.003, 0.012);
            c.record(0, 0, 0.0, 0.010);
        }
        assert!(c.choose(6, 3) >= 3);
        // Drafts always rejected: plain steps, with probes at most at the budget.
        let mut c = ChainPolicy::new(CostPrior::new(VerifyBackend::MetalFast));
        for _ in 0..40 {
            c.record(2, 0, 0.004, 0.013);
        }
        for _ in 0..3 {
            c.record(0, 0, 0.0, 0.010);
        }
        let mut probes = 0;
        for _ in 0..400 {
            let k = c.choose(6, 3);
            if k > 0 {
                probes += 1;
                c.record(k, 0, 0.002 * k as f64, 0.013);
            } else {
                c.record(0, 0, 0.0, 0.010);
            }
        }
        assert!(probes > 0 && probes < 20, "{probes} probes");
    }
}
