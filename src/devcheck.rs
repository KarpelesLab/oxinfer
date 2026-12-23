//! The device against the host: the same few tokens run through a loaded model on the GPU and
//! on the CPU, and their next-token logits compared.
//!
//! A GPU backend computes with other kernels than the CPU (and, on Metal, with other kernels by
//! class of GPU and version of macOS), so a device this project never ran on, a driver fault or
//! a file whose layout only one of the two paths reads right shows as text that is fluent on one
//! and token salad on the other. Nothing else tells: both produce logits. The check takes the
//! CPU's result as the reference (it is the path every format is verified on) and asks how far
//! the device's distribution is from it, in nats (the Kullback-Leibler divergence of the
//! device's next-token distribution from the CPU's).
//!
//! Rounding alone (half-precision matrix units, another summation order, the quantized formats'
//! own kernels) stayed below 0.01 nats on the eight models measured on an M3 Ultra and on the
//! decode steps of the models measured on CUDA (docs/platforms.md, "The device self-check"); a
//! device that computes something else is off by nats. [`TOLERANCE_NATS`] sits between the
//! two.
//!
//! Two things that figure alone gets wrong, each with its remedy. A flat distribution: two
//! sets of logits that have nothing to do with each other are a fraction of a nat apart when
//! both are flat, so the comparison is made a second time with the logits brought to one
//! spread ([`REFERENCE_SPREAD`], [`Diff::scaled`]). The CPU's own rounding: on quantized
//! weights its decode kernels round the activations to one int8 plane, which on some models
//! is more than the tolerance by itself, so a position that differs is compared with the
//! CPU's exact products before the device is blamed (`exactly`).
//!
//! Two users: a model's load ([`crate::engine::Engine::load`]; on Metal a short prompt and two
//! decode steps, on CUDA one to three decode steps, [`load_steps`]; for a family without a
//! decode plan one prompt pass of 16 to 128 tokens, and two one-token steps where the device
//! takes products of those too: a fraction of a second),
//! which takes the device out of use for the process
//! when they disagree ([`crate::gpu::distrust`]), and `oxinfer doctor`, which runs every kind of
//! pass (a short pass, one-token steps, a prefill chunk) and prints where they first differ.
//!
//! A comparison is of what the device ran. Where the backend counts its work
//! (`device_work`) and the device ran none of the check's passes, nothing is compared (the
//! CPU against itself would read as a sound device) and the load says so. A model whose
//! steps and short passes are the host's (a family without a decode plan on the device:
//! [`TextLm::products_checked`]; on Metal any model found so) is given a prompt long enough
//! for the device to take its matrix products instead, and that pass is the one compared
//! (`products`), with the model's steps after it where the device ran products of them.

use crate::generate::TextLm;

/// Above this divergence (nats) the device is taken to compute something else than the CPU.
/// Rounding measured on an M3 Ultra: at most 0.0074 (Qwen4-35B-A3B Q4_K_M after a 96-token
/// chat prompt; 0.0033 and less on this check's prompt over eight models); passes that return
/// other values: 12 to 14 on Qwen4-35B-A3B.
pub const TOLERANCE_NATS: f64 = 0.25;

/// The spread (standard deviation over the vocabulary) that a flat set of logits is brought to
/// for the check's second criterion ([`Diff::scaled`]).
///
/// [`TOLERANCE_NATS`] alone is blind on a flat distribution: two sets of logits that have
/// nothing to do with each other are about their variance apart in nats, so from a spread of
/// half a logit down any device passes. The tiny Qwen3.5 and Qwen4 of the tests (spreads of
/// 0.23 to 0.32) are 0.37 to 0.67 nats from a device whose passes return other values, and
/// the same kind of model with its output projection a hundred times smaller 0.007: kept.
/// (It happened: a GPU that ran Qwen3.5's delta rule on more threads than it takes gave the
/// tiny model logits 0.85 to 1.3 from the CPU's at 0.04 to 0.07 nats, docs/platforms.md.)
/// So the comparison is made a second time with both sets of logits multiplied by the one
/// factor that brings the CPU's to this spread, where they are flatter than it: at a spread
/// of 1, unrelated logits are 0.9 to 1.0 nats apart, a device that returns the same value
/// for every token 0.5, the injected fault 7 and more, whatever the model's own spread was;
/// rounding that moves each logit by a seventh of the spread 0.01. A model whose logits are
/// at least this spread apart is compared as it is, once: the second criterion is then the
/// first, and what was measured of sound devices with it stands.
pub const REFERENCE_SPREAD: f64 = 1.0;

/// Below this spread, as a fraction of 1 or of the largest logit's size if that is more, a
/// set of logits is not brought to [`REFERENCE_SPREAD`]: its logits are one value up to
/// rounding (a model that says nothing), and scaling that rounding up would compare noise.
pub const SPREAD_FLOOR: f64 = 1e-3;

/// How far the device's logits may be from the CPU's exact ones, as a fraction of the CPU's
/// spread ([`Diff::logits`]), in a pass whose reference is the CPU's exact products
/// ([`Diff::exact`]): the third criterion.
///
/// The two others read the next-token distribution, and a model may have one that the
/// device's share of the pass does not move. The sharp tiny Gemma of the tests gives the
/// token it was fed 9 logits more than any other through its residual stream and tied
/// embeddings, whatever its layers add: streamed, with every product of its prompt pass
/// wrong on the device, its other logits are up to 7 from the CPU's and its distribution
/// 0.00004 nats from it, by either criterion. The products are used (the logits move by
/// 0.4 to 0.6 of their spread) and the fault reaches them; nothing a distribution shows.
/// So where the reference is exact (a prompt pass compared by its products: float32
/// products on the device, the host's exact ones on the CPU, 0.00000 nats and under a
/// thousandth of the spread between two sound computations on every model measured,
/// docs/platforms.md) the logits themselves are held to this. Unrelated logits are 1.4
/// spreads apart. It is not applied to a pass compared with the CPU as a reply computes:
/// rounding there moves the logits of tokens of no weight by more than it moves the
/// distribution.
pub const LOGITS_TOLERANCE: f64 = 0.1;

/// The criterion a comparison failed ([`Diff::failed`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failed {
    /// A value of the device's that is not a number.
    NotANumber,
    /// The next-token distributions as they are: more than [`TOLERANCE_NATS`] apart.
    Distribution,
    /// The same with the logits brought to [`REFERENCE_SPREAD`]: more than
    /// [`TOLERANCE_NATS`] apart there, on a distribution too flat for the first criterion to
    /// tell.
    Flat,
    /// The logits themselves, in a pass compared with the CPU's exact products: more than
    /// [`LOGITS_TOLERANCE`] of their spread from the CPU's, on a distribution that the
    /// device's share of the pass does not move.
    Logits,
}

impl Failed {
    /// In a few words: what differs.
    pub fn what(self) -> &'static str {
        match self {
            Failed::NotANumber => "a value that is not a number",
            Failed::Distribution => "the next-token distribution",
            Failed::Flat => "the logits brought to a spread of 1 (a distribution too flat for its divergence to tell)",
            Failed::Logits => {
                "the logits themselves, against the CPU's exact products (a distribution that does not move with what the device computed)"
            }
        }
    }
}

/// How the device's logits of one position compare with the CPU's.
#[derive(Clone, Debug, PartialEq)]
pub struct Diff {
    /// What ran before these logits: `"prompt"` (the pass of the prompt's tokens) or `"step"`
    /// (a one-token decode step).
    pub pass: &'static str,
    /// Position of the token whose logits these are.
    pub pos: usize,
    /// The likeliest next token on the device and on the CPU.
    pub top: (u32, u32),
    /// Kullback-Leibler divergence of the device's distribution from the CPU's, nats (infinite
    /// when either side has a value that is not a number).
    pub kl: f64,
    /// Largest difference between two logits.
    pub max_abs: f32,
    /// The divergence again, with both sets of logits multiplied by the factor that brings
    /// the CPU's to a spread of [`REFERENCE_SPREAD`] where they are flatter than that (the
    /// second criterion: it does not shrink with a flat distribution); `kl` itself where
    /// they are not, or where they are one value up to rounding ([`SPREAD_FLOOR`]). For a
    /// chained token ([`diff_token`]): its gap times that factor.
    pub scaled: f64,
    /// The spread of the CPU's logits (their standard deviation over the vocabulary; 0 with
    /// a value that is not a number): how flat the distribution compared is.
    pub spread: f64,
    /// Whether every logit of the device is a finite number.
    pub finite: bool,
    /// How far the device's logits are from the CPU's, as a fraction of the CPU's spread:
    /// the root mean square over the vocabulary of their differences, less the mean
    /// difference (which no distribution reads). 0 where the CPU's logits are one value up
    /// to rounding ([`SPREAD_FLOOR`]), infinite with a value that is not a number.
    pub logits: f64,
    /// Whether the CPU's side was computed with its exact products and the device's with
    /// float products of the same weights (a prompt pass compared by its products, on
    /// CUDA): `logits` is then held to [`LOGITS_TOLERANCE`], the third criterion.
    pub exact: bool,
}

impl Diff {
    /// Whether the device agrees with the CPU within rounding, by both criteria.
    pub fn ok(&self) -> bool {
        self.failed().is_none()
    }

    /// The criterion by which the device differs from the CPU beyond rounding, the first of:
    /// a value that is not a number, the distributions as they are, the distributions of the
    /// logits brought to [`REFERENCE_SPREAD`] (both held to [`TOLERANCE_NATS`]). None: it
    /// agrees.
    pub fn failed(&self) -> Option<Failed> {
        if !self.finite || self.kl.is_nan() || self.scaled.is_nan() {
            Some(Failed::NotANumber)
        } else if self.kl > TOLERANCE_NATS {
            Some(Failed::Distribution)
        } else if self.scaled > TOLERANCE_NATS {
            Some(Failed::Flat)
        } else if self.exact && (self.logits.is_nan() || self.logits > LOGITS_TOLERANCE) {
            Some(Failed::Logits)
        } else {
            None
        }
    }

    /// How far the device's next-token distribution is "from the CPU's", for a message:
    /// the nats, and those of the second criterion where it is the one that failed.
    pub fn apart(&self) -> String {
        match self.failed() {
            Some(Failed::NotANumber) => "not a number".into(),
            Some(Failed::Flat) => format!(
                "{:.2} nats from the CPU's, and {:.2} with the logits brought to a spread of {REFERENCE_SPREAD} (a distribution too flat \
                 for the first figure to tell)",
                self.kl, self.scaled
            ),
            Some(Failed::Logits) => format!(
                "{:.5} nats from the CPU's, with logits {:.2} of their spread from the CPU's exact ones (a distribution that does not \
                 move with what the device computed)",
                self.kl, self.logits
            ),
            _ => format!("{:.2} nats from the CPU's", self.kl),
        }
    }

    /// This comparison as one whose reference is the CPU's exact products: held to the
    /// third criterion too ([`Diff::exact`]).
    pub fn against_exact(mut self) -> Diff {
        self.exact = true;
        self
    }
}

/// The spread of the logits `x`: their standard deviation over the vocabulary (0 for none, or
/// with a value that is not a number).
pub fn spread(x: &[f32]) -> f64 {
    if x.is_empty() || x.iter().any(|v| !v.is_finite()) {
        return 0.0;
    }
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    (x.iter().map(|&v| (v as f64 - mean) * (v as f64 - mean)).sum::<f64>() / n).sqrt()
}

/// The factor that brings the logits `cpu` to [`REFERENCE_SPREAD`]: 1 where their spread is
/// that already or more, where they are one value up to rounding ([`SPREAD_FLOOR`]) or where
/// one of them is not a number.
pub fn spread_factor(cpu: &[f32]) -> f64 {
    let spread = spread(cpu);
    let size = cpu.iter().fold(0f64, |m, &v| m.max((v as f64).abs()));
    if spread >= REFERENCE_SPREAD || spread < SPREAD_FLOOR * size.max(1.0) || !size.is_finite() {
        1.0
    } else {
        REFERENCE_SPREAD / spread
    }
}

/// The comparison of the device's logits `dev` with the CPU's `cpu` (one position).
pub fn diff(pass: &'static str, pos: usize, dev: &[f32], cpu: &[f32]) -> Diff {
    let finite = dev.iter().all(|v| v.is_finite());
    let top = |x: &[f32]| {
        x.iter()
            .enumerate()
            .fold((0u32, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i as u32, v) } else { b })
            .0
    };
    let max_abs = dev.iter().zip(cpu).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    // log-softmax of both in f64 (their logits times `f`), then sum p_cpu * (log p_cpu -
    // log p_dev).
    let comparable = finite && dev.len() == cpu.len() && cpu.iter().all(|v| v.is_finite());
    let kl_at = |f: f64| {
        let lse = |x: &[f32]| {
            let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64 * f;
            m + x.iter().map(|&v| (v as f64 * f - m).exp()).sum::<f64>().ln()
        };
        let (ld, lc) = (lse(dev), lse(cpu));
        dev.iter()
            .zip(cpu)
            .map(|(&d, &c)| {
                let lp = c as f64 * f - lc;
                lp.exp() * (lp - (d as f64 * f - ld))
            })
            .sum::<f64>()
            .max(0.0)
    };
    let (kl, scaled) = if !comparable {
        (f64::INFINITY, f64::INFINITY)
    } else {
        let kl = kl_at(1.0);
        match spread_factor(cpu) {
            f if f > 1.0 => (kl, kl_at(f)),
            _ => (kl, kl),
        }
    };
    // The logits themselves, in spreads of the CPU's.
    let spread = spread(cpu);
    let size = cpu.iter().fold(0f64, |m, &v| m.max((v as f64).abs()));
    let logits = if !comparable {
        f64::INFINITY
    } else if spread < SPREAD_FLOOR * size.max(1.0) {
        0.0
    } else {
        let n = cpu.len() as f64;
        let mean = dev.iter().zip(cpu).map(|(&d, &c)| d as f64 - c as f64).sum::<f64>() / n;
        let sq = dev
            .iter()
            .zip(cpu)
            .map(|(&d, &c)| (d as f64 - c as f64 - mean).powi(2))
            .sum::<f64>()
            / n;
        sq.sqrt() / spread
    };
    Diff {
        pass,
        pos,
        top: (top(dev), top(cpu)),
        kl,
        max_abs,
        scaled,
        spread,
        finite,
        logits,
        exact: false,
    }
}

/// The next-token logits of a fresh session after the first `ids.len() - steps` tokens, fed as
/// a prompt in chunks of `chunk`, then after each of the last `steps` tokens fed alone, as
/// generation feeds them: `steps + 1` rows. With `steps` = `ids.len()` there is no prompt
/// pass: every token is a decode step, `steps` rows. Where it runs is the caller's (the device
/// a model was loaded for; the CPU inside [`crate::gpu::on_cpu`]).
pub fn trace<M: TextLm + ?Sized>(model: &M, ids: &[u32], chunk: usize, steps: usize) -> Vec<Vec<f32>> {
    trace_on(model, ids, chunk, steps, false).0
}

/// [`trace`], and its session. `head`: a step's logits are the pass's own
/// ([`TextLm::forward`], what a reply's one-token steps call: where the device has the output
/// projection in its pass, its kernel is the one compared) rather than the host's projection
/// of the hidden state the pass gave back.
fn trace_on<M: TextLm + ?Sized>(model: &M, ids: &[u32], chunk: usize, steps: usize, head: bool) -> (Vec<Vec<f32>>, M::Sess) {
    let h = model.hidden_size();
    let steps = steps.min(ids.len());
    let (prompt, rest) = ids.split_at(ids.len() - steps);
    let mut sess = model.new_session();
    let mut out = Vec::with_capacity(steps + 1);
    if !prompt.is_empty() {
        let hs = kind("prompt", || crate::generate::prefill(model, &mut sess, prompt, chunk, &[]));
        out.push(model.logits(&hs[hs.len() - h..], 1));
    }
    for &t in rest {
        if head {
            out.push(kind("step", || model.forward(&mut sess, &[t])));
        } else {
            let hs = kind("step", || model.forward_hidden_mm(&mut sess, &[t], &[]));
            out.push(model.logits(&hs[hs.len() - h..], 1));
        }
    }
    (out, sess)
}

thread_local! {
    /// [`wrong_in`].
    static WRONG_IN: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

/// Tests: from now on this thread's comparisons run on a device whose passes of one kind
/// alone (`prompt`, `step`, `chain`, `rows`, `prefill`) return other values
/// ([`crate::gpu::inject_wrong`] while they run, and not otherwise), so that a test can tell
/// that the check catches a fault of that kind by its own rows. None: as the device is.
#[doc(hidden)]
pub fn wrong_in(kind: Option<&'static str>) {
    WRONG_IN.with(|w| w.set(kind));
}

/// `f`, the passes of `kind` of a comparison ([`wrong_in`]).
fn kind<R>(kind: &'static str, f: impl FnOnce() -> R) -> R {
    if WRONG_IN.with(|w| w.get()) != Some(kind) {
        return f();
    }
    crate::gpu::inject_wrong(true);
    let r = f();
    crate::gpu::inject_wrong(false);
    r
}

/// What a comparison of the device with the CPU feeds a model ([`compare_as`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    /// [`compare`]: the tokens but the last `steps` as a prompt pass, those as decode steps;
    /// on Metal the other passes of a reply after them ([`Extras::all`]).
    Passes(usize),
    /// [`compare_steps`]: every token a decode step, the device and the CPU in turn.
    Steps,
    /// Metal's check at a load: [`How::Passes`] with two steps, the other passes only while
    /// the CPU's half of them is cheap ([`Extras::load`]).
    Load,
    /// CUDA's check at a load: the first tokens (this many) as decode steps, as
    /// [`How::Steps`]. For a model that has no decode plan on a device and whose products
    /// are the check's to compare ([`TextLm::products_checked`]), with this and with
    /// [`How::Load`]: a prompt pass of all the tokens, again and again, long enough for the
    /// device to take its products, then two one-token steps where the device takes
    /// products of those (`products`).
    LoadSteps(usize),
}

/// [`compare`], [`compare_steps`] or a load's comparison, as `how` says.
pub fn compare_as<M: TextLm + ?Sized>(model: &M, ids: &[u32], chunk: usize, how: How) -> Vec<Diff> {
    match how {
        How::Passes(steps) => compare(model, ids, chunk, steps),
        How::Steps => compare_steps(model, ids, STEPS_BUDGET),
        // (A model that says its short passes are the host's on any device: straight to
        // the prompt pass the device takes products of, without a pass that would find out.)
        How::Load | How::LoadSteps(_) if by_products(model) => {
            TOOK.with(|t| t.borrow_mut().clear());
            let counted = std::cell::Cell::new(crate::gpu::metal_passes());
            products(model, ids, chunk, Extras::load(), &|what, dev, cpu| {
                let n = crate::gpu::metal_passes();
                TOOK.with(|t| t.borrow_mut().push((what, dev, cpu, n - counted.replace(n))));
            })
        }
        How::Load => compare_with(model, ids, chunk, 2, Extras::load()),
        How::LoadSteps(n) => compare_steps(model, &ids[..n.clamp(1, ids.len())], STEPS_BUDGET),
    }
}

thread_local! {
    /// Whether this thread's comparisons are of a checkpoint streamed from storage on CUDA
    /// (the check its last [`room_at_load`] let through; a report's model, [`report`]).
    ///
    /// Such a checkpoint has no decode plan on CUDA, whatever its family: its steps are the
    /// host's, and the device takes the matrix products of its prompt passes from 32 tokens
    /// on. It is therefore compared as the families without a decode plan are
    /// (`by_products`): by a prompt pass long enough for those products. Until December
    /// 2026 `OXINFER_GPU_CHECK_STREAMED=1` compared nothing of a streamed Qwen, Llama,
    /// Gemma or MiniCPM, while a device that computes something else turned such a model's
    /// reply to a prompt of 200 tokens into punctuation; and `oxinfer doctor` went on
    /// saying of one that the device ran none of its passes and that the model computed on
    /// the CPU, with the injected fault as without it, exit code 0.
    static STREAMED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// How long [`compare_steps`] goes on to another token after its first: a load's check is at
/// least one decode step on each side, and more of them (up to the tokens it was given) only
/// while they are cheap. A 27B dense model's step on a DGX Spark's CPU takes 0.15 s, a 1B
/// model's a few milliseconds.
pub const STEPS_BUDGET: std::time::Duration = std::time::Duration::from_millis(150);

/// `ids` fed to a fresh session one token at a time, as generation feeds them, on the device
/// and on the CPU in turn, and each token's next-token logits compared: decode steps only, no
/// prompt pass. It stops at the first token that differs beyond rounding, and after the first
/// token once `budget` has passed since the device's first step returned (what that step
/// took is mostly the first use of the model on the device, which the first request would
/// have paid). Empty, with nothing run on the CPU, when the device did not run the first
/// step, where the backend can tell (`device_work`).
pub fn compare_steps<M: TextLm + ?Sized>(model: &M, ids: &[u32], budget: std::time::Duration) -> Vec<Diff> {
    let h = model.hidden_size();
    let ran = device_work();
    let mut dev = model.new_session();
    let mut cpu = None;
    // (A second session of the CPU's, on its exact products: from the first position that
    // differs on.)
    let mut exact: Option<M::Sess> = None;
    BY_EXACT.with(|b| b.set((0, 0.0)));
    let mut out = Vec::with_capacity(ids.len());
    let mut since = None;
    for (i, &t) in ids.iter().enumerate() {
        let hs = model.forward_hidden_mm(&mut dev, &[t], &[]);
        let d = model.logits(&hs[hs.len() - h..], 1);
        if i == 0 && ran.is_some() && device_work() == ran {
            // The host computed it (no room on the device now, no plan for this model).
            return out;
        }
        let since = *since.get_or_insert_with(std::time::Instant::now);
        let c = crate::gpu::on_cpu_alike(|| {
            let sess = cpu.get_or_insert_with(|| model.new_session());
            let hs = model.forward_hidden_mm(sess, &[t], &[]);
            model.logits(&hs[hs.len() - h..], 1)
        });
        out.push(diff("step", i, &d, &c));
        if !out[i].ok() || exact.is_some() {
            // Against the CPU's exact products before the device is blamed ([`exactly`]).
            let e = exactly(|| {
                crate::gpu::on_cpu_alike(|| {
                    let fed = exact.is_some();
                    let sess = exact.get_or_insert_with(|| model.new_session());
                    let mut hs = Vec::new();
                    for &t in if fed { &ids[i..=i] } else { &ids[..=i] } {
                        hs = model.forward_hidden_mm(sess, &[t], &[]);
                    }
                    model.logits(&hs[hs.len() - h..], 1)
                })
            });
            let row = diff("step", i, &d, &e);
            if row.ok() && !out[i].ok() {
                note_exact(out[i].kl.max(out[i].scaled));
                out[i] = row;
            }
        }
        if !out[i].ok() || since.elapsed() > budget {
            break;
        }
    }
    out
}

/// `f` with the calling thread's CPU kernels on their exact products: the activations of
/// the decode kernels' int8 products in [`crate::quant::MAX_PLANES`] planes (a float's
/// bits) and a prompt pass's products exact ([`crate::kernels::exact_prefill_here`]).
///
/// The second reference of a comparison. The first is the CPU as a reply computes: on
/// quantized weights its decode kernels round each activation to one int8 plane, which a
/// device's float products of the same weights do not, and on some models that rounding
/// alone is more than the tolerance. CellGemma E4B as `--quant q8` on a DGX Spark, one
/// step after `<bos>` and one more token: the CPU's default step is 0.50 nats from the
/// CUDA device's (`q4`: 0.31), its exact one 0.00000, and the sound device was taken out of
/// use at every load. A position that fails against the first reference is therefore
/// compared with this one, and the device is blamed when it is beyond the tolerance of
/// both: a device that computes something else is nats from either (the injected fault: 29
/// and 34 on that model).
fn exactly<R>(f: impl FnOnce() -> R) -> R {
    let _planes = crate::quant::act_planes_scope(crate::quant::ActPlanes::all(crate::quant::MAX_PLANES));
    crate::kernels::exact_prefill_here(f)
}

thread_local! {
    /// Positions of this thread's last comparison that agreed with the CPU's exact products
    /// and not with its default ones ([`exactly`]), and the largest divergence the default
    /// ones gave there.
    static BY_EXACT: std::cell::Cell<(usize, f64)> = const { std::cell::Cell::new((0, 0.0)) };
}

fn note_exact(was: f64) {
    BY_EXACT.with(|b| b.set((b.get().0 + 1, b.get().1.max(was))));
}

/// Tests and reports: how many positions of this thread's last comparison were within the
/// tolerance of the CPU's exact products and beyond it of the CPU's default ones (its own
/// one-plane rounding of the activations, which is not the device's fault), and the largest
/// divergence the default ones gave there.
#[doc(hidden)]
pub fn last_by_exact() -> (usize, f64) {
    BY_EXACT.with(|b| b.get())
}

/// The passes of a reply that [`compare`] adds, on Metal, to a prompt pass and one-token
/// steps: the other ways a request's tokens are computed there, each on kernels of its own.
///
/// - `chain`: two decode passes chained on the device, which chooses their tokens itself
///   ([`TextLm::decode_greedy`]: how a reply decodes when its request is alone on the
///   model). Each token is compared with the CPU's logits of that position ([`diff_token`]).
/// - `rows`: one step of two sessions at once ([`TextLm::forward_batch`]: how requests that
///   decode together step), at two positions, each row against the CPU's one-token step.
/// - `prefill`: a prompt pass of this many tokens (0: none), long enough for the kernels of
///   long prompts, which a short prompt and decode steps do not run.
///
/// `budget`: they are left out when the CPU's half of the prompt pass and its steps took
/// longer than this (its half of them costs about as much again; None: always run).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Extras {
    pub chain: bool,
    pub rows: bool,
    pub prefill: usize,
    pub budget: Option<std::time::Duration>,
}

impl Extras {
    /// None of them.
    pub fn none() -> Self {
        Extras {
            chain: false,
            rows: false,
            prefill: 0,
            budget: None,
        }
    }

    /// `oxinfer doctor`'s: the chain and the rows, whatever they cost (its long prompt is the
    /// prefill pass).
    pub fn all() -> Self {
        Extras {
            chain: true,
            rows: true,
            prefill: 0,
            budget: None,
        }
    }

    /// A load's: the chain and the rows, within [`EXTRAS_BUDGET`], and no prefill pass (what
    /// one costs is under [`PREFILL_TOKENS`]). `OXINFER_GPU_CHECK_EXTRAS=0` leaves them out,
    /// `1` runs them whatever they cost; `OXINFER_GPU_CHECK_PREFILL=N` adds a prefill pass of
    /// N tokens.
    pub fn load() -> Self {
        static ENV: std::sync::OnceLock<(Option<bool>, Option<usize>)> = std::sync::OnceLock::new();
        let (on, prefill) = *ENV.get_or_init(|| {
            (
                std::env::var("OXINFER_GPU_CHECK_EXTRAS").ok().map(|v| v != "0"),
                std::env::var("OXINFER_GPU_CHECK_PREFILL").ok().and_then(|v| v.parse().ok()),
            )
        });
        if on == Some(false) {
            return Extras::none();
        }
        Extras {
            chain: true,
            rows: true,
            prefill: prefill.unwrap_or(0),
            budget: if on == Some(true) { None } else { Some(EXTRAS_BUDGET) },
        }
    }
}

/// Tokens of the prompt pass `OXINFER_GPU_CHECK_PREFILL=N` is worth asking for
/// ([`Extras::prefill`]): past the length from which every family's prompt passes run on its
/// prompt kernels on Metal (Inkling-2: more than 16 tokens; Qwen4: 32; the decode plans of
/// the others run a prompt of any length on their prefill plan). A load does not run one by
/// default: measured on an M3 Ultra, a pass of 64 tokens on the device and on the CPU adds
/// 0.33 s to the load of Qwen3-8B Q4_K_M, 0.40 s to CellGemma E4B's and 0.97 s to
/// Inkling-2-Mini AD-Q4_K's (32 tokens: 0.21, 0.25 and 0.66 s; 128: 0.57, 0.69 and 1.39 s),
/// nearly all of it the CPU's half, against 0.26 to 0.48 s for the whole check without it.
/// `oxinfer doctor` runs a prompt of 600 tokens.
pub const PREFILL_TOKENS: usize = 64;

/// See [`Extras::budget`]: the chain's and the rows' CPU half is four decode steps.
pub const EXTRAS_BUDGET: std::time::Duration = std::time::Duration::from_millis(500);

/// How a token the device chose (a chained pass's) compares with the logits `cpu` of its
/// position (a one-token step's from the same state): the divergence is how much lower the
/// step has the chain's token than its own likeliest, in nats (0 when they are the same;
/// two tokens within rounding of each other are a fraction of the tolerance apart, a token
/// from other logits many nats).
pub fn diff_token(pass: &'static str, pos: usize, tok: u32, cpu: &[f32]) -> Diff {
    let best = cpu
        .iter()
        .enumerate()
        .fold((0u32, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i as u32, v) } else { b });
    let finite = (tok as usize) < cpu.len() && cpu.iter().all(|v| v.is_finite());
    let gap = if finite {
        (best.1 - cpu[tok as usize]).max(0.0)
    } else {
        f32::INFINITY
    };
    // (The second criterion: the gap as the logits brought to the reference spread have
    // it.)
    let scaled = if finite { gap as f64 * spread_factor(cpu) } else { f64::INFINITY };
    Diff {
        pass,
        pos,
        top: (tok, best.0),
        kl: gap as f64,
        max_abs: gap,
        scaled,
        spread: spread(cpu),
        finite,
        logits: 0.0,
        exact: false,
    }
}

/// [`trace`] on the device and on the CPU, compared row by row; on Metal a step's logits are
/// the pass's own and the rows of [`Extras::all`] follow. Where the device ran none of it
/// (`device_work`): on Metal the one row of a longer prompt pass that it did run
/// (`products`), else empty.
pub fn compare<M: TextLm + ?Sized>(model: &M, ids: &[u32], chunk: usize, steps: usize) -> Vec<Diff> {
    compare_with(model, ids, chunk, steps, Extras::all())
}

thread_local! {
    /// What each kind of pass of this thread's last [`compare_with`] took on the device and
    /// on the CPU, seconds (`OXINFER_GPU_CHECK_TRACE` prints them).
    static TOOK: std::cell::RefCell<Vec<(&'static str, f64, f64, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Tests: the kinds of passes this thread's last comparison ran (`prompt and steps`, `chain`,
/// `rows`, `prefill`), each with the passes the device ran for it where the backend counts
/// them (Metal: [`crate::gpu::metal_passes`]; 0 elsewhere).
#[doc(hidden)]
pub fn last_passes() -> Vec<(&'static str, u64)> {
    TOOK.with(|t| t.borrow().iter().map(|&(what, _, _, n)| (what, n)).collect())
}

/// `f`'s result and the seconds it took.
fn timed<R>(f: impl FnOnce() -> R) -> (R, f64) {
    let t = std::time::Instant::now();
    let r = f();
    (r, t.elapsed().as_secs_f64())
}

/// [`compare`] with the extra passes `extras` (Metal only: CUDA's check is its decode
/// steps, [`load_steps`]).
pub fn compare_with<M: TextLm + ?Sized>(model: &M, ids: &[u32], chunk: usize, steps: usize, extras: Extras) -> Vec<Diff> {
    let metal = crate::gpu::active().is_some_and(|b| b.name().starts_with("metal"));
    // (What counts as the device's work: for a model whose prompt products are the check's
    // to compare, those too, which CUDA counts apart: the doctor's long prompt is then
    // compared as it ran.)
    let work = || if by_products(model) { product_work() } else { device_work() };
    let ran = work();
    BY_EXACT.with(|b| b.set((0, 0.0)));
    TOOK.with(|t| t.borrow_mut().clear());
    let counted = std::cell::Cell::new(crate::gpu::metal_passes());
    let took = |what, dev, cpu| {
        // (The CPU's half runs none on the device: what moved is the device's half.)
        let n = crate::gpu::metal_passes();
        TOOK.with(|t| t.borrow_mut().push((what, dev, cpu, n - counted.replace(n))));
    };
    // (A model compared by its products: the host's share of both halves on its exact
    // prompt products, as in `products`.)
    let exact = by_products(model);
    let trace = || {
        if exact {
            crate::kernels::exact_prefill_here(|| trace_on(model, ids, chunk, steps, metal))
        } else {
            trace_on(model, ids, chunk, steps, metal)
        }
    };
    let ((dev, mut dsess), td) = timed(trace);
    if ran.is_some() && work() == ran {
        // Nothing of it ran on the device (no room there now, no plan for this model): the
        // host computed these rows, and a second pass of it would say nothing. On Metal a
        // model without a decode plan still sends the products of its longer prompt passes
        // to the device: a prompt long enough for them is compared instead.
        drop(dsess);
        if !metal && !by_products(model) {
            return Vec::new();
        }
        return products(model, ids, chunk, extras, &took);
    }
    let ((cpu, csess), tc) = timed(|| crate::gpu::on_cpu_alike(trace));
    took("prompt and steps", td, tc);
    let cpu_took = std::time::Duration::from_secs_f64(tc);
    let first = ids.len() - (dev.len().max(1) - 1) - 1;
    // (Without a prompt pass every row is a step's.)
    let prompt = ids.len() > steps;
    let mut out: Vec<Diff> = dev
        .iter()
        .zip(&cpu)
        .enumerate()
        .map(|(i, (d, c))| diff(if i == 0 && prompt { "prompt" } else { "step" }, first + i, d, c))
        .collect();
    if out.iter().any(|d| !d.ok()) {
        // Against the CPU's exact products before the device is blamed ([`exactly`]): the
        // positions that differ from the CPU's default ones alone are the CPU's rounding.
        let (again, _) = exactly(|| crate::gpu::on_cpu_alike(|| trace_on(model, ids, chunk, steps, metal)));
        for (i, (d, e)) in dev.iter().zip(&again).enumerate() {
            let row = diff(out[i].pass, out[i].pos, d, e);
            if row.ok() && !out[i].ok() {
                note_exact(out[i].kl.max(out[i].scaled));
                out[i] = row;
            }
        }
    }
    // A load stops at the first pass that differs (the device goes out of use either way);
    // the doctor's report goes on, and says of every kind of pass whether it differs.
    let stops = extras.budget.is_some();
    let go = |out: &[Diff]| !stops || out.iter().all(Diff::ok);
    if !metal || !go(&out) || extras.budget.is_some_and(|b| cpu_took > b) || ids.len() < 2 {
        return out;
    }
    if extras.chain
        && let Some(last) = cpu.last()
    {
        // Two chained passes from the CPU's likeliest next token, against one-token steps of
        // the device from the same state (a second session through the same passes): the
        // chain chooses its tokens on the device and gives no logits to hold against the
        // CPU's, and the token the CPU finds likeliest may be another within the device's
        // rounding (Inkling-2's logits are up to 3 from the CPU's on tokens of no weight, at
        // a divergence of 0.0004 nats). The steps' kernels are the ones the rows above
        // compared with the CPU.
        let next = diff_token("chain", 0, 0, last).top.1; // (the CPU's argmax)
        let mut toks = Vec::new();
        let (kept, td) = timed(|| {
            kind("chain", || {
                model.decode_greedy(&mut dsess, next, 2, &mut |t| {
                    toks.push(t);
                    if toks.len() < 2 {
                        crate::generate::Chain::Go
                    } else {
                        crate::generate::Chain::Stop
                    }
                })
            })
        });
        if kept.is_some() {
            let t0 = std::time::Instant::now();
            let (_, mut steps_sess) = trace_on(model, ids, chunk, steps, metal);
            let mut run = next;
            for (i, &t) in toks.iter().enumerate() {
                let l = model.forward(&mut steps_sess, &[run]);
                out.push(diff_token("chain", ids.len() + i, t, &l));
                run = t;
            }
            took("chain", td + t0.elapsed().as_secs_f64(), 0.0);
        }
    }
    drop((dsess, csess));
    if extras.rows && go(&out) {
        // One step of two sessions, one at the start and one a token in.
        let before = crate::gpu::metal_passes();
        let (rows, td) = timed(|| {
            let (mut a, mut b) = (model.new_session(), model.new_session());
            model.forward(&mut b, &[ids[0]]);
            kind("rows", || model.forward_batch(&mut [&mut a, &mut b], &[ids[0], ids[1]]))
        });
        let (want, tc) = timed(|| {
            crate::gpu::on_cpu_alike(|| {
                let mut s = model.new_session();
                [model.forward(&mut s, &[ids[0]]), model.forward(&mut s, &[ids[1]])]
            })
        });
        // (Rows the host computed, where the model has no decode plan on this device, are
        // the CPU's against the CPU's: not rows of the comparison. Until December 2026 they
        // were, and read "ok" in the doctor's report whatever the device.)
        let on_device = crate::gpu::metal_passes() > before;
        took("rows", td, tc);
        if on_device {
            out.extend(rows.iter().zip(&want).enumerate().map(|(i, (d, c))| diff("rows", i, d, c)));
        }
    }
    if extras.prefill > 0 && go(&out) {
        // The sentence again and again, as one prompt.
        // (The first token once: a tokenizer's `<bos>`, where the check's ids start with it.)
        let long: Vec<u32> = ids.iter().chain(ids[1..].iter().cycle()).copied().take(extras.prefill).collect();
        let h = model.hidden_size();
        let pass = || {
            let mut s = model.new_session();
            let hs = crate::generate::prefill(model, &mut s, &long, chunk.max(long.len()), &[]);
            model.logits(&hs[hs.len() - h..], 1)
        };
        let (d, td) = timed(|| kind("prefill", pass));
        let (c, tc) = timed(|| crate::gpu::on_cpu_alike(pass));
        took("prefill", td, tc);
        out.push(diff("prefill", long.len() - 1, &d, &c));
    }
    out
}

thread_local! {
    /// What this thread's last check at a load said of itself when it compared nothing
    /// ([`unchecked`]).
    static UNCHECKED: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// Why the last check at a load on this thread ([`at_load`]) compared nothing, as its line on
/// stderr said it: left out (the checkpoint is streamed, no plain room on the device, the
/// family is not run), switched off, or run without the device taking any of its passes.
/// None when it compared the device with the CPU, or when no device is active. A load keeps
/// it ([`crate::engine::ModelInfo::device_check`]) and a server's `GET /api/web/activity`
/// gives it, so that
/// a model whose passes on the device are unchecked says so where its device is read.
pub fn unchecked() -> Option<String> {
    UNCHECKED.with(|u| u.borrow().clone())
}

thread_local! {
    /// The rows of this thread's last check at a load ([`last_rows`]).
    static LAST_ROWS: std::cell::RefCell<Vec<Diff>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Tests and measurements: the rows the last check at a load on this thread compared
/// ([`at_load`]; empty when it compared nothing or was not run).
#[doc(hidden)]
pub fn last_rows() -> Vec<Diff> {
    LAST_ROWS.with(|l| l.borrow().clone())
}

/// A check that compared nothing: said on stderr and kept for [`unchecked`].
fn say_unchecked(note: String) {
    eprintln!("[device self-check: {note}]");
    UNCHECKED.with(|u| *u.borrow_mut() = Some(note));
}

thread_local! {
    /// Whether this thread's last comparison looked for a prompt pass the device takes
    /// products of (`products`): what [`at_load`] says of one that compared nothing.
    static BY_PRODUCTS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether `model` is compared by a prompt pass long enough for the device's products and
/// nothing else: what the model says ([`TextLm::products_checked`]), a checkpoint streamed
/// from storage on CUDA whatever its family (`STREAMED`), or
/// `OXINFER_GPU_CHECK_PRODUCTS=1` / `0` for every model (to measure a family's products
/// against the CPU's before it is opted in, or to take a family back to its decode steps).
fn by_products<M: TextLm + ?Sized>(model: &M) -> bool {
    static ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    ENV.get_or_init(|| std::env::var("OXINFER_GPU_CHECK_PRODUCTS").ok().map(|v| v.trim() != "0"))
        .unwrap_or_else(|| model.products_checked() || STREAMED.with(|s| s.get()))
}

/// The lengths of the prompt pass a comparison tries in turn, on Metal, for a model whose
/// short prompt and decode steps the device ran none of (`products`). A backend takes a
/// pass's matrix products from a number of tokens on and from a size of product on (Metal:
/// 16 tokens, and 3e8 multiply-adds a product, so 16 tokens of a product 3072 by 3072, 64 of
/// one 1536 by 1536), which the check cannot ask of a model it knows as a [`TextLm`]: it
/// finds the length by the device's count of what it ran.
pub const PRODUCT_TOKENS: [usize; 4] = [16, 32, 64, 128];

/// How long a load goes on to a longer prompt pass in `products` while the device has run
/// none: each one is a pass on the host that compares nothing.
pub const PRODUCTS_BUDGET: std::time::Duration = std::time::Duration::from_millis(750);

/// [`PRODUCTS_BUDGET`] in milliseconds as a test set it ([`set_products_budget`]); `u64::MAX`: unset.
static PRODUCTS_BUDGET_SET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// Tests: [`PRODUCTS_BUDGET`] for the loads to come (a tiny model's passes take no time;
/// a budget of nothing is a model whose first pass on the host takes longer than it). None:
/// the constant again.
#[doc(hidden)]
pub fn set_products_budget(budget: Option<std::time::Duration>) {
    PRODUCTS_BUDGET_SET.store(
        budget.map_or(u64::MAX, |b| b.as_millis() as u64),
        std::sync::atomic::Ordering::Relaxed,
    );
}

fn products_budget() -> std::time::Duration {
    match PRODUCTS_BUDGET_SET.load(std::sync::atomic::Ordering::Relaxed) {
        u64::MAX => PRODUCTS_BUDGET,
        ms => std::time::Duration::from_millis(ms),
    }
}

/// How long the device's half of the prompt pass of `products` may take at a load for the
/// CPU's half to be run after it: the CPU's is as long or longer, and a model whose weights
/// do not fit the machine's memory reads them from storage twice for it. Above it the pass
/// is not compared and the load says so ([`at_load`]). The passes measured take the device
/// 0.08 s (Llama-3.2-1B Q4_K_M) and 0.16 to 0.38 s (Raon-1 nano) for 32 tokens on a DGX
/// Spark; Mistral 5 Nano's whole check (63 GB, 16 tokens, both halves) 0.81 to 0.85 s on an
/// M3 Ultra.
pub const PRODUCT_PASS_BUDGET: std::time::Duration = std::time::Duration::from_secs(5);

thread_local! {
    /// The longest prompt pass this thread's last comparison by products tried (`products`;
    /// 0: none): what [`at_load`] says of one that compared nothing.
    static TRIED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

thread_local! {
    /// Why this thread's last comparison by products compared nothing though the device ran
    /// its pass ([`PRODUCT_PASS_BUDGET`]): said by [`at_load`].
    static LEFT_OUT: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// What the device ran of language models so far, where the backend counts it (CUDA: the
/// passes of its decode plans, [`crate::gpu::device_passes`]; Metal: every pass and product
/// read back from the device, [`crate::gpu::metal_passes`]). None elsewhere. A comparison
/// over which it did not move compared the CPU with itself. (Passes are serialized across
/// the engines of a process, so another model's do not move it meanwhile.)
fn device_work() -> Option<u64> {
    match crate::gpu::active() {
        Some(b) if b.name().starts_with("metal") => Some(crate::gpu::metal_passes()),
        Some(_) => crate::gpu::device_passes(),
        None => None,
    }
}

/// `device_work` and the matrix products of host passes, which CUDA counts apart
/// ([`crate::gpu::device_products`]; Metal's count has them).
fn product_work() -> Option<u64> {
    Some(device_work()? + crate::gpu::device_products().unwrap_or(0))
}

/// Whether the active backend takes any product of a pass of `n` tokens, however large
/// (its floor in tokens: Metal 16, CUDA 32, or as set): a shorter pass is the host's
/// whatever the model, and running one would find nothing out.
fn floor(n: usize) -> bool {
    crate::gpu::active().is_some_and(|b| b.wants(1 << 16, 1 << 16, n))
}

/// The comparison of a model whose short prompt and decode steps stayed on the host (Metal:
/// a family without a decode plan there, Mistral 5, Mistral Large 4: the device takes the
/// matrix products of its longer prompt passes and nothing else). The check's sentence again
/// and again as one prompt pass, of each length of [`PRODUCT_TOKENS`] in turn (and of
/// [`Extras::prefill`] when it is longer) until the device runs some of it; that pass is then
/// run on the CPU and compared, one row of kind `prefill`, and after it the model's one-token
/// steps where the device takes products of those too (`step_products`: a row of kind
/// `step`; the kernels of a step are not a prompt pass's). Where the device ran the last
/// token's output projection and nothing of the layers at any length, the first such pass is
/// the one compared (the device did that much of it). At a load, a pass that took the
/// device longer than [`PRODUCT_PASS_BUDGET`] is not run again on the CPU, and the load
/// says so. Empty when the device ran none of
/// them, or when a load ([`Extras::budget`]) has spent [`PRODUCTS_BUDGET`] finding out: the
/// caller then says that nothing was compared ([`at_load`]). Until December 2026 such a
/// model's 13-token prompt was compared with itself, both times on the CPU, and the device
/// reported sound without having been used.
fn products<M: TextLm + ?Sized>(model: &M, ids: &[u32], chunk: usize, extras: Extras, took: &dyn Fn(&'static str, f64, f64)) -> Vec<Diff> {
    BY_PRODUCTS.with(|b| b.set(true));
    BY_EXACT.with(|b| b.set((0, 0.0)));
    if ids.len() < 2 {
        return Vec::new();
    }
    let h = model.hidden_size();
    let since = std::time::Instant::now();
    let lens = PRODUCT_TOKENS
        .into_iter()
        .chain((extras.prefill > PRODUCT_TOKENS[3]).then_some(extras.prefill));
    // (The first token once: a tokenizer's `<bos>`, where the check's ids start with it.)
    let sentence = |n: usize| -> Vec<u32> { ids.iter().chain(ids[1..].iter().cycle()).copied().take(n).collect() };
    // The pass's logits, and the device's count once its layers had run: the output
    // projection of the last token is a product of its own, which a device may take of a
    // pass whose layers it left to the host.
    //
    // Both halves with the host's exact prompt products
    // ([`crate::kernels::exact_prefill_here`]). A prompt pass of quantized weights rounds
    // its activations to int8 on the host by default, and a device's products of the same
    // weights take them in float32: a pass on the device, which leaves some of its matrices
    // to the host, is then that rounding away from a pass on the CPU, and a routed model
    // turns it into another choice of experts (the tiny Mistral Large 4 on CUDA: 0.26 nats
    // as `q8` and 0.05 as `q4` between two sound computations, 0.00000 with this). What is
    // compared is the device's products as a reply's prompt runs them.
    let pass = |long: &[u32]| {
        crate::kernels::exact_prefill_here(|| {
            let mut s = model.new_session();
            let hs = crate::generate::prefill(model, &mut s, long, chunk.max(long.len()), &[]);
            let layers = product_work();
            (model.logits(&hs[hs.len() - h..], 1), layers)
        })
    };
    let row = |n: usize, d: &[f32], td: f64| {
        let ((c, _), tc) = timed(|| crate::gpu::on_cpu_alike(|| pass(&sentence(n))));
        took("prefill", td, tc);
        // (Float products on the device against the host's exact ones: the logits
        // themselves are held too, [`LOGITS_TOLERANCE`]. On CUDA, where that was measured.)
        let mut row = diff("prefill", n - 1, d, &c);
        if crate::gpu::active().is_some_and(|b| b.name().starts_with("cuda")) {
            row = row.against_exact();
        }
        let mut out = vec![row];
        // (A load stops at the first pass that differs.)
        if out[0].ok() || extras.budget.is_none() {
            out.extend(step_products(model, ids, took));
        }
        out
    };
    // A pass of which the device ran the output projection alone, if no length gives more.
    let mut head: Option<(usize, Vec<f32>, f64)> = None;
    // (A streamed checkpoint's check that was asked for goes on to the longest pass
    // whatever the shorter ones took, as it compares whatever its pass takes: Inkling-2-Mini
    // UD-IQ1_S streamed sends a DGX Spark products from 128 tokens on, its pass of 32 takes
    // the host 1 s, and until December 2026 the load stopped there and said that no pass of
    // up to 128 tokens had sent the device a product.)
    let whatever = STREAMED.with(|s| s.get()) && streamed_asked();
    TRIED.with(|t| t.set(0));
    for n in lens {
        if !floor(n) {
            continue;
        }
        TRIED.with(|t| t.set(n));
        let before = product_work();
        let ((d, layers), td) = timed(|| kind("prefill", || pass(&sentence(n))));
        if extras.budget.is_some() && !streamed_asked() && td > PRODUCT_PASS_BUDGET.as_secs_f64() && product_work() != before {
            LEFT_OUT.with(|l| {
                *l.borrow_mut() = Some(format!(
                    "the prompt pass of {n} tokens took {td:.1} s on the device, and the CPU's half of the comparison would \
                     take as long or longer (`oxinfer doctor --model ...` runs it)"
                ))
            });
            return Vec::new();
        }
        if layers != before {
            return row(n, &d, td);
        }
        if head.is_none() && product_work() != before {
            head = Some((n, d, td));
        }
        if extras.budget.is_some() && !whatever && since.elapsed() >= products_budget() {
            break;
        }
    }
    match head {
        Some((n, d, td)) => row(n, &d, td),
        // (No prompt pass reached the device: its steps may still.)
        None => step_products(model, ids, took).into_iter().collect(),
    }
}

/// The decode steps of a model compared by its products (`products`), where the device takes
/// products of a one-token step too (Mistral 5 on CUDA: the trunk's matrix-vector products,
/// which are other kernels than a prompt pass's GEMMs): the check's first two tokens fed one
/// at a time to a fresh session, on the device and then on the CPU, and the logits after the
/// second compared, one row of kind `step`. None when the device ran no product of them
/// (the steps are the host's: nothing to compare).
fn step_products<M: TextLm + ?Sized>(model: &M, ids: &[u32], took: &dyn Fn(&'static str, f64, f64)) -> Option<Diff> {
    let h = model.hidden_size();
    let n = ids.len().min(2);
    let steps = || {
        let mut s = model.new_session();
        let mut l = Vec::new();
        for &t in &ids[..n] {
            let hs = model.forward_hidden_mm(&mut s, &[t], &[]);
            l = model.logits(&hs[hs.len() - h..], 1);
        }
        l
    };
    let before = product_work();
    let (d, td) = timed(|| kind("step", steps));
    if product_work() == before {
        return None;
    }
    let (c, tc) = timed(|| crate::gpu::on_cpu_alike(steps));
    took("step", td, tc);
    Some(diff("step", n - 1, &d, &c))
}

/// What a model's load does with the check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Not run.
    Off,
    /// Run; a disagreement is recorded as a warning and the device stays in use.
    Warn,
    /// Run; a disagreement takes the device out of use ([`crate::gpu::distrust`]).
    Enforce,
}

/// The mode a load on `backend` (a [`crate::gpu::Backend::name`]) runs the check in:
/// `OXINFER_GPU_CHECK` = `0` (off), `warn`, `1` (enforce) when set. Unset: enforce on Metal
/// and on CUDA (measured there on a DGX Spark and an RTX 5080, docs/platforms.md: its decode
/// steps, [`load_steps`]; its session is gone from the card when the load returns), off
/// elsewhere.
pub fn mode(backend: &str) -> Mode {
    static ENV: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    match SET.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return Mode::Off,
        2 => return Mode::Warn,
        3 => return Mode::Enforce,
        _ => {}
    }
    match ENV.get_or_init(|| std::env::var("OXINFER_GPU_CHECK").ok()).as_deref() {
        Some("0" | "off" | "false") => Mode::Off,
        Some("warn") => Mode::Warn,
        Some(_) => Mode::Enforce,
        None if backend.starts_with("metal") || backend.starts_with("cuda") => Mode::Enforce,
        None => Mode::Off,
    }
}

/// A load's check of a model on the active device: `run` gives [`compare`]'s rows for
/// [`PROMPT`]'s ids with two decode steps (None: the model cannot be checked). When they
/// disagree beyond rounding the device goes out of use for the process
/// ([`crate::gpu::distrust`]; under `OXINFER_GPU_CHECK=warn` it is only said). False: the
/// device went out of use. `what` names the model in the message. With
/// `OXINFER_GPU_CHECK_TRACE` the check's time and largest divergence are printed; a check
/// that compared nothing (the device ran none of its passes) says so without it, on CUDA and
/// on Metal.
pub fn at_load(what: &str, run: impl FnOnce() -> Option<Vec<Diff>>) -> bool {
    UNCHECKED.with(|u| u.borrow_mut().take());
    LAST_ROWS.with(|l| l.borrow_mut().clear());
    BY_EXACT.with(|b| b.set((0, 0.0)));
    // (Of the model before on this thread: `room_at_load` sets it for this one.)
    STREAMED.with(|s| s.set(false));
    let Some(b) = crate::gpu::active() else { return true };
    let mode = mode(b.name());
    if mode == Mode::Off {
        // (Kept, not printed: the one who switched it off knows.)
        UNCHECKED.with(|u| *u.borrow_mut() = Some("off (OXINFER_GPU_CHECK)".into()));
        return true;
    }
    let t = std::time::Instant::now();
    BY_PRODUCTS.with(|b| b.set(false));
    LEFT_OUT.with(|l| l.borrow_mut().take());
    let Some(diffs) = run() else { return true };
    LAST_ROWS.with(|l| l.borrow_mut().clone_from(&diffs));
    if diffs.is_empty()
        && let Some(why) = LEFT_OUT.with(|l| l.borrow_mut().take())
    {
        say_unchecked(format!("left out, {why}: this model's passes on the device are unchecked"));
        return true;
    }
    if diffs.is_empty() {
        // (As a check left out for want of room, [`room_at_load`]: said, since the model's
        // passes on the device, if it has any later, are unchecked.)
        // (The longest pass tried: a load stops at the first one that leaves it over
        // [`PRODUCTS_BUDGET`].)
        let tried = match TRIED.with(|t| t.get()) {
            0 => PRODUCT_TOKENS[3],
            n => n,
        };
        if b.name().starts_with("cuda") && BY_PRODUCTS.with(|b| b.get()) {
            say_unchecked(format!(
                "nothing compared, the device ran none of this model's passes (no decode plan for \
                 it, and a prompt pass of up to {tried} tokens sent it no product: no room on it now, matrices it has \
                 no kernel for, or products it takes of longer passes only): its passes on the device, if longer \
                 prompts have any, are unchecked (`oxinfer doctor --model ...` compares a prompt of 600 tokens)"
            ));
        } else if b.name().starts_with("cuda") {
            say_unchecked(
                "nothing compared, the device ran none of this model's steps (no decode plan for it, or no room for \
                 one now)"
                    .into(),
            );
        } else if b.name().starts_with("metal") {
            // (Until December 2026 Metal's loads said nothing here, and compared the CPU
            // with itself: `products`.)
            say_unchecked(format!(
                "nothing compared, the device ran none of this model's passes (no decode plan for \
                 it here, and a prompt pass of up to {tried} tokens sent it no product): its passes on the device, if \
                 longer prompts have any, are unchecked"
            ));
        }
        return true;
    }
    if std::env::var_os("OXINFER_GPU_CHECK_TRACE").is_some() {
        // (By kind of pass, in the order they ran: the largest divergence, as the logits are
        // and brought to the reference spread.)
        let mut kinds: Vec<(&str, usize, f64, f64)> = Vec::new();
        for d in &diffs {
            match kinds.iter_mut().find(|k| k.0 == d.pass) {
                Some(k) => (k.1, k.2, k.3) = (k.1 + 1, k.2.max(d.kl), k.3.max(d.scaled)),
                None => kinds.push((d.pass, 1, d.kl, d.scaled)),
            }
        }
        let by: Vec<String> = kinds.iter().map(|(p, n, kl, sc)| format!("{p} x{n} {kl:.5} / {sc:.5}")).collect();
        eprintln!(
            "[device self-check: {} positions in {:.3} s, at most {:.5} nats from the CPU, {:.5} at a spread of {REFERENCE_SPREAD} (the \
             logits' spread: {:.2} at least; the logits {:.5} of it apart at most) ({})]",
            diffs.len(),
            t.elapsed().as_secs_f64(),
            diffs.iter().map(|d| d.kl).fold(0.0, f64::max),
            diffs.iter().map(|d| d.scaled).fold(0.0, f64::max),
            diffs.iter().map(|d| d.spread).fold(f64::INFINITY, f64::min),
            diffs.iter().map(|d| d.logits).fold(0.0, f64::max),
            by.join(", ")
        );
        TOOK.with(|t| {
            for (what, dev, cpu, n) in t.borrow().iter() {
                eprintln!("[device self-check: {what}: {dev:.3} s on the device ({n} passes), {cpu:.3} s on the CPU]");
            }
        });
    }
    if let (n @ 1.., was) = last_by_exact()
        && diffs.iter().all(Diff::ok)
    {
        // (Said whatever the trace: the CPU's default kernels are that far from the device
        // on this model, and from their own exact products.)
        eprintln!(
            "[device self-check: {n} position{} compared with the CPU's exact products: its decode kernels' one-plane rounding \
             of the activations alone is {was:.2} nats from the device on this model]",
            if n == 1 { "" } else { "s" }
        );
    }
    let Some(bad) = diffs.iter().find(|d| !d.ok()) else { return true };
    let said = format!(
        "the {} GPU does not compute {what} as the CPU does (self-check at load: after the {} at position {} its \
         next-token distribution is {}, likeliest token {} against {})",
        b.name(),
        bad.pass,
        bad.pos,
        bad.apart(),
        bad.top.0,
        bad.top.1
    );
    if mode == Mode::Warn {
        crate::gpu::warn(format!("{said}; OXINFER_GPU_CHECK=warn: the GPU stays in use"));
        return true;
    }
    crate::gpu::distrust(format!(
        "{said}: every model of this process computes on the CPU from now on, slower; `oxinfer doctor --model ...` \
         prints a report to send (docs/platforms.md, The device self-check)"
    ));
    false
}

static SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sets the mode of the loads to come, over the environment's and the backend's default
/// (`oxinfer doctor` turns the load's check off and runs its own; tests).
pub fn set_mode(mode: Mode) {
    let v = match mode {
        Mode::Off => 1,
        Mode::Warn => 2,
        Mode::Enforce => 3,
    };
    SET.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// `oxinfer doctor`'s report on a loaded model: the machine, the GPU backend's own account of
/// the device ([`crate::gpu::Backend::diagnostics`]), the model, then the device against the
/// CPU on a short prompt with four decode steps and on a prompt long enough for the prefill
/// kernels with two, position by position, and a verdict. Nothing of the user's is in it but
/// the model's path. The second value: whether the device agreed everywhere (true on the CPU).
pub fn report(e: &crate::engine::Engine) -> anyhow::Result<(String, bool)> {
    use std::fmt::Write;
    let mut s = String::new();
    let _ = writeln!(s, "oxinfer {} doctor", env!("CARGO_PKG_VERSION"));
    s.push_str(&crate::platform::detect().report());
    #[cfg(target_os = "macos")]
    if let Ok(o) = std::process::Command::new("/usr/bin/sw_vers").arg("-productVersion").output() {
        let _ = writeln!(s, "macOS: {}", String::from_utf8_lossy(&o.stdout).trim());
    }
    if let Some(m) = crate::platform::physical_memory() {
        let _ = writeln!(s, "physical memory: {:.1} GiB", m as f64 / (1u64 << 30) as f64);
    }
    match crate::gpu::installed() {
        None => {
            let _ = writeln!(s, "GPU backend: none (the model computes on the CPU: nothing to compare)");
        }
        Some(b) => {
            let _ = writeln!(
                s,
                "GPU backend: {}{}",
                b.name(),
                if crate::gpu::distrusted() {
                    " (out of use: it failed a self-check)"
                } else {
                    ""
                }
            );
            for l in b.diagnostics() {
                let _ = writeln!(s, "  {l}");
            }
        }
    }
    let i = e.info();
    let _ = writeln!(
        s,
        "model: {} {} ({}, {}), {:.2} GB{}, {} layers, on {}",
        i.model_type,
        i.path.display(),
        i.format,
        i.quant.as_str(),
        i.checkpoint_bytes as f64 / 1e9,
        if i.streamed_bytes > 0 {
            format!(" ({:.2} GB read per decoded token)", i.streamed_bytes as f64 / 1e9)
        } else {
            String::new()
        },
        i.layers,
        i.device
    );
    for l in unread_tensors(&i.path) {
        let _ = writeln!(s, "{l}");
    }
    let mut all = true;
    let mut compared = 0usize;
    // (A checkpoint streamed from storage on CUDA is compared by its prompt products, as
    // its load compares it: `STREAMED`. Put back when the report is done.)
    struct Streamed(bool);
    impl Drop for Streamed {
        fn drop(&mut self) {
            STREAMED.with(|s| s.set(self.0));
        }
    }
    let cuda = crate::gpu::active().is_some_and(|b| b.name().starts_with("cuda"));
    let _streamed = Streamed(STREAMED.with(|s| s.replace(cuda && i.streamed_bytes > 0)));
    // The criteria that failed, in the order met (the load's own: [`Diff::failed`]).
    let mut failed: Vec<Failed> = Vec::new();
    let short = e.check_ids(PROMPT)?;
    // Past every backend's threshold for its prefill kernels (Metal: a chunk of 256 tokens).
    let mut long = Vec::new();
    while long.len() < 600 {
        long.extend_from_slice(&short);
    }
    // (On CUDA the load compares the sentence's first tokens as decode steps, from an empty
    // session, which neither prompt of the report runs: the report runs them too, so that
    // what a load found is in it.)
    let load = crate::gpu::active().and_then(|b| load_steps(b.name()));
    let blocks = [
        ("short prompt", &short, Some(4usize)),
        ("long prompt", &long, Some(2)),
        ("the load's check", &short, None),
    ];
    for (what, ids, steps) in blocks {
        let t = std::time::Instant::now();
        let diffs = match (steps, load) {
            (Some(steps), _) => e.device_check(ids, steps)?,
            (None, Some(n)) => {
                let rows = e.device_check_as(ids, How::LoadSteps(n))?;
                // (A model compared by its products: the short prompt's block has that pass.)
                if rows.iter().any(|d| d.pass == "prefill") {
                    Vec::new()
                } else {
                    rows
                }
            }
            (None, None) => Vec::new(),
        };
        if diffs.is_empty() {
            continue;
        }
        compared += diffs.len();
        let steps = steps.unwrap_or(0);
        // (What ran: a model whose short prompt and steps are the host's is compared by
        // one longer prompt pass, `products`, whose row is the only `prefill` row a
        // comparison of [`How::Passes`] has and its first; a row of kind `step` follows
        // it where the device takes products of the model's one-token steps, Mistral 5 on
        // CUDA. Until December 2026 such a report read "the last 4 as decode steps" over
        // those two rows.)
        if let [d, more @ ..] = &diffs[..]
            && d.pass == "prefill"
        {
            let _ = writeln!(
                s,
                "{what}: the device ran none of its {} tokens and {steps} decode steps (the host computes them); the \
                 sentence repeated to {} tokens as one prompt pass{}, device then CPU in {:.2} s",
                ids.len(),
                d.pos + 1,
                if more.is_empty() {
                    ""
                } else {
                    ", then its first tokens as steps the device takes products of"
                },
                t.elapsed().as_secs_f64()
            );
        } else if steps == 0 {
            let _ = writeln!(
                s,
                "{what}: the first {} tokens as decode steps from an empty session, device then CPU in {:.2} s",
                diffs.len(),
                t.elapsed().as_secs_f64()
            );
        } else {
            let _ = writeln!(
                s,
                "{what}: {} tokens, the last {steps} as decode steps, device then CPU in {:.2} s",
                ids.len(),
                t.elapsed().as_secs_f64()
            );
        }
        if let (n @ 1.., was) = last_by_exact() {
            let _ = writeln!(
                s,
                "  ({n} of these positions against the CPU's exact products: its decode kernels' one-plane rounding of the \
                 activations alone is up to {was:.2} nats from the device there, which is not the device's doing)"
            );
        }
        for d in &diffs {
            all &= d.ok();
            if let Some(f) = d.failed()
                && !failed.contains(&f)
            {
                failed.push(f);
            }
            let _ = writeln!(
                s,
                "  {:<7} position {:>4}: likeliest token {:>7} (device) {:>7} (CPU), {:.5} nats apart, largest logit difference {:.3}, \
                 logits' spread {:.2}{}: {}",
                d.pass,
                d.pos,
                d.top.0,
                d.top.1,
                d.kl,
                d.max_abs,
                d.spread,
                // (The second criterion's figure where it is another: a flat distribution.)
                // (And the third's, where the reference is the CPU's exact products.)
                match (d.scaled != d.kl, d.exact) {
                    (true, true) => format!(
                        ", {:.5} nats at a spread of {REFERENCE_SPREAD}, the logits {:.5} of their spread apart",
                        d.scaled, d.logits
                    ),
                    (true, false) => format!(", {:.5} nats at a spread of {REFERENCE_SPREAD}", d.scaled),
                    (false, true) => format!(", the logits {:.5} of their spread apart", d.logits),
                    (false, false) => String::new(),
                },
                match d.failed() {
                    None => "ok".to_string(),
                    Some(f) => format!("DIFFERENT ({})", f.what()),
                }
            );
        }
    }
    for w in crate::gpu::warnings() {
        let _ = writeln!(s, "warning recorded: {w}");
    }
    let _ = writeln!(
        s,
        "criteria: at most {TOLERANCE_NATS} nats between the two next-token distributions, as they are and, for logits \
         flatter than that, brought to a spread of {REFERENCE_SPREAD}; a position beyond it is compared with the CPU's exact \
         products before it counts; in a prompt pass compared by its products, the logits themselves within {LOGITS_TOLERANCE} of \
         their spread of the CPU's exact ones (the load's check applies the same)"
    );
    let verdict = if crate::gpu::active().is_none() {
        "the model computes on the CPU".to_string()
    } else if compared == 0 {
        "the device ran none of this model's passes (no room on it now, or no device plan for this model): the model \
         computes on the CPU, nothing to compare"
            .to_string()
    } else if all {
        "the device agrees with the CPU within rounding on every pass".to_string()
    } else {
        let by: Vec<&str> = failed.iter().map(|f| f.what()).collect();
        format!(
            "the device does NOT compute this model as the CPU does (failed by: {}): run with --device cpu and send this report",
            by.join("; ")
        )
    };
    let _ = writeln!(s, "verdict: {verdict}");
    Ok((s, all))
}

/// The report's lines on the tensors of the GGUF model at `path` (every file of a split one)
/// that the loader does not read ([`crate::gguf::unnamed_tensors`]): a line with their count
/// per file, then every name, those inside a layer's namespace marked. Nothing for another
/// format, or when every tensor is read.
pub fn unread_tensors(path: &std::path::Path) -> Vec<String> {
    let mut out = Vec::new();
    if path.extension().is_none_or(|x| x != "gguf") {
        return out;
    }
    let Ok(files) = crate::gguf::split_files(path) else { return out };
    let Some(first) = files.first().and_then(|p| crate::gguf::header(p).ok()) else {
        return out;
    };
    if crate::gguf::own_names(&first) {
        return out;
    }
    let (arch, n_layers) = (first.arch().to_string(), first.n_layers());
    for f in &files {
        let Ok(h) = crate::gguf::header(f) else { continue };
        let names = crate::gguf::unnamed_tensors(&h, &arch, n_layers);
        if names.is_empty() {
            continue;
        }
        out.push(format!(
            "tensors not read: {} of {} in {}",
            names.len(),
            h.tensors.len(),
            f.file_name().and_then(|n| n.to_str()).unwrap_or("?")
        ));
        for n in names {
            let layer = crate::gguf::in_layer_namespace(&n, n_layers);
            out.push(format!("  {n}{}", if layer { " (in a layer: IGNORED WEIGHT)" } else { "" }));
        }
    }
    out
}

/// How many of [`PROMPT`]'s first tokens a load on `backend` feeds as decode steps and nothing
/// else, at most ([`compare_steps`]; None: the prompt as one pass and its last two tokens as
/// steps, Metal's check). CUDA: 3 (`OXINFER_GPU_CHECK_STEPS=N`, 0 for the prompt pass with two
/// steps). There the passes of a prompt run on kernels that round otherwise than the CPU's
/// prompt on purpose (f16 and int8 GEMMs, which move a routed model's choice of experts:
/// docs/platforms.md), so a prompt pass would compare two roundings; the decode steps are the
/// kernels that agree with the CPU's within their own rounding. It is also what keeps the
/// CPU's half of the check short: a pass of the whole sentence and two steps took a 27B dense
/// model 2.4 s on a DGX Spark, 1.0 s more than its load and first prompt without the check.
pub fn load_steps(backend: &str) -> Option<usize> {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| std::env::var("OXINFER_GPU_CHECK_STEPS").ok().and_then(|v| v.parse().ok()));
    match env {
        Some(0) => None,
        Some(n) => Some(n),
        None => backend.starts_with("cuda").then_some(3),
    }
}

/// Whether a load's check may run its steps on `b` now, for a model of `weights` bytes (those
/// the device computes with: the checkpoint's, or the part of it a family sends there)
/// (`streamed`: read from storage as they are used, not held in memory). Always, on a backend that is not
/// CUDA. On CUDA the device's memory is every model's and every process's, and a model's first
/// step there takes what it needs of it: its weights' copy on a card with memory of its own,
/// its plans' buffers, the session's copies. Where that is not plainly free the step would
/// free idle sessions' copies, wait for running requests' as a server's requests do
/// ([`crate::gpu::decode::set_plan_room_wait`]) or spend the model's one wait before any
/// request came: the check is left out instead (the model's requests then take the room as
/// they always did, unchecked). Plainly free: the weights and an eighth more and 1 GiB on a
/// card with its own memory, 2 GiB on unified memory. A streamed checkpoint is left out too:
/// its steps read their experts from storage, on a model too large to have been measured
/// here. A check left out is said on stderr with its reason (one line a load): the model's
/// passes on the device are then unchecked.
pub fn room_at_load(b: &dyn crate::gpu::Backend, weights: u64, streamed: bool) -> bool {
    STREAMED.with(|s| s.set(false));
    if !b.name().starts_with("cuda") {
        return true;
    }
    let trace = |why: String| say_unchecked(format!("left out, {why}"));
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    if crate::cuda::plan_room_denied() {
        trace("the device has no room (set_plan_room)".into());
        return false;
    }
    if streamed && !streamed_asked() {
        trace(
            "the checkpoint is streamed from storage (OXINFER_GPU_CHECK_STREAMED=1 runs it): the products of its prompt \
             passes on the device are unchecked"
                .into(),
        );
        return false;
    }
    let Some((free, _)) = b.device_memory() else { return true };
    let need = if b.prefers_mapped_weights() {
        2 << 30
    } else {
        weights + weights / 8 + (1 << 30)
    };
    if free < need {
        trace(format!(
            "{:.1} GiB free on the device where its steps may take {:.1}",
            free as f64 / (1u64 << 30) as f64,
            need as f64 / (1u64 << 30) as f64
        ));
        return false;
    }
    STREAMED.with(|s| s.set(streamed));
    true
}

/// `OXINFER_GPU_CHECK_STREAMED=1`: a load's check runs on a checkpoint streamed from storage
/// too ([`room_at_load`]), and its prompt pass is compared whatever the device's half took
/// ([`PRODUCT_PASS_BUDGET`]).
pub fn streamed_asked() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match STREAMED_SET.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => *ENV.get_or_init(|| std::env::var("OXINFER_GPU_CHECK_STREAMED").is_ok_and(|v| v.trim() == "1")),
    }
}

static STREAMED_SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Tests: [`streamed_asked`] for the loads to come, over the environment's.
#[doc(hidden)]
pub fn set_streamed_asked(on: bool) {
    STREAMED_SET.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// The bytes of the weights of the model at `path` as its files have them: a file (every part
/// of a split GGUF), or the weight files of a folder (`.safetensors`, `.gguf`, `.bin`). 0 for
/// a path that is not there. What a command-line run gives [`room_at_load`].
pub fn weights_on_disk(path: &std::path::Path) -> u64 {
    let len = |p: &std::path::Path| std::fs::metadata(p).map_or(0, |m| m.len());
    if path.is_dir() {
        let Ok(dir) = std::fs::read_dir(path) else { return 0 };
        return dir
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .and_then(|x| x.to_str())
                    .is_some_and(|x| matches!(x, "safetensors" | "gguf" | "bin"))
            })
            .map(|p| len(&p))
            .sum();
    }
    match crate::gguf::split_files(path) {
        Ok(parts) => parts.iter().map(|p| len(p)).sum(),
        Err(_) => len(path),
    }
}

/// A load's rows for [`at_load`] on a model held directly (the CLI's), read from `path`
/// (`streamed`: from storage as it is used): `ids` are [`PROMPT`]'s (None under four
/// tokens), compared as the active backend's loads compare them ([`load_steps`]). None, and
/// nothing run, where the device has no plain room for the model's steps
/// ([`room_at_load`]), as an engine's load. (Until December 2026 a command-line run asked
/// for no room: beside a card another process held, Gemma 4 26B-A4B's check built what it
/// could of the plan, 260 MiB more on the card, compared nothing and took 0.49 s.)
pub fn load_rows<M: TextLm + ?Sized>(model: &M, ids: &[u32], chunk: usize, path: &std::path::Path, streamed: bool) -> Option<Vec<Diff>> {
    if ids.len() < 4 {
        return None;
    }
    let b = crate::gpu::active()?;
    let on_disk = weights_on_disk(path);
    let on_device = model
        .device_weight_bytes()
        .map_or(on_disk, |n| if on_disk > 0 { n.min(on_disk) } else { n });
    if !room_at_load(b, on_device, streamed) {
        return None;
    }
    Some(match load_steps(b.name()) {
        Some(n) => compare_as(model, ids, chunk, How::LoadSteps(n)),
        None => compare_as(model, ids, chunk, How::Load),
    })
}

/// A sentence every tokenizer splits into a few tokens: the load check's prompt (its last two
/// tokens are fed as decode steps).
pub const PROMPT: &str = "The capital of France is Paris, and the capital of Italy is";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_tells_rounding_from_another_result() {
        let cpu: Vec<f32> = (0..64).map(|i| ((i * 37 % 64) as f32) * 0.25).collect();
        let same = diff("prompt", 3, &cpu, &cpu);
        assert!(same.ok() && same.kl == 0.0 && same.top.0 == same.top.1);
        // Rounding: every logit off by a few thousandths.
        let near: Vec<f32> = cpu
            .iter()
            .enumerate()
            .map(|(i, v)| v + if i % 2 == 0 { 0.004 } else { -0.004 })
            .collect();
        let d = diff("prompt", 3, &near, &cpu);
        assert!(d.ok() && d.kl < 1e-4, "{d:?}");
        // Another result: the rows of another position.
        let other: Vec<f32> = cpu.iter().rev().copied().collect();
        let d = diff("step", 4, &other, &cpu);
        assert!(!d.ok() && d.kl > 1.0 && d.top.0 != d.top.1, "{d:?}");
        // Not a number.
        let mut nan = cpu.clone();
        nan[5] = f32::NAN;
        let d = diff("step", 4, &nan, &cpu);
        assert!(!d.ok() && !d.finite && d.kl.is_infinite());
        assert_eq!(d.failed(), Some(Failed::NotANumber));
    }

    /// A distribution that one token holds whatever the others' logits are (the sharp tiny
    /// Gemma streamed: the token it was fed, 9 logits above the rest): other logits on the
    /// device leave it where it is, by both criteria of the distribution, and are found by
    /// the logits themselves where the reference is the CPU's exact products, and only
    /// there.
    #[test]
    fn a_pinned_distribution_does_not_hide_other_logits() {
        let noise = |seed: u64| -> Vec<f32> {
            let mut s = seed;
            (0..512)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 6.0
                })
                .collect()
        };
        let pin = |mut x: Vec<f32>| {
            x[77] = 16.0;
            x
        };
        let (cpu, other) = (pin(noise(1)), pin(noise(2)));
        let d = diff("prefill", 31, &other, &cpu);
        assert!(d.kl < TOLERANCE_NATS / 10.0 && d.scaled == d.kl && d.top == (77, 77), "{d:?}");
        assert!(d.logits > 1.0 && d.ok(), "a pass compared with the CPU as a reply computes: {d:?}");
        let d = d.against_exact();
        assert_eq!(d.failed(), Some(Failed::Logits), "{d:?}");
        assert!(d.apart().contains("of their spread"), "{}", d.apart());
        // Rounding, and one constant added to every logit (no distribution reads it).
        let near: Vec<f32> = cpu
            .iter()
            .enumerate()
            .map(|(i, v)| v + 3.0 + if i % 2 == 0 { 0.004 } else { -0.004 })
            .collect();
        let d = diff("prefill", 31, &near, &cpu).against_exact();
        assert!(d.ok() && d.logits < 0.01, "{d:?}");
        // Logits that are one value up to rounding have no spread to measure against.
        let flat = vec![2.0f32; 64];
        let mut dev = flat.clone();
        dev[3] += 1e-6;
        let d = diff("prefill", 31, &dev, &flat).against_exact();
        assert!(d.ok() && d.logits == 0.0, "{d:?}");
        // Not a number.
        dev[3] = f32::NAN;
        assert_eq!(diff("prefill", 31, &dev, &flat).against_exact().failed(), Some(Failed::NotANumber));
    }

    /// Logits that have nothing to do with the CPU's, on distributions of every flatness:
    /// the divergence shrinks with the spread and passes under the tolerance from a spread
    /// of about half a logit down; the divergence at the reference spread stays where it is
    /// and catches each. Rounding passes both at every spread.
    #[test]
    fn a_flat_distribution_does_not_hide_other_logits() {
        // (Two fixed pseudo-random sets of unit spread.)
        let noise = |seed: u32| -> Vec<f32> {
            let mut s = seed;
            (0..512)
                .map(|_| {
                    // The sum of four uniforms, centred: near enough a normal.
                    let mut v = 0f32;
                    for _ in 0..4 {
                        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                        v += (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
                    }
                    v * 3f32.sqrt()
                })
                .collect()
        };
        let (a, b) = (noise(7), noise(99));
        let mut missed = 0;
        for spread in [8.0f32, 2.0, 1.0, 0.5, 0.25, 0.1, 0.01, 0.002] {
            let cpu: Vec<f32> = a.iter().map(|v| v * spread).collect();
            // Another result of the same scale; the same reversed and four times too large
            // (what the injected faults return); one value for every token.
            let other: Vec<f32> = b.iter().map(|v| v * spread).collect();
            let reversed: Vec<f32> = cpu.iter().rev().map(|v| v * 4.0).collect();
            let zero = vec![0f32; cpu.len()];
            for (what, dev, least) in [("other", &other, 0.8), ("reversed", &reversed, 5.0), ("zero", &zero, 0.4)] {
                let d = diff("step", 0, dev, &cpu);
                assert!(!d.ok(), "spread {spread}, {what}: {d:?}");
                // (At the reference spread or as it is, whichever is the sharper: never
                // under what the same logits give at a spread of 1.)
                assert!(d.scaled > least, "spread {spread}, {what}: {d:?}");
                if d.kl <= TOLERANCE_NATS {
                    // What the divergence alone let through.
                    assert_eq!(d.failed(), Some(Failed::Flat), "spread {spread}, {what}");
                    missed += 1;
                } else {
                    assert_eq!(d.failed(), Some(Failed::Distribution), "spread {spread}, {what}");
                }
                if spread >= 2.0 {
                    assert_eq!(d.scaled, d.kl, "spread {spread}, {what}: compared once");
                }
            }
            // Rounding: every logit off by a hundredth of the spread.
            let near: Vec<f32> = cpu
                .iter()
                .enumerate()
                .map(|(i, v)| v + if i % 2 == 0 { 1e-2 } else { -1e-2 } * spread)
                .collect();
            let d = diff("step", 0, &near, &cpu);
            assert!(
                d.ok() && d.scaled < 1e-3 * (spread as f64).max(1.0).powi(2),
                "spread {spread}: {d:?}"
            );
            // A constant added to every logit is the same distribution.
            let shifted: Vec<f32> = cpu.iter().map(|v| v + 1.5).collect();
            let d = diff("step", 0, &shifted, &cpu);
            assert!(d.ok() && d.scaled < 1e-3, "spread {spread}: {d:?}");
        }
        // (At a spread of 0.25 and under, all three; at 0.5 two of them.)
        assert!(missed >= 12, "the divergence alone missed {missed}");
        // One value for every token on both sides, exactly or up to rounding: nothing to
        // tell apart, and no rounding scaled up into a difference.
        let flat = vec![2.0f32; 16];
        assert!(diff("step", 0, &flat, &flat).ok());
        let noisy: Vec<f32> = a.iter().map(|v| 30.0 + v * 1e-5).collect();
        let other: Vec<f32> = b.iter().map(|v| 30.0 + v * 1e-5).collect();
        assert_eq!(spread_factor(&noisy), 1.0);
        assert!(diff("step", 0, &other, &noisy).ok());
        // A chained token: the likeliest, and one from other logits.
        let cpu: Vec<f32> = a.iter().map(|v| v * 0.02).collect();
        let best = diff_token("chain", 0, 0, &cpu).top.1;
        assert!(diff_token("chain", 0, best, &cpu).ok());
        let worst = (0..cpu.len() as u32)
            .min_by(|&i, &j| cpu[i as usize].total_cmp(&cpu[j as usize]))
            .unwrap();
        let d = diff_token("chain", 0, worst, &cpu);
        assert!(d.kl <= TOLERANCE_NATS && d.failed() == Some(Failed::Flat), "{d:?}");
        let cpu: Vec<f32> = a.iter().map(|v| v * 8.0).collect();
        let d = diff_token("chain", 0, worst, &cpu);
        assert_eq!(d.failed(), Some(Failed::Distribution), "{d:?}");
    }
}

/// Tests: what a model does on a device that computes something else and on one that fails
/// its command buffers, for the tests of each family (`tests/metal_families.rs`, and the
/// library's own for the families whose tiny checkpoints are its tests').
#[doc(hidden)]
pub mod probe {
    use crate::engine::{Delta, Engine, Reply};
    use crate::generate::Flow;

    pub fn quiet(_: &Delta) -> Flow {
        Flow::Continue
    }

    /// A reply's steps: each token with its most likely tokens and their log-probabilities.
    pub type Steps = Vec<(u32, Vec<(u32, f32)>)>;

    pub fn steps(r: &Reply) -> Steps {
        r.tokens
            .iter()
            .enumerate()
            .map(|(i, &t)| (t, r.logprobs.get(i).map(|l| l.top.clone()).unwrap_or_default()))
            .collect()
    }

    /// What [`wrong_device`] found.
    #[derive(Debug)]
    pub struct Wrong {
        /// The kinds of passes the load's check ran, with the device's passes for each.
        pub load: Vec<(&'static str, u64)>,
        /// Per kind of pass (`prompt`, `step`, `chain`, `rows`, `prefill`: the last is the
        /// long prompt pass of a model whose short ones are the host's): whether the comparison has
        /// rows of it for this model, and whether a fault in that kind alone showed in them
        /// (the largest distance of its rows from the CPU's then, nats).
        pub kinds: Vec<(&'static str, bool, bool, f64)>,
        /// The same rows on the sound device: the largest distance from the CPU's per kind
        /// (0 for a kind the host computes: the CPU's rows bit for bit).
        pub sound: Vec<(&'static str, f64)>,
        /// Whether the models' logits once the device was out of use are those of a load on
        /// the CPU bit for bit (else within rounding).
        pub exact: bool,
    }

    /// The model `load` loads (device `auto`, no prompt cache), on a sound device and on one
    /// whose passes return other values. Asserts: the load's check ran passes on the device
    /// and kept it; the doctor's report agrees; a fault in one kind of pass alone shows in
    /// that kind's rows (returned, for the caller to hold the family to the kinds it has);
    /// with every pass wrong the report says so, a load takes the device out of use and
    /// says so, and that engine and the one loaded before give the CPU's logits bit for bit.
    /// None (said) where the device runs none of this model's passes.
    ///
    /// `host`: the kinds of the load's check (`rows`, `chain`) that this family computes on
    /// the host on this device (a family without its decode plan here, whose prompt pass
    /// alone sends products to the device: DeepSeek V4.1 without residency sets). The
    /// check must have run none of them on the device, and every other kind there.
    pub fn wrong_device(name: &str, load: &dyn Fn() -> Engine, ids: &[u32], host: &[&str]) -> Option<Wrong> {
        let before = crate::gpu::metal_passes();
        let mut sound = load();
        let kinds_at_load = super::last_passes();
        if crate::gpu::metal_passes() == before {
            eprintln!("[{name}: the device ran none of the load's passes: skipped]");
            return None;
        }
        assert!(!crate::gpu::distrusted(), "{name}: a sound device failed the load's check");
        assert!(sound.info().device.starts_with("metal"), "{name}: {}", sound.info().device);
        assert!(
            !kinds_at_load.is_empty() && kinds_at_load.iter().all(|k| (k.1 > 0) != host.contains(&k.0)),
            "{name}: the load's check ran a kind of pass elsewhere than this device has it (on the host: {host:?}): {kinds_at_load:?}"
        );
        let ran = crate::gpu::metal_passes();
        let on_device = sound.next_logits_ids(std::slice::from_ref(&ids.to_vec())).unwrap();
        let ran = crate::gpu::metal_passes() > ran;
        let report = super::report(&sound).unwrap();
        assert!(report.1 && report.0.contains("agrees with the CPU"), "{name}: {}", report.0);
        let want = crate::gpu::on_cpu_alike(|| load().next_logits_ids(std::slice::from_ref(&ids.to_vec())).unwrap());
        // (A load that never saw the device: f32 caches, as the sessions made once the device
        // is out of use have, where `want`'s keep the device's precision, half or q8.)
        let plain = crate::gpu::on_cpu(|| load().next_logits_ids(std::slice::from_ref(&ids.to_vec())).unwrap());
        // (By the device's own count, or by other bits than the CPU's: a family whose
        // products on the device are the float32 ones gives the CPU's bits from a device
        // that ran, Mistral 5 on a GPU without matrix units.)
        assert!(
            ran || on_device != want,
            "{name}: the device ran none of `ids`, and the logits are the CPU's bit for bit"
        );

        // One kind of pass wrong at a time.
        let check = sound.check_ids(super::PROMPT).unwrap();
        let mut kinds = Vec::new();
        for k in ["prompt", "step", "chain", "rows", "prefill"] {
            super::wrong_in(Some(k));
            let diffs = sound.device_check(&check, 2).unwrap();
            super::wrong_in(None);
            let of: Vec<_> = diffs.iter().filter(|d| d.pass == k).collect();
            let far = of.iter().fold(0f64, |m, d| m.max(d.kl));
            kinds.push((k, !of.is_empty(), of.iter().any(|d| !d.ok()), (far * 100.0).round() / 100.0));
        }
        let diffs = sound.device_check(&check, 2).unwrap();
        assert!(diffs.iter().all(super::Diff::ok), "{name}: {diffs:?}");
        let sound_rows: Vec<(&'static str, f64)> = ["prompt", "step", "chain", "rows", "prefill"]
            .into_iter()
            .map(|k| {
                (
                    k,
                    diffs
                        .iter()
                        .filter(|d| d.pass == k)
                        .fold(0f64, |m, d| m.max(d.kl.max(d.max_abs as f64))),
                )
            })
            .collect();

        // Every pass wrong.
        let warned = crate::gpu::warnings().len();
        crate::gpu::inject_wrong(true);
        let report = super::report(&sound).unwrap();
        assert!(
            !report.1 && report.0.contains("DIFFERENT") && report.0.contains("does NOT compute"),
            "{name}: {}",
            report.0
        );
        let mut e = load();
        assert!(crate::gpu::distrusted(), "{name}: the load's check did not catch the device");
        assert!(e.info().device.starts_with("cpu (metal failed"), "{name}: {}", e.info().device);
        assert!(crate::gpu::device_now("metal").starts_with("cpu (metal failed"));
        let w = crate::gpu::warnings();
        assert!(
            w[warned.min(w.len())..]
                .iter()
                .any(|w| w.contains("does not compute") && w.contains("self-check"))
                || warned > 0,
            "{name}: {w:?}"
        );
        // The CPU's logits from now on: those of a load that never saw the device, bit for
        // bit, or within the check's tolerance of them where the load chose something for the
        // device that its CPU passes keep (Inkling-2's KV caches in half precision: 0.05 nats
        // on its tiny model, whose sound device is 0.07 from the CPU). The device's are wrong
        // still, and many nats away.
        let mut exact = true;
        let mut on_cpu = |what: &str, got: Vec<Vec<f32>>| {
            for (g, w) in got.iter().zip(&plain) {
                let d = super::diff("cpu", 0, g, w);
                exact &= g == w;
                assert!(
                    d.kl < super::TOLERANCE_NATS,
                    "{name}: {what} is not on the CPU after the device went out of use: {d:?}"
                );
            }
        };
        on_cpu(
            "the model loaded on it",
            e.next_logits_ids(std::slice::from_ref(&ids.to_vec())).unwrap(),
        );
        // (So is a model loaded before it was found out.)
        on_cpu(
            "the model loaded before",
            sound.next_logits_ids(std::slice::from_ref(&ids.to_vec())).unwrap(),
        );
        crate::gpu::inject_wrong(false);
        crate::gpu::trust_again();
        eprintln!(
            "[{name}: out of use, its logits are those of a load on the CPU {}]",
            if exact { "bit for bit" } else { "within rounding" }
        );
        eprintln!(
            "[{name}: the load's check ran {kinds_at_load:?}; one kind wrong at a time (kind, has rows, caught, nats): {kinds:?}; sound, the largest of the divergence and of a logit's difference: {sound_rows:.5?}]"
        );
        Some(Wrong {
            load: kinds_at_load,
            kinds,
            sound: sound_rows,
            exact,
        })
    }

    /// The library's own tests of this module's kind run one at a time (they install the
    /// process-wide backend and switch its faults on).
    pub static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// [`wrong_device`] for a model the engine does not load from its tiny checkpoint: the
    /// load's comparison ([`super::How::Load`]) on `model` itself, a fault in one kind of
    /// pass at a time, then every pass wrong: the load's verdict ([`super::at_load`]) takes
    /// the device out of use, and the model's logits are the CPU's bit for bit from then on.
    pub fn wrong_model<M: crate::generate::TextLm + ?Sized>(name: &str, model: &M, ids: &[u32]) -> Option<Wrong> {
        let before = crate::gpu::metal_passes();
        let diffs = super::compare_as(model, ids, 1024, super::How::Load);
        let kinds_at_load = super::last_passes();
        if crate::gpu::metal_passes() == before {
            eprintln!("[{name}: the device ran none of the load's passes: skipped]");
            return None;
        }
        assert!(diffs.iter().all(super::Diff::ok), "{name}: a sound device differs: {diffs:?}");
        assert!(
            !kinds_at_load.is_empty() && kinds_at_load.iter().all(|k| k.1 > 0),
            "{name}: a kind of pass of the load's check ran none on the device: {kinds_at_load:?}"
        );
        let mut kinds = Vec::new();
        for k in ["prompt", "step", "chain", "rows", "prefill"] {
            super::wrong_in(Some(k));
            let diffs = super::compare_with(model, ids, 1024, 2, super::Extras::all());
            super::wrong_in(None);
            let of: Vec<_> = diffs.iter().filter(|d| d.pass == k).collect();
            let far = of.iter().fold(0f64, |m, d| m.max(d.kl));
            kinds.push((k, !of.is_empty(), of.iter().any(|d| !d.ok()), (far * 100.0).round() / 100.0));
        }
        let logits = || model.forward(&mut model.new_session(), ids);
        let want = crate::gpu::on_cpu_alike(logits);
        // (Out of use, new sessions have f32 caches, as a load on the CPU: not `want`'s
        // precision, the device's, where its copies are half or q8.)
        let plain = crate::gpu::on_cpu(logits);
        assert!(
            logits() != want,
            "{name}: the device's logits are the CPU's bit for bit: did it run?"
        );
        crate::gpu::inject_wrong(true);
        let kept = super::at_load(name, || Some(super::compare_as(model, ids, 1024, super::How::Load)));
        assert!(
            !kept && crate::gpu::distrusted(),
            "{name}: the load's check did not catch the device"
        );
        assert!(logits() == plain, "{name}: not the CPU's logits after the device went out of use");
        crate::gpu::inject_wrong(false);
        crate::gpu::trust_again();
        eprintln!("[{name}: the load's check ran {kinds_at_load:?}; one kind wrong at a time (kind, has rows, caught, nats): {kinds:?}]");
        Some(Wrong {
            load: kinds_at_load,
            kinds,
            sound: Vec::new(),
            exact: true,
        })
    }

    /// What [`failed_passes`] found.
    #[derive(Debug, Default)]
    pub struct Failed {
        /// Command buffers the clean run waited for.
        pub buffers: usize,
        /// Sets of failed buffers tried; of them, how many ended with the clean run's reply
        /// bit for bit (`same`), with its tokens and other rounding (`recovered`), with
        /// another reply that the CPU finds as right as the clean one (`other`), and with the
        /// named error (`refused`).
        pub cases: usize,
        pub same: usize,
        pub recovered: usize,
        pub other: usize,
        pub refused: usize,
        /// Largest difference of a log-probability from the clean run's, over the recovered.
        pub worst: f32,
    }

    /// `run` (one request from a state that holds nothing: it resets what it must first) with
    /// each of its command buffers reported as failed in turn (at most `most` of them, spread
    /// over the run, and a few together, in a row and apart). Asserts that every such run
    /// ends in one of three ways, and that a clean run after each is the first one's, bit for
    /// bit:
    ///
    /// - with the clean run's reply: the same tokens, their log-probabilities within 0.02
    ///   (what ran again ran on other kernels of the device, or on the CPU's);
    /// - with a reply `valid` finds as right as the clean one. `valid` gives how far a
    ///   reply's log-probabilities are from the CPU's of the same tokens fed one by one
    ///   (infinite when a token is not the likeliest of its own step): at most twice the
    ///   clean reply's distance (itself under 0.1), plus 0.05. For the models where a pass
    ///   run again on the CPU changes which of two close tokens is chosen (Inkling-2's tiny
    ///   one). What a half-written state gives is far from the CPU's of any tokens (2.4 and
    ///   3.4 measured on that model);
    /// - with the error of [`crate::gpu::PASS_LOST`], as an error or a panic.
    pub fn failed_passes(
        name: &str,
        run: &mut dyn FnMut() -> anyhow::Result<Steps>,
        most: usize,
        valid: Option<&dyn Fn(&Steps) -> f32>,
    ) -> Failed {
        crate::gpu::inject_failures(&[usize::MAX]);
        let clean = run().unwrap_or_else(|e| panic!("{name}: the clean run failed: {e:#}"));
        let n = crate::gpu::metal_waits();
        crate::gpu::inject_failures(&[]);
        let mut out = Failed {
            buffers: n,
            ..Default::default()
        };
        if n == 0 {
            eprintln!("[{name}: the device ran none of the request's passes: skipped]");
            return out;
        }
        let base = valid.map(|v| v(&clean));
        // (`valid` is for the families whose devices compute as the CPU within rounding on
        // any prompt of their tiny models.)
        assert!(base.is_none_or(|b| b < 0.1), "{name}: the clean reply is {base:?} from the CPU's");
        let stride = n.div_ceil(most.max(1));
        let mut cases: Vec<Vec<usize>> = (1..=n).step_by(stride).map(|k| vec![k]).collect();
        cases.push(vec![n]);
        cases.push(vec![1, 2, 3]);
        cases.push(vec![2, 5, 9, n / 2, n - 1]);
        cases.push(vec![n / 2, n / 2 + 1, n]);
        let toks = |s: &Steps| s.iter().map(|x| x.0).collect::<Vec<_>>();
        for case in &cases {
            crate::gpu::inject_failures(case);
            let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(&mut *run));
            crate::gpu::inject_failures(&[]);
            out.cases += 1;
            let lost = |msg: &str| {
                assert!(
                    msg.contains(crate::gpu::PASS_LOST),
                    "{name}: buffers {case:?} failed: an error that does not name the failed pass: {msg}"
                );
            };
            match got {
                Ok(Ok(got)) if got == clean => out.same += 1,
                Ok(Ok(got)) => {
                    // (Two tokens within rounding of each other may change places in a step's
                    // list: by rank.)
                    let far = got
                        .iter()
                        .zip(&clean)
                        .flat_map(|(g, c)| g.1.iter().zip(&c.1).map(|(a, b)| (a.1 - b.1).abs()))
                        .fold(0f32, f32::max);
                    if toks(&got) == toks(&clean) && far < 0.02 {
                        eprintln!("[{name}: buffers {case:?} failed: the clean reply's tokens, log-probabilities {far:.1e} away]");
                        out.worst = out.worst.max(far);
                        out.recovered += 1;
                    } else {
                        let (Some(valid), Some(base)) = (valid, base) else {
                            panic!(
                                "{name}: buffers {case:?} failed: another reply ({far} from the clean one's log-probabilities): {:?} against {:?}",
                                toks(&got),
                                toks(&clean)
                            );
                        };
                        let d = valid(&got);
                        assert!(
                            d <= 2.0 * base + 0.05,
                            "{name}: buffers {case:?} failed: another reply, {d} from the CPU's of its tokens (the clean one: {base}): {:?} against {:?}",
                            toks(&got),
                            toks(&clean)
                        );
                        out.other += 1;
                    }
                }
                Ok(Err(e)) => {
                    lost(&format!("{e:#}"));
                    out.refused += 1;
                }
                Err(p) => {
                    let msg = p
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_default();
                    lost(&msg);
                    out.refused += 1;
                }
            }
            let again = run().unwrap_or_else(|e| panic!("{name}: the run after buffers {case:?} failed: {e:#}"));
            assert!(
                again == clean,
                "{name}: the clean run after buffers {case:?} failed is not the first one"
            );
        }
        assert_eq!(out.cases, out.same + out.recovered + out.other + out.refused);
        eprintln!(
            "[{name}: {} command buffers a request (its reply {base:.2?} from the CPU's); {} sets failed: {} ended with the clean reply bit for bit, {} with its tokens (log-probabilities within {:.1e}), {} with another the CPU finds as right, {} with the named error]",
            out.buffers, out.cases, out.same, out.recovered, out.worst, out.other, out.refused
        );
        out
    }
}
