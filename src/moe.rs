//! Routed experts of a mixture-of-experts layer, shared by the model families that have them
//! (Qwen3.5 / 3.6 MoE: SiLU experts; Gemma 4 26B-A4B: GELU-tanh experts). The router stays with
//! each model (they differ); this runs the chosen experts (and any shared expert) for given
//! routes: on the decode kernels for short passes (one batch per stage for all experts), as one
//! grouped matmul for prefill, or on the accelerator.

use crate::kernels::*;
use crate::model::{Lin, Quant, linear, linear_grouped, linear_multi, load_lin, load_lin_experts};
use crate::prof::{self, Cat};
use crate::safetensors::ModelFiles;
use anyhow::Result;

/// The gated activation of the experts: `act(gate) * up`.
pub(crate) use crate::gpu::MoeAct as Act;

impl Act {
    /// `g = act(g) * u` over a row (or rows) of gate and up activations.
    pub(crate) fn apply(self, g: &mut [f32], u: &mut [f32]) {
        match self {
            Act::Silu => silu_mul(g, u),
            Act::GeluTanh => gelu_mul(g, u),
            Act::SiluClamp(l) => {
                for v in g.iter_mut() {
                    *v = v.min(l);
                }
                for v in u.iter_mut() {
                    *v = v.clamp(-l, l);
                }
                silu_mul(g, u)
            }
            Act::SwigluOai { .. } | Act::Situ { .. } => {
                for (g, &u) in g.iter_mut().zip(u.iter()) {
                    *g = self.scalar(*g, u);
                }
            }
        }
    }
    /// [`Act::apply`] on the calling thread, untimed (the rows of one task of a parallel region).
    pub(crate) fn apply_serial(self, g: &mut [f32], u: &mut [f32]) {
        match self {
            Act::Silu => silu_mul_serial(g, u),
            Act::GeluTanh => gelu_mul_serial(g, u),
            Act::SiluClamp(l) => {
                for v in g.iter_mut() {
                    *v = v.min(l);
                }
                for v in u.iter_mut() {
                    *v = v.clamp(-l, l);
                }
                silu_mul_serial(g, u)
            }
            Act::SwigluOai { .. } | Act::Situ { .. } => self.apply(g, u),
        }
    }
    #[inline]
    fn scalar(self, g: f32, u: f32) -> f32 {
        match self {
            Act::Silu => g / (1.0 + (-g).exp()) * u,
            Act::GeluTanh => gelu_tanh(g) * u,
            Act::SiluClamp(l) => {
                let g = g.min(l);
                g / (1.0 + (-g).exp()) * u.clamp(-l, l)
            }
            Act::SwigluOai { alpha, limit } => {
                let g = g.min(limit);
                (u.clamp(-limit, limit) + 1.0) * g / (1.0 + (-alpha * g).exp())
            }
            Act::Situ { beta, linear_beta } => {
                let u = if linear_beta > 0.0 {
                    linear_beta * (u / linear_beta).tanh()
                } else {
                    u
                };
                beta * (g / beta).tanh() / (1.0 + (-g).exp()) * u
            }
        }
    }
    /// Whether the accelerator expert kernels implement this activation.
    pub(crate) fn on_device(self) -> bool {
        !matches!(self, Act::SwigluOai { .. } | Act::Situ { .. })
    }
}

/// A matmul run beside the experts ([`Experts::forward_extra`]): the weight, its quantized
/// input and its output.
pub(crate) type Extra<'e, 'a> = (&'e Lin<'a>, crate::quant::QAct, &'e mut [f32]);

/// Called with the routed experts of a MoE pass before they run (weight streaming reads them on
/// demand).
pub(crate) type NeedExperts<'f> = Option<&'f dyn Fn(&[usize])>;

/// A shared expert beside the routed ones, on the same input: `y = scale * down(act(gate x) *
/// up x)` per token (overwriting `y`), before the routed experts add theirs.
pub(crate) struct Shared<'s, 'a> {
    pub gate: &'s Lin<'a>,
    pub up: &'s Lin<'a>,
    pub down: &'s Lin<'a>,
    pub inter: usize,
    pub act: Act,
    /// Neuron edits of target `Shared`.
    pub hook: Option<&'s crate::intervene::NeuronHook<'s>>,
    /// Per-token output scale (Qwen's sigmoid gate).
    pub scale: Option<Vec<f32>>,
}

impl Shared<'_, '_> {
    /// The shared expert alone over `t` rows of `x` into `y`.
    fn forward(&self, x: &[f32], t: usize, h: usize, y: &mut [f32]) {
        let mi = self.inter;
        let mut g = vec![0f32; t * mi];
        let mut u = vec![0f32; t * mi];
        linear_multi(&mut [(self.gate, mi, &mut g[..]), (self.up, mi, &mut u[..])], h, x, t);
        self.act.apply(&mut g, &mut u);
        if let Some(k) = self.hook {
            k.apply(crate::intervene::Target::Shared, &mut g, mi);
        }
        linear(self.down, h, mi, &g, t, y);
        self.apply_scale(t, h, y);
    }
    fn apply_scale(&self, t: usize, h: usize, y: &mut [f32]) {
        if let Some(s) = &self.scale {
            for_chunks(y, h, t > 1, |ti, row| scale_inplace(row, s[ti]));
        }
    }
}

/// An expert's input projections: fused (`experts.gate_up_proj`, `[2 * inter, H]`, gate rows then
/// up rows) or separate (`experts.{e}.gate_proj` / `up_proj`, as transformers saves them).
// One per expert, built once: boxing the fused case would gain nothing.
#[allow(clippy::large_enum_variant)]
pub(crate) enum GateUp<'a> {
    Fused(Lin<'a>),
    Split(Lin<'a>, Lin<'a>),
}

impl GateUp<'_> {
    fn bytes(&self) -> usize {
        match self {
            GateUp::Fused(l) => l.bytes(),
            GateUp::Split(g, u) => g.bytes() + u.bytes(),
        }
    }

    fn lora_active(&self) -> bool {
        match self {
            GateUp::Fused(l) => l.active_lora().is_some(),
            GateUp::Split(g, u) => g.active_lora().is_some() || u.active_lora().is_some(),
        }
    }

    /// Adds the updates of the active LoRAs to `o`, this expert's gate/up outputs for rows `tk`
    /// of `x` (`[t, h]`): `[n, 2 * inter]` when fused, gate `[n, inter]` then up `[n, inter]`
    /// when split.
    fn apply_lora(&self, x: &[f32], h: usize, tk: &[usize], t: usize, o: &mut [f32]) {
        if !self.lora_active() {
            return;
        }
        let n = tk.len();
        let rows: Vec<f32>;
        let xe = if n == t {
            x
        } else {
            rows = tk.iter().flat_map(|&ti| &x[ti * h..(ti + 1) * h]).copied().collect();
            &rows[..]
        };
        match self {
            GateUp::Fused(l) => l.active_lora().unwrap().apply(xe, n, o),
            GateUp::Split(g, u) => {
                let (og, ou) = o.split_at_mut(o.len() / 2);
                for (l, o) in [(g, og), (u, ou)] {
                    if let Some(d) = l.active_lora() {
                        d.apply(xe, n, o);
                    }
                }
            }
        }
    }
}

/// Decode jobs in expert order and the slots to read back in route order.
/// An expert sees each token at most once, even if a route repeats the expert.
pub(crate) struct ExpertRows {
    pub used: Vec<usize>,
    pub tokens: Vec<Vec<usize>>,
    slots: Vec<(usize, usize, usize, f32)>,
}

impl ExpertRows {
    pub fn new(routes: &[Vec<(usize, f32)>]) -> Self {
        let mut used: Vec<usize> = routes.iter().flatten().map(|r| r.0).collect();
        let mut slots = Vec::with_capacity(used.len());
        used.sort_unstable();
        used.dedup();
        let mut tokens = vec![Vec::new(); used.len()];
        for (ti, route) in routes.iter().enumerate() {
            for &(e, weight) in route {
                let group = used.binary_search(&e).unwrap();
                let rows = &mut tokens[group];
                if rows.last() != Some(&ti) {
                    rows.push(ti);
                }
                slots.push((ti, group, rows.len() - 1, weight));
            }
        }
        Self { used, tokens, slots }
    }

    /// Quantized inputs and the index for each expert. Experts reading all
    /// tokens share input 0. Those reading just one token share its gathered
    /// row, including all activation planes and their SIMD layouts.
    pub fn inputs(&self, xa: crate::quant::QAct) -> (Vec<crate::quant::QAct>, Vec<usize>) {
        let t = xa.t;
        let mut xs = Vec::with_capacity(if t == 1 { 1 } else { 1 + self.used.len() });
        xs.push(xa);
        let mut one = if t > 1 { vec![0usize; t] } else { Vec::new() };
        let indices = self
            .tokens
            .iter()
            .map(|rows| {
                if rows.len() == t {
                    return 0;
                }
                if let &[ti] = rows.as_slice() {
                    if one[ti] == 0 {
                        one[ti] = xs.len();
                        xs.push(xs[0].gather_range(ti..ti + 1));
                    }
                    return one[ti];
                }
                xs.push(xs[0].gather(rows));
                xs.len() - 1
            })
            .collect();
        (xs, indices)
    }

    pub fn rows(&self) -> usize {
        self.tokens.iter().map(Vec::len).sum()
    }

    /// One row per token of each active expert, in the order of the jobs.
    /// Lend each job a disjoint part of one reusable layer buffer.
    pub fn outputs<'a>(&self, mut buf: &'a mut [f32], width: usize) -> Vec<&'a mut [f32]> {
        let mut outs = Vec::with_capacity(self.used.len());
        for tk in &self.tokens {
            let (out, rest) = buf.split_at_mut(tk.len() * width);
            outs.push(out);
            buf = rest;
        }
        debug_assert!(buf.is_empty());
        outs
    }

    /// Add experts to each token in the same order as single-token steps.
    pub fn add(&self, outs: &[impl AsRef<[f32]>], y: &mut [f32], h: usize) {
        for &(ti, group, row, weight) in &self.slots {
            axpy(&mut y[ti * h..(ti + 1) * h], weight, &outs[group].as_ref()[row * h..(row + 1) * h]);
        }
    }
}

/// Add the ungated feed-forward experts of a CPU decode or verification
/// pass. Run each projection once across the selected experts. The
/// activation in between is row-local and uses the same precision as two
/// plain calls to `linear`. Return false before touching `y` on fallback.
pub(crate) fn routed_decode(
    up: &[Lin],
    down: &[Lin],
    x: &[f32],
    routes: &[Vec<(usize, f32)>],
    (h, inter): (usize, usize),
    y: &mut [f32],
    act: impl Fn(&mut [f32]) + Sync,
) -> bool {
    use crate::model::{cpu_decode_kernels, linear_batch_q};
    use crate::quant::{ActUse, QActFill, act_planes, quantize_for};
    if !moe_batched() || !inter.is_multiple_of(crate::quant::QBLOCK) {
        return false;
    }
    let batch = ExpertRows::new(routes);
    for (&e, tk) in batch.used.iter().zip(&batch.tokens) {
        for (l, n_out, n_in) in [(&up[e], inter, h), (&down[e], h, inter)] {
            if l.active_lora().is_some()
                || !cpu_decode_kernels(l, n_out, n_in, tk.len())
                || (tk.len() > 1 && !cpu_decode_kernels(l, n_out, n_in, 1))
            {
                return false;
            }
        }
    }
    let np = act_planes(ActUse::Dense);
    let xa = quantize_for(x, routes.len(), h, np, batch.used.iter().map(|&e| up[e].decode_q8k()));
    let (mut xs, input) = batch.inputs(xa);
    let mut a = scratch_local(batch.rows() * inter);
    let mut jobs: Vec<_> = batch
        .used
        .iter()
        .zip(input)
        .zip(batch.outputs(&mut a, inter))
        .map(|((&e, i), out)| (&up[e], i, out))
        .collect();
    linear_batch_q(&xs, &mut jobs);
    drop(jobs);
    xs.clear();

    // One pool pass for all activations, with a distinct quantized input
    // for each expert. Each local row appears once, even for repeated routes.
    let mut rows = Vec::with_capacity(batch.rows());
    let fills: Vec<_> = batch
        .used
        .iter()
        .zip(&batch.tokens)
        .enumerate()
        .map(|(j, (&e, tk))| {
            rows.extend((0..tk.len()).map(|i| (j, i)));
            QActFill::for_matrix(tk.len(), inter, np, down[e].decode_q8k())
        })
        .collect();
    for_chunks(&mut a, inter, true, |r, row| {
        act(row);
        let (j, i) = rows[r];
        let f = &fills[j];
        // SAFETY: task r owns the whole row (j, i). The pool returns
        // before any down projection reads the filled inputs.
        unsafe {
            f.fill(i, 0, row);
            if f.has_k() {
                f.fill_k(i, 0, row);
            }
        }
    });
    recycle_local(a);
    xs.extend(fills.into_iter().map(QActFill::finish));
    let mut buf = scratch_local(batch.rows() * h);
    let mut outs = batch.outputs(&mut buf, h);
    let mut jobs: Vec<_> = batch
        .used
        .iter()
        .zip(&mut outs)
        .enumerate()
        .map(|(i, (&e, out))| (&down[e], i, &mut out[..]))
        .collect();
    linear_batch_q(&xs, &mut jobs);
    batch.add(&outs, y, h);
    recycle_local(buf);
    true
}

/// The routed experts of one layer.
pub(crate) struct Experts<'a> {
    pub gate_up: Vec<GateUp<'a>>, // per expert
    pub down: Vec<Lin<'a>>,       // per expert [H, inter]
    pub top_k: usize,
    pub inter: usize,
    pub act: Act,
    /// Accelerator state (`Backend::upload_moe`), made on first use.
    dev: std::sync::OnceLock<Option<crate::gpu::DeviceWeight>>,
    /// Prefill wraps only the experts a pass routes to, for that pass (as for streamed experts),
    /// rather than keeping all of them wrapped: set for expert sets too large to be wrapped twice
    /// (prefill and the GPU decode plan each wrap what they use).
    pub(crate) wrap_per_pass: std::sync::atomic::AtomicBool,
    /// The rows of a fused gate/up weight alternate (gate `j` at `2j`, up `j` at `2j + 1`:
    /// Inkling-2's `w13_weight`) instead of gate rows then up rows. CPU only.
    pub(crate) interleaved: bool,
}

/// Experts per task of a few-token router ([`router_logits`]).
pub(crate) const ROUTER_CHUNK: usize = 16;

/// Where the tasks of a region write router logits (disjoint chunks).
#[derive(Clone, Copy)]
pub(crate) struct LogitsOut(pub(crate) *mut f32);
unsafe impl Send for LogitsOut {}
unsafe impl Sync for LogitsOut {}

/// Whether [`router_logits`] splits `t` tokens' logits over `ne` experts into chunks of
/// [`ROUTER_CHUNK`] experts ([`router_chunk`]): few tokens (decoding, short verification passes)
/// and whole chunks.
pub(crate) fn router_chunked(t: usize, ne: usize) -> bool {
    t <= 4 && ne.is_multiple_of(ROUTER_CHUNK)
}

/// Chunk `i` of the router logits `[t, ne]` at `out`: `dot(router row e, x row ti)` for the
/// [`ROUTER_CHUNK`] experts of the chunk.
///
/// # Safety
/// `out` holds `t * ne` floats; calls running together take distinct chunks.
pub(crate) unsafe fn router_chunk(router: &[f32], x: &[f32], h: usize, ne: usize, i: usize, out: LogitsOut) {
    let (ti, e0) = (i * ROUTER_CHUNK / ne, i * ROUTER_CHUNK % ne);
    let xr = &x[ti * h..(ti + 1) * h];
    // SAFETY: chunk `i` of the logits, in bounds and this call's alone (the contract).
    let l = unsafe { std::slice::from_raw_parts_mut(out.0.add(i * ROUTER_CHUNK), ROUTER_CHUNK) };
    for (v, w) in l.iter_mut().zip(router[e0 * h..].chunks(h)) {
        *v = dot(w, xr);
    }
}

/// Whether a pass of `t` rows runs the experts on the batch-invariant decode kernels
/// ([`Experts::forward_batched`]): up to [`crate::kernels::decode_max_tokens`] rows (7 unless a
/// speculative decoder or a batched step raised it), as the dense matrices of the same pass do.
/// (Until December 2026 the experts took the prefill GEMM from 8 rows whatever the limit: a
/// batched step of 8 to 15 rows of a mixture of experts then had the decode kernels' sums in
/// its dense matrices and the GEMM's in its experts, 2e-4 from its one-token steps' logits.)
fn decode_rows(t: usize) -> bool {
    t <= crate::kernels::decode_max_tokens()
}

/// `logits[ti * ne + e] = dot(router row e, x row ti)`. A decode step's (a few thousand dot
/// products of the hidden width, 30-50 us on one thread per layer) run in chunks of experts over
/// the pool, prompts a task per token; the same dot products either way, so the same bits.
pub(crate) fn router_logits(router: &[f32], x: &[f32], h: usize, t: usize, logits: &mut [f32]) {
    let ne = logits.len() / t.max(1);
    // With a wide prompt, a unified-memory device can reuse one
    // router tile across many tokens and retain the exact host sums.
    static DEVICE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if t >= 32
        && logits.len().saturating_mul(h) >= 1 << 24
        && let Some(be) = crate::gpu::active()
        && *DEVICE.get_or_init(|| std::env::var("OXINFER_DEVICE_ROUTER").map_or(true, |v| v.trim() != "0"))
        && be.router_logits(router, x, h, t, logits)
    {
        return;
    }
    if router.len() == ne * h && router_chunked(t, ne) {
        let out = LogitsOut(logits.as_mut_ptr());
        // SAFETY: task `i` writes chunk `i` of `logits` alone.
        crate::pool::run(t * ne / ROUTER_CHUNK, &|i| unsafe { router_chunk(router, x, h, ne, i, out) });
        return;
    }
    for_chunks(logits, ne, t > 1, |ti, lg| {
        for (v, w) in lg.iter_mut().zip(router.chunks(h)) {
            *v = dot(w, &x[ti * h..(ti + 1) * h]);
        }
    });
}

/// Pack the comparison score and expert ID together. Selection and
/// sorting now compare integers without chasing indices into a second
/// array. The low word keeps ties in file order, also at the cutoff.
pub(crate) fn top_experts(scores: impl ExactSizeIterator<Item = f32>, k: usize) -> Vec<usize> {
    assert!(u32::try_from(scores.len()).is_ok(), "expert IDs must fit in u32");
    let mut keys: Vec<u64> = scores.enumerate().map(|(i, s)| crate::sampler::score_id_key(s, i as u32)).collect();
    if k < keys.len() {
        keys.select_nth_unstable(k);
        keys.truncate(k);
    }
    keys.sort_unstable();
    keys.into_iter().map(|key| key as u32 as usize).collect()
}

/// Indices and renormalized weights of the top-k experts of one token (softmax over all experts,
/// top k, divided by their sum: the same as a softmax over the k largest logits). Ties go to the
/// lower index.
pub(crate) fn route_top_k(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    route_softmax(logits, k, true)
}

/// The top-k experts of one token (ties to the lower index) and their softmax weights: over
/// the k (`renorm`: [`route_top_k`]), or over all the experts, the k weights then summing to
/// less than 1 (Qwen3 MoE's `norm_topk_prob` false). The GPU kernels' arithmetic: the
/// exponentials of the differences from the largest logit, summed in order (the chosen ones'
/// in their order; all of them in index order).
pub(crate) fn route_softmax(logits: &[f32], k: usize, renorm: bool) -> Vec<(usize, f32)> {
    let idx = top_experts(logits.iter().copied(), k);
    let m = logits[idx[0]];
    let e: Vec<f32> = idx.iter().map(|&i| (logits[i] - m).exp()).collect();
    let s: f32 = if renorm {
        e.iter().sum()
    } else {
        logits.iter().map(|&l| (l - m).exp()).sum()
    };
    idx.into_iter().zip(e).map(|(i, v)| (i, v / s)).collect()
}

/// Sigmoid-scored routing (MiniMax, DeepSeek V3 without expert groups): the k experts with the
/// largest `sigmoid(logit) + bias` (ties to the lower index), weighted by their sigmoid scores
/// renormalized over the k, times `scale`. Sorted by selection score.
pub(crate) fn route_sigmoid(logits: &[f32], bias: &[f32], k: usize, scale: f32) -> Vec<(usize, f32)> {
    let s: Vec<f32> = logits.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect();
    let idx = top_experts(s.iter().zip(&bias[..s.len()]).map(|(s, b)| s + b), k);
    let sum: f32 = idx.iter().map(|&i| s[i]).sum();
    idx.into_iter().map(|i| (i, s[i] / sum * scale)).collect()
}

/// Compact (start, length) segments for routed projection rows, in expert order,
/// and the total number of rows to gather. The same layout works for training.
pub(crate) fn expert_segments(ne: usize, routed: impl Iterator<Item = usize>) -> (Vec<(usize, usize)>, usize) {
    let mut segs = vec![(0usize, 0usize); ne];
    for e in routed {
        segs[e].1 += 1;
    }
    let mut rows = 0;
    for (start, n) in &mut segs {
        *start = rows;
        rows += *n;
    }
    (segs, rows)
}

/// The active LoRA updates over the same segments as [`linear_grouped`]'s base weights.
fn grouped_lora(ls: &[&Lin], segs: &[(usize, usize)], n_out: usize, n_in: usize, x: &GroupedInput, y: &mut [f32]) {
    for (l, &(s0, n)) in ls.iter().zip(segs) {
        if n > 0
            && let Some(d) = l.active_lora()
        {
            d.apply(&x.gathered()[s0 * n_in..(s0 + n) * n_in], n, &mut y[s0 * n_out..(s0 + n) * n_out]);
        }
    }
}

/// `y += a * x`.
fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}

impl<'a> Experts<'a> {
    /// Loads the `n_exp` experts under `ep` (`...experts.`): fused 3D `gate_up_proj` +
    /// `down_proj`, separate 3D `gate_proj` / `up_proj` / `down_proj` (GGUF), or one module per
    /// expert (`{e}.gate_proj.weight`, ...).
    #[allow(clippy::too_many_arguments)]
    pub fn load(files: &'a ModelFiles, ep: &str, n_exp: usize, top_k: usize, mi: usize, h: usize, quant: Quant, act: Act) -> Result<Self> {
        let has = |n: &str| {
            files.has(n)
                || files.has(&format!("{n}.q8"))
                || files.has(&format!("{n}.q4"))
                || files.has(&format!("{n}.scales"))
                || files.has(&format!("{n}_packed"))
        };
        let fused = format!("{ep}gate_up_proj");
        let (gate_up, down) = if has(&fused) {
            (
                load_lin_experts(files, &fused, n_exp, 2 * mi, h, quant)?
                    .into_iter()
                    .map(GateUp::Fused)
                    .collect(),
                load_lin_experts(files, &format!("{ep}down_proj"), n_exp, h, mi, quant)?,
            )
        } else if has(&format!("{ep}gate_proj")) {
            let (gn, un) = (format!("{ep}gate_proj"), format!("{ep}up_proj"));
            let d = load_lin_experts(files, &format!("{ep}down_proj"), n_exp, h, mi, quant)?;
            // MLX 4-bit (`switch_glu`): gate and up fused per expert as they are repacked, so the
            // experts take one input matmul (and the accelerator path) like fused checkpoints.
            if let Some(gu) = files.mlx_q4_experts_fused(&gn, &un, n_exp, mi, h)? {
                files.note_use(&gn, true, false);
                files.note_use(&un, true, false);
                (gu.into_iter().map(|m| GateUp::Fused(Lin::q4(m))).collect(), d)
            } else {
                let g = load_lin_experts(files, &gn, n_exp, mi, h, quant)?;
                let u = load_lin_experts(files, &un, n_exp, mi, h, quant)?;
                (g.into_iter().zip(u).map(|(g, u)| GateUp::Split(g, u)).collect(), d)
            }
        } else {
            // Per-expert modules: `gate_proj` / `up_proj` / `down_proj`, or (MiniMax, Mixtral)
            // `w1` / `w3` / `w2`.
            let names = if has(&format!("{ep}0.w1.weight")) {
                ["w1", "w3", "w2"]
            } else {
                ["gate_proj", "up_proj", "down_proj"]
            };
            let (mut gu, mut d) = (Vec::with_capacity(n_exp), Vec::with_capacity(n_exp));
            for e in 0..n_exp {
                let p = format!("{ep}{e}.");
                gu.push(GateUp::Split(
                    load_lin(files, &format!("{p}{}.weight", names[0]), mi, h, quant)?,
                    load_lin(files, &format!("{p}{}.weight", names[1]), mi, h, quant)?,
                ));
                d.push(load_lin(files, &format!("{p}{}.weight", names[2]), h, mi, quant)?);
            }
            (gu, d)
        };
        Ok(Self {
            gate_up,
            down,
            top_k,
            inter: mi,
            act,
            dev: std::sync::OnceLock::new(),
            wrap_per_pass: std::sync::atomic::AtomicBool::new(false),
            interleaved: false,
        })
    }

    /// Experts with fused gate/up weights (`[2 * inter, H]` each: gate rows, then up rows).
    pub fn fused(gate_up: Vec<Lin<'a>>, down: Vec<Lin<'a>>, top_k: usize, mi: usize, act: Act) -> Self {
        Self {
            interleaved: false,
            ..Self::interleaved(gate_up, down, top_k, mi, act)
        }
    }

    /// Experts whose fused gate/up weights (`[2 * inter, H]` each) have their rows interleaved.
    pub fn interleaved(gate_up: Vec<Lin<'a>>, down: Vec<Lin<'a>>, top_k: usize, mi: usize, act: Act) -> Self {
        Self {
            gate_up: gate_up.into_iter().map(GateUp::Fused).collect(),
            down,
            top_k,
            inter: mi,
            act,
            dev: std::sync::OnceLock::new(),
            wrap_per_pass: std::sync::atomic::AtomicBool::new(false),
            interleaved: true,
        }
    }

    /// A fused gate/up output row as gate values then up values.
    fn gate_then_up(&self, r: &mut [f32]) {
        if self.interleaved {
            let (t, mi) = (r.to_vec(), r.len() / 2);
            for j in 0..mi {
                (r[j], r[mi + j]) = (t[2 * j], t[2 * j + 1]);
            }
        }
    }

    pub fn n_experts(&self) -> usize {
        self.down.len()
    }

    /// Whether some expert has a LoRA that is switched on.
    fn lora_active(&self) -> bool {
        self.down.iter().any(|l| l.active_lora().is_some()) || self.gate_up.iter().any(GateUp::lora_active)
    }

    /// Weight bytes one token reads (top_k experts).
    pub fn bytes_per_token(&self) -> usize {
        // (No experts: the dense first layer of ERNIE 5.5.)
        self.top_k * self.gate_up.first().map_or(0, |g| g.bytes() + self.down[0].bytes())
    }

    /// The weights of each expert.
    pub fn lins(&self) -> Vec<Vec<&Lin<'a>>> {
        self.gate_up
            .iter()
            .zip(&self.down)
            .map(|(g, d)| match g {
                GateUp::Fused(l) => vec![l, d],
                GateUp::Split(a, b) => vec![a, b, d],
            })
            .collect()
    }

    /// The memory of each expert (`Lin::mem_ranges`), for streaming them on demand.
    pub fn ranges(&self) -> Vec<Vec<(usize, usize)>> {
        self.lins()
            .iter()
            .map(|e| e.iter().flat_map(|l| l.mem_ranges()).collect())
            .collect()
    }

    /// The length of pass from which an accelerator that copies a pass's experts to itself
    /// takes them in every block (`Backend::moe_transient_min_rows` rows for each expert of the
    /// set, which is the most a pass routes to): None without such an accelerator, with the
    /// offload off, and for experts it keeps resident or leaves to the CPU. An estimate, for the
    /// kernels of what stays on the CPU in such a pass: the backend may still refuse the copies.
    pub(crate) fn device_copies_from(&self) -> Option<usize> {
        let be = crate::gpu::active()?;
        if !crate::gpu::moe_offload() || !self.act.on_device() || self.lora_active() || self.interleaved {
            return None;
        }
        let transient = self.wrap_per_pass.load(std::sync::atomic::Ordering::Relaxed)
            || self.down.iter().any(|l| l.is_transient())
            || self.gate_up.iter().any(|g| match g {
                GateUp::Fused(l) => l.is_transient(),
                GateUp::Split(a, b) => a.is_transient() || b.is_transient(),
            });
        let w = match self.gate_up.first()? {
            GateUp::Fused(l) | GateUp::Split(l, _) => l.as_ref(),
        };
        let rows = be.moe_transient_min_rows(&w);
        (transient && rows > 0 && self.top_k > 0).then(|| (rows * self.n_experts()).div_ceil(self.top_k))
    }

    /// A resident bank can submit a single decode token. Once the upload
    /// is known to be unsupported, keep CPU batching intact on every step.
    fn device_decode(&self) -> bool {
        crate::gpu::active().is_some_and(|be| be.moe_decode())
            && self.dev.get().is_none_or(Option::is_some)
            && !self.interleaved
            && self.act.on_device()
            && !self.lora_active()
            && !self.wrap_per_pass.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The routed experts on the active accelerator (`Backend::moe`), if it takes them: fused
    /// or split gate/up weights. Most backends take only prefill-sized passes.
    fn forward_device(
        &self,
        x: &[f32],
        t: usize,
        h: usize,
        routes: &[Vec<(usize, f32)>],
        y: &mut [f32],
        shared: &mut Option<&Shared>,
    ) -> bool {
        let mi = self.inter;
        let Some(be) = crate::gpu::active() else {
            return false;
        };
        // The accelerator runs gate/up, the activation and down in one submission, which leaves
        // no place for a side path: experts with an active LoRA run on the CPU.
        if !(be.moe_decode() || be.wants(2 * mi, h, t * self.top_k)) || !self.act.on_device() || self.lora_active() || self.interleaved {
            return false;
        }
        let act = self.act;
        // The weights of experts `ids`: fused or split gate/up (one form for all), and down.
        let refs = |ids: &mut dyn Iterator<Item = usize>| {
            let mut gu = Vec::with_capacity(self.gate_up.len());
            let mut up = Vec::with_capacity(self.gate_up.len());
            let mut down = Vec::with_capacity(self.gate_up.len());
            for e in ids {
                down.push(self.down[e].as_ref());
                match &self.gate_up[e] {
                    GateUp::Fused(l) => gu.push(l.as_ref()),
                    GateUp::Split(a, b) => {
                        gu.push(a.as_ref());
                        up.push(b.as_ref());
                    }
                }
            }
            (up.is_empty() || up.len() == gu.len()).then_some((gu, up, down))
        };
        // Streamed experts keep no device state between calls (see `Lin::set_transient_device`):
        // a prefill pass wraps the experts it routes to for its own submission, which reads them
        // in place. Only those: a wrapped page must be in memory while the submission runs, so
        // wrapping the others would read every expert of the layer from storage.
        if self.wrap_per_pass.load(std::sync::atomic::Ordering::Relaxed)
            || self.down.iter().any(|l| l.is_transient())
            || self.gate_up.iter().any(|g| match g {
                GateUp::Fused(l) => l.is_transient(),
                GateUp::Split(a, b) => a.is_transient() || b.is_transient(),
            })
        {
            let mut used: Vec<usize> = routes.iter().flatten().map(|r| r.0).collect();
            used.sort_unstable();
            used.dedup();
            let Some((gu, up, down)) = refs(&mut used.iter().copied()) else {
                return false;
            };
            if t * self.top_k < be.moe_transient_min_rows(&gu[0]) * used.len() {
                return false;
            }
            let Some(dev) = be.upload_moe_transient(&gu, (!up.is_empty()).then_some(&up[..]), &down, h, mi, act) else {
                return false;
            };
            let local: Vec<Vec<(usize, f32)>> = routes
                .iter()
                .map(|r| r.iter().map(|&(e, w)| (used.binary_search(&e).unwrap(), w)).collect())
                .collect();
            if let Some(s) = shared.take() {
                s.forward(x, t, h, y);
            }
            let _timer = prof::start(Cat::Matmul);
            return be.moe(x, t, h, mi, &local, &dev, y);
        }
        let dev = self.dev.get_or_init(|| {
            let (gu, up, down) = refs(&mut (0..self.down.len()))?;
            be.upload_moe(&gu, (!up.is_empty()).then_some(&up[..]), &down, h, mi, act)
        });
        let Some(dev) = dev else {
            return false;
        };
        if let Some(s) = shared.take() {
            s.forward(x, t, h, y);
        }
        let _timer = prof::start(Cat::Matmul);
        be.moe(x, t, h, mi, routes, dev, y)
    }

    /// Decode and short passes (speculative verification) on the CPU decode kernels with each
    /// stage of every chosen expert in one parallel region: `x` is quantized once and each
    /// expert gets the rows of its tokens (the expert -> tokens grouping is built once for gate,
    /// up and down), then all gate/up matmuls run as one batch, then all down matmuls (their
    /// inputs quantized together), the shared expert's in the same batches. Every row is
    /// bit-identical to running the experts one at a time (activations are quantized per row,
    /// and the decode kernels are batch-invariant). The update of an active LoRA is added per
    /// expert after each batch, from the float rows that expert read (as the per-expert path
    /// does, so the two still agree bit for bit). [`Self::batch`] has checked all the
    /// selected matrices take the CPU decode kernels.
    #[allow(clippy::too_many_arguments)]
    fn forward_batched(
        &self,
        x: &[f32],
        t: usize,
        h: usize,
        batch: &ExpertRows,
        y: &mut [f32],
        hook: Option<&crate::intervene::NeuronHook>,
        shared: Option<&Shared>,
        extra: Option<Extra>,
    ) {
        use crate::intervene::Target;
        use crate::model::linear_batch_q;
        let mi = self.inter;
        let (used, toks) = (&batch.used, &batch.tokens);
        let routed = used.iter().flat_map(|&e| match &self.gate_up[e] {
            GateUp::Fused(l) => [l, l],
            GateUp::Split(g, u) => [g, u],
        });
        let all = routed.chain(shared.into_iter().flat_map(|s| [s.gate, s.up]));
        let np = crate::quant::act_planes(crate::quant::ActUse::ExpertIn);
        let xa = crate::quant::quantize_for(x, t, h, np, all.map(Lin::decode_q8k));
        let (mut xs, input) = batch.inputs(xa);
        // The extra matmul's input (see `Extra`), last.
        let ex_i = xs.len();
        let mut extra = extra.map(|(l, q, y)| {
            xs.push(q);
            (l, y)
        });
        // Gate / up, activation and quantization for the down projections in one region (with
        // the extra matmul), when nothing has to see the float activations in between: the
        // same rows as below, so the same bits.
        let total = batch.rows();
        // (A shared expert joins them when it is as wide, with the same activation: its rows
        // come after the routed experts', as below.)
        let shared_fits = shared.is_none_or(|s| {
            s.inter == mi && s.act == self.act && s.hook.is_none() && [s.gate, s.up, s.down].iter().all(|l| l.active_lora().is_none())
        });
        if hook.is_none()
            && shared_fits
            && !self.interleaved
            && !used
                .iter()
                .any(|&e| self.down[e].active_lora().is_some() || self.gate_up[e].lora_active())
        {
            let mut glu: Vec<_> = used
                .iter()
                .zip(&input)
                .map(|(&e, &i)| match &self.gate_up[e] {
                    GateUp::Fused(l) => (l, 0, l, mi, i, &self.down[e]),
                    GateUp::Split(g, u) => (g, 0, u, 0, i, &self.down[e]),
                })
                .collect();
            if let Some(s) = shared {
                glu.push((s.gate, 0, s.up, 0, 0, s.down));
            }
            let mut plain: Vec<(&Lin, usize, &mut [f32])> = Vec::new();
            if let Some((l, ey)) = extra.as_mut() {
                plain.push((*l, ex_i, &mut **ey));
            }
            if let Some(aq) = crate::model::linear_glu_batch_q(&xs, &glu, mi, self.act, &mut plain, None) {
                drop(plain);
                return self.down_batched(&aq, batch, t, h, y, shared);
            }
        }
        if let Some((l, ey)) = extra {
            linear_batch_q(&xs, &mut [(l, ex_i, ey)]);
        }
        // Gate/up: per expert [n, 2 mi] (fused: rows of gate then up) or gate [n, mi] then up [n, mi].
        let mut gu_buf = scratch_local(total * 2 * mi);
        let mut gu = batch.outputs(&mut gu_buf, 2 * mi);
        // The shared expert's gate then up ([t, inter] each).
        let mut sgu = vec![0f32; shared.map_or(0, |s| 2 * t * s.inter)];
        let mut jobs: Vec<(&Lin, usize, &mut [f32])> = Vec::with_capacity(2 * used.len() + 2);
        if let Some(s) = shared {
            let (g, u) = sgu.split_at_mut(t * s.inter);
            jobs.push((s.gate, 0, g));
            jobs.push((s.up, 0, u));
        }
        for ((&e, &i), o) in used.iter().zip(&input).zip(gu.iter_mut()) {
            match &self.gate_up[e] {
                GateUp::Fused(l) => jobs.push((l, i, &mut o[..])),
                GateUp::Split(g, u) => {
                    let half = o.len() / 2;
                    let (og, ou) = o.split_at_mut(half);
                    jobs.push((g, i, og));
                    jobs.push((u, i, ou));
                }
            }
        }
        linear_batch_q(&xs, &mut jobs);
        drop(jobs);
        // LoRA updates of the input projections, from the float rows each expert read.
        if let Some(s) = shared {
            let (g, u) = sgu.split_at_mut(t * s.inter);
            for (l, o) in [(s.gate, g), (s.up, u)] {
                if let Some(d) = l.active_lora() {
                    d.apply(x, t, o);
                }
            }
        }
        for ((&e, tk), o) in used.iter().zip(toks).zip(gu.iter_mut()) {
            self.gate_up[e].apply_lora(x, h, tk, t, o);
        }
        // Activations of all experts, one after another ([sum n, mi]), and the shared expert's,
        // in one parallel region (a task per expert, each the elementwise steps of `Act::apply`).
        let mut a = vec![0f32; total * mi];
        let offs: Vec<usize> = toks
            .iter()
            .scan(0, |r, tk| {
                let o = *r;
                *r += tk.len();
                Some(o)
            })
            .collect();
        {
            /// Disjoint rows of the buffers below, one task each.
            #[derive(Clone, Copy)]
            struct Rows(*mut f32);
            unsafe impl Send for Rows {}
            unsafe impl Sync for Rows {}
            let ap = Rows(a.as_mut_ptr());
            let gp: Vec<Rows> = gu.iter_mut().map(|v| Rows(v.as_mut_ptr())).collect();
            let sp = Rows(sgu.as_mut_ptr());
            let ne = used.len();
            crate::pool::run(ne + usize::from(shared.is_some()), &|j| {
                // SAFETY: task `j` alone touches expert `j`'s rows of `gu` and `a` (or the shared
                // expert's of `sgu`), which outlive the region.
                let rows = |p: Rows, off: usize, len: usize| unsafe { std::slice::from_raw_parts_mut(p.0.add(off), len) };
                if j == ne {
                    let s = shared.expect("shared expert task");
                    let n = t * s.inter;
                    let (g, u) = rows(sp, 0, 2 * n).split_at_mut(n);
                    s.act.apply_serial(g, u);
                    return;
                }
                let n = toks[j].len();
                let ae = rows(ap, offs[j] * mi, n * mi);
                let gu = rows(gp[j], 0, n * 2 * mi);
                match &self.gate_up[used[j]] {
                    GateUp::Fused(_) => {
                        for (ar, r) in ae.chunks_mut(mi).zip(gu.chunks_mut(2 * mi)) {
                            self.gate_then_up(r);
                            let (g, u) = r.split_at_mut(mi);
                            self.act.apply_serial(g, u);
                            ar.copy_from_slice(g);
                        }
                    }
                    GateUp::Split(..) => {
                        let (g, u) = gu.split_at_mut(n * mi);
                        self.act.apply_serial(g, u);
                        ae.copy_from_slice(g);
                    }
                }
            });
        }
        if let Some(k) = hook {
            for ((&e, tk), &o) in used.iter().zip(toks).zip(&offs) {
                k.apply_rows(Target::Expert(e), &mut a[o * mi..(o + tk.len()) * mi], mi, tk);
            }
        }
        drop(gu);
        recycle_local(gu_buf);
        if let Some(s) = shared {
            if let Some(k) = s.hook {
                k.apply(Target::Shared, &mut sgu[..t * s.inter], s.inter);
            }
            sgu.truncate(t * s.inter);
        }
        // Down: the activations quantized together (the shared expert's too when it has the
        // routed experts' width), then split per expert.
        let same = shared.is_some_and(|s| s.inter == mi);
        if same {
            a.extend_from_slice(&sgu);
        }
        let np = crate::quant::act_planes(crate::quant::ActUse::ExpertDown);
        let routed = used.iter().map(|&e| &self.down[e]);
        let all = routed.chain(shared.filter(|_| same).map(|s| s.down));
        let aq = crate::quant::quantize_for(&a, a.len() / mi, mi, np, all.map(Lin::decode_q8k));
        let mut row = 0;
        let mut xs: Vec<crate::quant::QAct> = toks
            .iter()
            .map(|tk| {
                let g = aq.gather_range(row..row + tk.len());
                row += tk.len();
                g
            })
            .collect();
        if let Some(s) = shared {
            xs.push(if same {
                aq.gather_range(total..total + t)
            } else {
                crate::quant::quantize_for(&sgu, t, s.inter, np, std::iter::once(s.down.decode_q8k()))
            });
        }
        let mut buf = scratch_local(batch.rows() * h);
        let mut outs = batch.outputs(&mut buf, h);
        let mut jobs: Vec<(&Lin, usize, &mut [f32])> = used
            .iter()
            .zip(outs.iter_mut())
            .enumerate()
            .map(|(i, (&e, o))| (&self.down[e], i, &mut o[..]))
            .collect();
        if let Some(s) = shared {
            jobs.push((s.down, used.len(), &mut *y));
        }
        linear_batch_q(&xs, &mut jobs);
        drop(jobs);
        // LoRA updates of the output projections, from the float activations.
        let mut row = 0;
        for ((&e, tk), o) in used.iter().zip(toks).zip(outs.iter_mut()) {
            let n = tk.len();
            if let Some(d) = self.down[e].active_lora() {
                d.apply(&a[row * mi..(row + n) * mi], n, o);
            }
            row += n;
        }
        if let Some(s) = shared {
            if let Some(d) = s.down.active_lora() {
                d.apply(&sgu, t, y);
            }
            s.apply_scale(t, h, y);
        }
        batch.add(&outs, y, h);
        recycle_local(buf);
    }

    /// Group selected rows once for all projections. A job that needs float
    /// weights or a device takes the regular per-expert path instead.
    fn batch(&self, t: usize, h: usize, routes: &[Vec<(usize, f32)>], shared: Option<&Shared>) -> Option<ExpertRows> {
        use crate::model::cpu_decode_kernels;
        let mi = self.inter;
        let batch = ExpertRows::new(routes);
        let mut ok = shared.is_none_or(|s| {
            let si = s.inter;
            cpu_decode_kernels(s.gate, si, h, t) && cpu_decode_kernels(s.up, si, h, t) && cpu_decode_kernels(s.down, h, si, t)
        });
        for (&e, tk) in batch.used.iter().zip(&batch.tokens) {
            let n = tk.len();
            ok &= match &self.gate_up[e] {
                GateUp::Fused(l) => cpu_decode_kernels(l, 2 * mi, h, n),
                GateUp::Split(g, u) => cpu_decode_kernels(g, mi, h, n) && cpu_decode_kernels(u, mi, h, n),
            } && cpu_decode_kernels(&self.down[e], h, mi, n);
        }
        ok.then_some(batch)
    }

    /// The fused gate/up stage filled the down projections' inputs directly,
    /// in expert order followed by the shared expert, if any.
    fn down_batched(&self, xs: &[crate::quant::QAct], batch: &ExpertRows, t: usize, h: usize, y: &mut [f32], shared: Option<&Shared>) {
        let used = &batch.used;
        debug_assert_eq!(xs.len(), used.len() + usize::from(shared.is_some()));
        let mut buf = scratch_local(batch.rows() * h);
        let mut outs = batch.outputs(&mut buf, h);
        let mut jobs: Vec<(&Lin, usize, &mut [f32])> = used
            .iter()
            .zip(outs.iter_mut())
            .enumerate()
            .map(|(i, (&e, o))| (&self.down[e], i, &mut o[..]))
            .collect();
        // The shared expert writes `y` first (the routed experts add to it).
        if let Some(s) = shared {
            jobs.push((s.down, used.len(), &mut *y));
        }
        crate::model::linear_batch_q(xs, &mut jobs);
        drop(jobs);
        if let Some(s) = shared {
            s.apply_scale(t, h, y);
        }
        batch.add(&outs, y, h);
        recycle_local(buf);
    }

    /// [`Experts::forward`] of a decode step (or a short pass) with one more matmul of its own
    /// input run in the experts' first parallel region (`(weight, quantized input, output)`:
    /// a dense MLP's down projection beside the experts, as Gemma 4 26B-A4B has). The extra
    /// output is the same as [`crate::model::linear_batch_q`]'s, whichever path runs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_extra(
        &self,
        x: &[f32],
        t: usize,
        h: usize,
        routes: &[Vec<(usize, f32)>],
        y: &mut [f32],
        need: NeedExperts,
        hook: Option<&crate::intervene::NeuronHook>,
        extra: Extra,
    ) {
        if need.is_none()
            && decode_rows(t)
            && (hook.is_some() || !self.device_decode())
            && crate::kernels::moe_batched()
            && let Some(batch) = self.batch(t, h, routes, None)
        {
            self.forward_batched(x, t, h, &batch, y, hook, None, Some(extra));
            return;
        }
        let (l, q, ey) = extra;
        crate::model::linear_batch_q(std::slice::from_ref(&q), &mut [(l, 0, ey)]);
        self.forward(x, t, h, routes, y, need, hook, None);
    }

    /// Adds the routed experts' output to `y` (`[t, H]`): token `i` of `x` goes through the
    /// experts `routes[i]` lists (expert, weight). `need` is told the experts used before they run
    /// (weight streaming reads them on demand).
    /// `hook`: neuron edits (routed experts' activations; they keep the experts on the CPU).
    /// `shared`: a shared expert, which then writes `y` first (the routed experts add to it).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        x: &[f32],
        t: usize,
        h: usize,
        routes: &[Vec<(usize, f32)>],
        y: &mut [f32],
        need: NeedExperts,
        hook: Option<&crate::intervene::NeuronHook>,
        shared: Option<&Shared>,
    ) {
        use crate::intervene::Target;
        let hook = hook.filter(|k| k.experts());
        if let Some(need) = need {
            let mut used: Vec<usize> = routes.iter().flatten().map(|r| r.0).collect();
            used.sort_unstable();
            used.dedup();
            let _p = prof::phase(9, "expert reads");
            need(&used);
        }
        let mi = self.inter;
        let act = self.act;
        // Delay the shared projection until we have resident weights.
        // On upload failure it can still run with the routed CPU batch.
        let mut shared = shared;
        if (t < TN || decode_rows(t))
            && hook.is_none()
            && need.is_none()
            && self.device_decode()
            && self.forward_device(x, t, h, routes, y, &mut shared)
        {
            return;
        }
        if decode_rows(t)
            && crate::kernels::moe_batched()
            && let Some(batch) = self.batch(t, h, routes, shared)
        {
            self.forward_batched(x, t, h, &batch, y, hook, shared, None);
            return;
        }
        if let Some(s) = shared {
            s.forward(x, t, h, y);
        }
        if t == 1 {
            // Decode: every chosen expert sees the same row, so the gate/up matmuls run as one batch.
            let r = &routes[0];
            let mut gu = vec![vec![0f32; 2 * mi]; r.len()];
            let mut jobs: Vec<(&Lin, usize, &mut [f32])> = Vec::with_capacity(2 * r.len());
            for (&(e, _), o) in r.iter().zip(gu.iter_mut()) {
                match &self.gate_up[e] {
                    GateUp::Fused(l) => jobs.push((l, 2 * mi, &mut o[..])),
                    GateUp::Split(g, u) => {
                        let (og, ou) = o.split_at_mut(mi);
                        jobs.push((g, mi, og));
                        jobs.push((u, mi, ou));
                    }
                }
            }
            linear_multi(&mut jobs, h, x, 1);
            let mut o = vec![0f32; h];
            for (&(e, w), gu) in r.iter().zip(gu.iter_mut()) {
                self.gate_then_up(gu);
                let (g, u) = gu.split_at_mut(mi);
                act.apply(g, u);
                if let Some(k) = hook {
                    k.apply(Target::Expert(e), g, mi);
                }
                linear(&self.down[e], h, mi, g, 1, &mut o);
                axpy(y, w, &o);
            }
            return;
        }
        if t < TN || decode_rows(t) {
            // Short passes and batched steps where the caller raised the decode limit.
            // Keep each expert on the same kernels as the dense projections, including
            // when batching is off or a projection needs the per-expert path.
            let mut used: Vec<usize> = routes.iter().flatten().map(|r| r.0).collect();
            used.sort_unstable();
            used.dedup();
            let mut outs: Vec<(Vec<usize>, Vec<f32>)> = Vec::with_capacity(used.len());
            for &e in &used {
                let toks: Vec<usize> = (0..t).filter(|&ti| routes[ti].iter().any(|r| r.0 == e)).collect();
                let n = toks.len();
                let mut xs = vec![0f32; n * h];
                for (row, &ti) in xs.chunks_mut(h).zip(&toks) {
                    row.copy_from_slice(&x[ti * h..(ti + 1) * h]);
                }
                let mut a = vec![0f32; n * mi];
                match &self.gate_up[e] {
                    GateUp::Fused(l) => {
                        let mut gu = vec![0f32; n * 2 * mi];
                        linear(l, 2 * mi, h, &xs, n, &mut gu);
                        for (ar, r) in a.chunks_mut(mi).zip(gu.chunks_mut(2 * mi)) {
                            self.gate_then_up(r);
                            let (g, u) = r.split_at_mut(mi);
                            act.apply(g, u);
                            ar.copy_from_slice(g);
                        }
                    }
                    GateUp::Split(g, u) => {
                        let mut ub = vec![0f32; n * mi];
                        linear_multi(&mut [(g, mi, &mut a[..]), (u, mi, &mut ub[..])], h, &xs, n);
                        act.apply(&mut a, &mut ub);
                    }
                }
                if let Some(k) = hook {
                    k.apply_rows(Target::Expert(e), &mut a, mi, &toks);
                }
                let mut o = vec![0f32; n * h];
                linear(&self.down[e], h, mi, &a, n, &mut o);
                outs.push((toks, o));
            }
            for (ti, r) in routes.iter().enumerate() {
                let yr = &mut y[ti * h..(ti + 1) * h];
                for &(e, w) in r {
                    let (toks, o) = &outs[used.binary_search(&e).unwrap()];
                    let i = toks.iter().position(|&x| x == ti).unwrap();
                    axpy(yr, w, &o[i * h..(i + 1) * h]);
                }
            }
            return;
        }
        // Prefill on an accelerator: all routed experts in one submission (gather, grouped
        // gate/up GEMM, activation, grouped down GEMM, weighted combination).
        if hook.is_none() && self.forward_device(x, t, h, routes, y, &mut None) {
            return;
        }
        // Prefill: gather each expert's tokens into one compact segment and
        // run all experts as one grouped matmul.
        let ne = self.n_experts();
        let (segs, rows) = expert_segments(ne, routes.iter().flatten().map(|r| r.0));
        // Row of each (token, k) in the gathered input, and the token of each gathered row.
        let mut fill: Vec<usize> = segs.iter().map(|s| s.0).collect();
        let mut src = vec![0usize; rows];
        let slot: Vec<Vec<(usize, f32)>> = routes
            .iter()
            .enumerate()
            .map(|(ti, r)| {
                r.iter()
                    .map(|&(e, w)| {
                        let i = fill[e];
                        fill[e] += 1;
                        src[i] = ti;
                        (i, w)
                    })
                    .collect()
            })
            .collect();
        // The megabytes of a chunk's gathered rows and outputs are buffers of the pass, reused
        // from one layer to the next (`kernels::Scratch`: each is written whole below).
        use crate::kernels::Scratch;
        let xs = GroupedInput::routed(x, h, &src);
        let mut a = Scratch::new(rows * mi);
        match &self.gate_up[0] {
            GateUp::Fused(_) => {
                let ls: Vec<&Lin> = self
                    .gate_up
                    .iter()
                    .map(|g| if let GateUp::Fused(l) = g { l } else { unreachable!() })
                    .collect();
                let mut gu = Scratch::new(rows * 2 * mi);
                crate::model::linear_grouped_projections([&ls], &segs, 2 * mi, h, &xs, [&mut gu]);
                grouped_lora(&ls, &segs, 2 * mi, h, &xs, &mut gu);
                for_chunks(&mut a, mi, true, |i, ar| {
                    let r = &gu[i * 2 * mi..(i + 1) * 2 * mi];
                    if self.interleaved {
                        for (o, gu) in ar.iter_mut().zip(r.as_chunks::<2>().0) {
                            *o = act.scalar(gu[0], gu[1]);
                        }
                        return;
                    }
                    for ((o, &g), &u) in ar.iter_mut().zip(&r[..mi]).zip(&r[mi..]) {
                        *o = act.scalar(g, u);
                    }
                });
            }
            GateUp::Split(..) => {
                let (gs, us): (Vec<&Lin>, Vec<&Lin>) = self
                    .gate_up
                    .iter()
                    .map(|g| if let GateUp::Split(g, u) = g { (g, u) } else { unreachable!() })
                    .unzip();
                let mut u = Scratch::new(rows * mi);
                crate::model::linear_grouped_projections([&gs, &us], &segs, mi, h, &xs, [&mut a, &mut u]);
                grouped_lora(&gs, &segs, mi, h, &xs, &mut a);
                grouped_lora(&us, &segs, mi, h, &xs, &mut u);
                act.apply(&mut a, &mut u);
            }
        }
        if let Some(k) = hook {
            for (e, &(s0, len)) in segs.iter().enumerate() {
                if k.edits(Target::Expert(e)) {
                    k.apply_rows(Target::Expert(e), &mut a[s0 * mi..(s0 + len) * mi], mi, &src[s0..s0 + len]);
                }
            }
        }
        let ds: Vec<&Lin> = self.down.iter().collect();
        drop(xs);
        let mut o = Scratch::new(rows * h);
        linear_grouped(&ds, &segs, h, mi, &a, &mut o);
        grouped_lora(&ds, &segs, h, mi, &GroupedInput::Contiguous(&a), &mut o);
        for_chunks(y, h, true, |ti, yr| {
            for &(i, w) in &slot[ti] {
                axpy(yr, w, &o[i * h..(i + 1) * h]);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml::{GgmlType, GgufMatrix, random_blocks};

    #[test]
    fn ungated_experts_match_independent_steps() {
        crate::pool::init(3);
        let (h, inter) = (512, 256);
        let mut seed = 11u64;
        let mut lin = |kind: GgmlType, no: usize, ni: usize| {
            let b = random_blocks(kind, no * ni / kind.block_size(), &mut seed);
            Lin::gguf(GgufMatrix::from_bytes(kind, &b, no, ni).unwrap())
        };
        let kinds = [GgmlType::Q4_K, GgmlType::Q8_0, GgmlType::Q6_K];
        let up = kinds.map(|k| lin(k, inter, h));
        let down = kinds.map(|k| lin(k, h, inter));
        let routes = [
            vec![(1, 0.5), (0, 0.25), (1, 0.25)],
            vec![(0, 0.5), (2, 0.125)],
            vec![(1, 0.2), (2, 0.5)],
            vec![(2, 1.0)],
            vec![],
        ];
        let x: Vec<_> = (0..h * routes.len()).map(|_| lcg(&mut seed)).collect();
        let act = |row: &mut [f32]| {
            for x in row {
                let a = x.clamp(0.0, 4.0);
                *x = a * a;
            }
        };
        for planes in 1..=3 {
            let _planes = crate::quant::act_planes_scope(crate::quant::ActPlanes::all(planes));
            let mut want = vec![0.1; x.len()];
            let mut got = want.clone();
            let mut a = vec![0.0; inter];
            let mut out = vec![0.0; h];
            for ((route, xr), y) in routes.iter().zip(x.chunks(h)).zip(want.chunks_mut(h)) {
                for &(e, w) in route {
                    linear(&up[e], inter, h, xr, 1, &mut a);
                    act(&mut a);
                    linear(&down[e], h, inter, &a, 1, &mut out);
                    axpy(y, w, &out);
                }
            }
            set_moe_batched(false);
            assert!(!routed_decode(&up, &down, &x, &routes, (h, inter), &mut got, act));
            set_moe_batched(true);
            assert!(routed_decode(&up, &down, &x, &routes, (h, inter), &mut got, act));
            assert!(got == want, "{planes} activation planes");
        }
    }

    #[test]
    fn expert_rows_share_inputs_and_restore_route_order() {
        let routes = [
            vec![(9, 1.0), (2, 1.0), (5, 1.0), (8, 0.25), (8, 0.5)],
            vec![(4, 0.5), (5, 2.0)],
            vec![(5, 0.5), (4, 1.0)],
        ];
        let batch = ExpertRows::new(&routes);
        assert_eq!(batch.used, [2, 4, 5, 8, 9]);
        assert_eq!(batch.tokens, [vec![0], vec![1, 2], vec![0, 1, 2], vec![0], vec![0]]);
        let (xs, input) = batch.inputs(crate::quant::quantize_act(&[0.5; 96], 3, 32));
        assert_eq!(xs.len(), 3);
        assert_eq!(input, [1, 2, 0, 1, 1]);
        // The large terms cancel before the small terms are added.
        let mut rows = [-1e20, 4.0, 8.0, 3.0, 2.0, 4.0, 4.0, 1e20];
        assert_eq!(batch.rows(), rows.len());
        let out = batch.outputs(&mut rows, 1);
        let mut y = [0.0; 3];
        batch.add(&out, &mut y, 1);
        assert_eq!(y, [6.0, 6.0, 10.0]);
    }

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    #[test]
    fn expert_selection_matches_total_order_at_ties_and_extremes() {
        let mut seed = 13u64;
        let special = [
            f32::NAN,
            f32::INFINITY,
            -0.0,
            f32::NEG_INFINITY,
            0.0,
            -f32::NAN,
            f32::from_bits(0x7fc0_1234),
            -1.0,
        ];
        for n in [1, 16, 33, 128, 512, 1024] {
            for round in 0..8 {
                let scores: Vec<f32> = (0..n)
                    .map(|i| match round {
                        0 => 0.0,
                        1 => special[i % special.len()],
                        _ => (16.0 * lcg(&mut seed)).round(),
                    })
                    .collect();
                let mut want: Vec<_> = (0..n).collect();
                want.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
                for k in [0, 1, 6, 8, 10, 16, n, n + 1] {
                    assert_eq!(top_experts(scores.iter().copied(), k), want[..k.min(n)]);
                }
            }
        }
    }

    #[test]
    fn sigmoid_routes_preserve_weight_bits_in_selection_order() {
        let mut seed = 123u64;
        for (n, k) in [(5, 5), (16, 4), (128, 8), (512, 10), (1024, 16)] {
            let logits: Vec<f32> = (0..n).map(|_| (8.0 * lcg(&mut seed)).round()).collect();
            let bias: Vec<f32> = (0..n).map(|_| (3.0 * lcg(&mut seed)).round() / 10.0).collect();
            let scores: Vec<f32> = logits.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect();
            let mut ids: Vec<_> = (0..n).collect();
            ids.sort_by(|&a, &b| (scores[b] + bias[b]).total_cmp(&(scores[a] + bias[a])));
            ids.truncate(k);
            let sum: f32 = ids.iter().map(|&i| scores[i]).sum();
            let routes = route_sigmoid(&logits, &bias, k, 3.16);
            assert_eq!(routes.len(), k);
            for ((id, weight), i) in routes.into_iter().zip(ids) {
                assert_eq!(id, i);
                assert_eq!(weight.to_bits(), (scores[i] / sum * 3.16).to_bits());
            }
        }
    }

    /// Softmax routing picks the same experts either way; renormalized, their weights are the
    /// softmax over the k; not, the softmax over all the logits (in float64 here), summing to
    /// less than 1.
    #[test]
    fn route_softmax_without_renormalization() {
        let mut seed = 7u64;
        for (n, k) in [(16, 4), (128, 8), (5, 5)] {
            let l: Vec<f32> = (0..n).map(|_| 4.0 * lcg(&mut seed)).collect();
            let (a, b) = (route_softmax(&l, k, true), route_softmax(&l, k, false));
            assert_eq!(a.iter().map(|r| r.0).collect::<Vec<_>>(), b.iter().map(|r| r.0).collect::<Vec<_>>());
            assert_eq!(a, route_top_k(&l, k));
            let all: f64 = l.iter().map(|&v| (v as f64).exp()).sum();
            let top: f64 = a.iter().map(|r| (l[r.0] as f64).exp()).sum();
            for (&(i, wa), &(_, wb)) in a.iter().zip(&b) {
                let e = (l[i] as f64).exp();
                assert!((wa as f64 - e / top).abs() < 1e-6);
                assert!((wb as f64 - e / all).abs() < 1e-6);
            }
            let sum: f32 = b.iter().map(|r| r.1).sum();
            assert!(if k == n { (sum - 1.0).abs() < 1e-6 } else { sum < 1.0 }, "{sum}");
        }
    }

    /// Serializes the tests that switch the batched kernels off (a process-wide setting).
    static BATCHED: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Resident experts are no accelerator's copies of a pass, with one or without: the kernels
    /// of what a pass leaves to the CPU are chosen as for a pass on the CPU.
    #[test]
    fn resident_experts_are_no_pass_copies() {
        let (mi, h) = (32usize, 64usize);
        let lin = |n_out: usize, n_in: usize| Lin::q8(crate::quant::quantize_f32(&vec![0.01f32; n_out * n_in], n_out, n_in));
        let ex = Experts::fused(vec![lin(2 * mi, h), lin(2 * mi, h)], vec![lin(h, mi), lin(h, mi)], 1, mi, Act::Silu);
        assert_eq!(ex.device_copies_from(), None);
    }

    /// Fused gate/up weights whose rows alternate (Inkling-2's `w13_weight`) give what gate rows
    /// then up rows give, on bf16 and on Q8 weights: decode, short passes and grouped prefill.
    #[test]
    fn interleaved_gate_up_rows() {
        let _guard = BATCHED.lock().unwrap_or_else(|p| p.into_inner());
        crate::pool::init(3);
        let (ne, k, mi, h) = (5usize, 2usize, 32usize, 64usize);
        let mut seed = 23u64;
        let mut rnd = |n: usize, amp: f32| -> Vec<f32> {
            (0..n)
                .map(|_| bf16_to_f32(half::bf16::from_f32(lcg(&mut seed) * amp).to_bits()))
                .collect()
        };
        let lin = |w: &[f32], n_out: usize, n_in: usize, q8: bool| -> Lin<'static> {
            if q8 {
                return Lin::q8(crate::quant::quantize_f32(w, n_out, n_in));
            }
            let mut pv = crate::quant::PageVec::<u16>::zeroed(w.len());
            for (d, v) in pv.iter_mut().zip(w) {
                *d = half::bf16::from_f32(*v).to_bits();
            }
            Lin::bf16_owned(pv)
        };
        let act = Act::Situ {
            beta: 0.8,
            linear_beta: 1.5,
        };
        // Gate rows then up rows, and the same rows alternating.
        let wgu: Vec<Vec<f32>> = (0..ne).map(|_| rnd(2 * mi * h, 0.3)).collect();
        let wd: Vec<Vec<f32>> = (0..ne).map(|_| rnd(h * mi, 0.3)).collect();
        let mixed: Vec<Vec<f32>> = wgu
            .iter()
            .map(|w| {
                (0..2 * mi)
                    .flat_map(|r| {
                        let src = if r % 2 == 0 { r / 2 } else { mi + r / 2 };
                        w[src * h..(src + 1) * h].iter().copied()
                    })
                    .collect()
            })
            .collect();
        for q8 in [false, true] {
            let plain = Experts {
                gate_up: wgu.iter().map(|w| GateUp::Fused(lin(w, 2 * mi, h, q8))).collect(),
                down: wd.iter().map(|w| lin(w, h, mi, q8)).collect(),
                top_k: k,
                inter: mi,
                act,
                dev: std::sync::OnceLock::new(),
                wrap_per_pass: std::sync::atomic::AtomicBool::new(false),
                interleaved: false,
            };
            let inter = Experts::interleaved(
                mixed.iter().map(|w| lin(w, 2 * mi, h, q8)).collect(),
                wd.iter().map(|w| lin(w, h, mi, q8)).collect(),
                k,
                mi,
                act,
            );
            for t in [1usize, 5, 3 * TN + 1] {
                let x = rnd(t * h, 1.0);
                let routes: Vec<Vec<(usize, f32)>> = (0..t).map(|i| vec![(i % ne, 0.7), ((i * 3 + 1) % ne, 0.3)]).collect();
                let (mut ya, mut yb) = (vec![0f32; t * h], vec![0f32; t * h]);
                plain.forward(&x, t, h, &routes, &mut ya, None, None, None);
                inter.forward(&x, t, h, &routes, &mut yb, None, None, None);
                let max = ya.iter().zip(&yb).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                let big = ya.iter().fold(0f32, |m, v| m.max(v.abs()));
                assert!(big > 0.1 && max <= 1e-5 * big, "q8 {q8}, {t} tokens: diff {max} of {big}");
            }
        }
    }

    /// A LoRA on the routed experts, in both PEFT layouts (stacked 3-D parameters, one module
    /// per expert) on both storages of the base weights (fused and separate gate / up), against
    /// experts whose weights have the update merged in (`W_e + scale * B_e A_e`, with PEFT's
    /// placement of expert `e` in the stacked tensors), computed in f64: decode, short passes
    /// and grouped prefill on bf16 weights; on Q8 weights the batched kernels against the
    /// one-at-a-time path, bit for bit. Switched off, the experts are the base ones.
    #[test]
    fn expert_lora_matches_merged_weights() {
        use crate::lora::LoraAdapter;
        let _guard = BATCHED.lock().unwrap_or_else(|p| p.into_inner());
        crate::pool::init(3);
        let (ne, k, mi, h, r) = (5usize, 2usize, 32usize, 64usize, 3usize);
        let scale = 1.5f32;
        let mut seed = 11u64;
        let mut rnd = |n: usize, amp: f32| -> Vec<f32> {
            (0..n)
                .map(|_| bf16_to_f32(half::bf16::from_f32(lcg(&mut seed) * amp).to_bits()))
                .collect()
        };
        // Base weights per expert (exact in bf16) and the adapter as peft stores it for stacked
        // parameters: lora_A [ne * r, in], lora_B [out, r * ne].
        let wgu: Vec<Vec<f32>> = (0..ne).map(|_| rnd(2 * mi * h, 0.2)).collect();
        let wd: Vec<Vec<f32>> = (0..ne).map(|_| rnd(h * mi, 0.2)).collect();
        let (a_gu, b_gu) = (rnd(ne * r * h, 0.3), rnd(2 * mi * r * ne, 0.3));
        let (a_d, b_d) = (rnd(ne * r * mi, 0.3), rnd(h * r * ne, 0.3));
        // Expert e's factors: A rows e * r .., B columns k * ne + e.
        let factors = |a: &[f32], b: &[f32], n_in: usize, e: usize| -> (Vec<f32>, Vec<f32>) {
            let n_out = b.len() / (r * ne);
            let ae = a[e * r * n_in..(e + 1) * r * n_in].to_vec();
            let be = (0..n_out * r).map(|i| b[(i / r) * r * ne + (i % r) * ne + e]).collect();
            (ae, be)
        };
        let merged = |w: &[f32], (a, b): &(Vec<f32>, Vec<f32>), n_in: usize, s: f64| -> Vec<f64> {
            (0..w.len())
                .map(|i| {
                    let (o, c) = (i / n_in, i % n_in);
                    let d: f64 = (0..r).map(|k| b[o * r + k] as f64 * a[k * n_in + c] as f64).sum();
                    w[i] as f64 + s * d
                })
                .collect()
        };
        // The experts' output for routes, added to 0.5, with the update scaled by `s`.
        let reference = |x: &[f32], routes: &[Vec<(usize, f32)>], s: f64| -> Vec<f64> {
            let mgu: Vec<Vec<f64>> = (0..ne).map(|e| merged(&wgu[e], &factors(&a_gu, &b_gu, h, e), h, s)).collect();
            let md: Vec<Vec<f64>> = (0..ne).map(|e| merged(&wd[e], &factors(&a_d, &b_d, mi, e), mi, s)).collect();
            let mut y = vec![0.5f64; routes.len() * h];
            for (ti, rt) in routes.iter().enumerate() {
                let xr = &x[ti * h..(ti + 1) * h];
                for &(e, w) in rt {
                    let mv = |m: &[f64], row: usize| -> f64 { (0..h).map(|c| m[row * h + c] * xr[c] as f64).sum() };
                    let act: Vec<f64> = (0..mi)
                        .map(|j| {
                            let (g, u) = (mv(&mgu[e], j), mv(&mgu[e], mi + j));
                            g / (1.0 + (-g).exp()) * u
                        })
                        .collect();
                    for o in 0..h {
                        let d: f64 = (0..mi).map(|j| md[e][o * mi + j] * act[j]).sum();
                        y[ti * h + o] += w as f64 * d;
                    }
                }
            }
            y
        };
        let lin = |w: &[f32], n_out: usize, n_in: usize, q8: bool| -> Lin<'static> {
            if q8 {
                return Lin::q8(crate::quant::quantize_f32(w, n_out, n_in));
            }
            let mut pv = crate::quant::PageVec::<u16>::zeroed(w.len());
            for (d, v) in pv.iter_mut().zip(w) {
                *d = half::bf16::from_f32(*v).to_bits();
            }
            Lin::bf16_owned(pv)
        };
        let name = "layers.0.mlp.experts";
        for q8 in [false, true] {
            for fused in [true, false] {
                // Stacked peft parameters, one peft module per expert, or one fused gate / up
                // module per expert (`name.E.gate_up_proj`, a GGUF adapter's `ffn_gate_up_exps`).
                for layout in 0..3 {
                    let stacked = layout == 0;
                    let gate_up = (0..ne)
                        .map(|e| {
                            if fused {
                                GateUp::Fused(lin(&wgu[e], 2 * mi, h, q8))
                            } else {
                                GateUp::Split(lin(&wgu[e][..mi * h], mi, h, q8), lin(&wgu[e][mi * h..], mi, h, q8))
                            }
                        })
                        .collect();
                    let mut ex = Experts {
                        gate_up,
                        down: (0..ne).map(|e| lin(&wd[e], h, mi, q8)).collect(),
                        top_k: k,
                        inter: mi,
                        act: Act::Silu,
                        dev: std::sync::OnceLock::new(),
                        wrap_per_pass: std::sync::atomic::AtomicBool::new(false),
                        interleaved: false,
                    };
                    let modules = if stacked {
                        vec![
                            (name.to_string(), a_d.clone(), b_d.clone(), mi),
                            (format!("{name}.base_layer"), a_gu.clone(), b_gu.clone(), h),
                        ]
                    } else {
                        let mut v = Vec::new();
                        for e in 0..ne {
                            let (a, b) = factors(&a_gu, &b_gu, h, e);
                            if layout == 2 {
                                v.push((format!("{name}.{e}.gate_up_proj"), a, b, h));
                            } else {
                                v.push((format!("{name}.{e}.gate_proj"), a.clone(), b[..mi * r].to_vec(), h));
                                v.push((format!("{name}.{e}.up_proj"), a, b[mi * r..].to_vec(), h));
                            }
                            let (a, b) = factors(&a_d, &b_d, mi, e);
                            v.push((format!("{name}.{e}.down_proj"), a, b, mi));
                        }
                        v
                    };
                    let mut ad = LoraAdapter::for_test(r, scale, modules);
                    ad.attach_experts(&mut ex, name, h).unwrap();
                    assert_eq!(ad.finish().unwrap(), if fused { 2 * ne } else { 3 * ne });
                    let switch = ad.switch();
                    let what = format!("q8 {q8} fused {fused} layout {layout}");
                    for t in [1, 3, TN - 1, TN + 5] {
                        let x: Vec<f32> = (0..t * h).map(|_| lcg(&mut seed)).collect();
                        let routes: Vec<Vec<(usize, f32)>> = (0..t)
                            .map(|_| {
                                let l: Vec<f32> = (0..ne).map(|_| lcg(&mut seed)).collect();
                                route_top_k(&l, k)
                            })
                            .collect();
                        let run = |on: bool, batched: bool| -> Vec<f32> {
                            switch.store(on, std::sync::atomic::Ordering::SeqCst);
                            crate::kernels::set_moe_batched(batched);
                            let mut y = vec![0.5f32; t * h];
                            ex.forward(&x, t, h, &routes, &mut y, None, None, None);
                            crate::kernels::set_moe_batched(true);
                            y
                        };
                        let (on, off) = (run(true, true), run(false, true));
                        assert!(on.iter().zip(&off).any(|(a, b)| (a - b).abs() > 1e-2), "{what} t={t}: no effect");
                        if q8 {
                            let one = run(true, false);
                            assert!(on.iter().zip(&one).all(|(a, b)| a.to_bits() == b.to_bits()), "{what} t={t}");
                            if t < TN {
                                switch.store(true, std::sync::atomic::Ordering::SeqCst);
                                let mut y = vec![0.5f32; t * h];
                                let batch = ex.batch(t, h, &routes, None).expect("quantized expert batch");
                                ex.forward_batched(&x, t, h, &batch, &mut y, None, None, None);
                                assert!(on.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()), "{what} t={t}");
                            }
                            continue;
                        }
                        for (got, s) in [(&on, scale as f64), (&off, 0.0)] {
                            let want = reference(&x, &routes, s);
                            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                                assert!(
                                    (*g as f64 - w).abs() < 2e-4 * (1.0 + w.abs()),
                                    "{what} t={t} scale {s} [{i}]: {g} vs {w}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Expert modules that cannot be applied are errors, never dropped.
    #[test]
    fn expert_lora_rejects_what_it_cannot_apply() {
        use crate::lora::LoraAdapter;
        let (ne, mi, h, r) = (4usize, 32usize, 64usize, 2usize);
        let experts = || Experts {
            gate_up: (0..ne)
                .map(|_| GateUp::Fused(Lin::q8(crate::quant::quantize_f32(&vec![0.1; 2 * mi * h], 2 * mi, h))))
                .collect(),
            down: (0..ne)
                .map(|_| Lin::q8(crate::quant::quantize_f32(&vec![0.1; h * mi], h, mi)))
                .collect(),
            top_k: 2,
            inter: mi,
            act: Act::Silu,
            dev: std::sync::OnceLock::new(),
            wrap_per_pass: std::sync::atomic::AtomicBool::new(false),
            interleaved: false,
        };
        let name = "layers.0.mlp.experts";
        let attach = |rank: usize, modules: Vec<(String, Vec<f32>, Vec<f32>, usize)>| -> anyhow::Result<usize> {
            let mut ad = LoraAdapter::for_test(rank, 1.0, modules);
            ad.attach_experts(&mut experts(), name, h)?;
            ad.finish()
        };
        let stacked = |n_out: usize, n_in: usize, comps: usize| (name.to_string(), vec![0.5; comps * n_in], vec![0.5; n_out * comps], n_in);
        assert_eq!(attach(r, vec![stacked(h, mi, ne * r)]).unwrap(), ne);
        // Stacked over another number of experts.
        let e = attach(r, vec![stacked(h, mi, 2 * ne * r)]).unwrap_err().to_string();
        assert!(e.contains("another base model"), "{e}");
        // A stacked parameter of another shape; separate stacked gate / up parameters.
        let e = attach(r, vec![stacked(h, 3 * mi, ne * r)]).unwrap_err().to_string();
        assert!(e.contains("another base model"), "{e}");
        let e = attach(r, vec![stacked(mi, h, ne * r)]).unwrap_err().to_string();
        assert!(e.contains("cannot be told apart"), "{e}");
        // An expert the model does not have; a weight an expert does not have.
        let module = |m: &str, n_out: usize, n_in: usize| (format!("{name}.{m}"), vec![0.5; r * n_in], vec![0.5; n_out * r], n_in);
        assert_eq!(
            attach(r, vec![module("3.gate_proj", mi, h), module("3.down_proj", h, mi)]).unwrap(),
            2
        );
        let e = attach(r, vec![module("4.gate_proj", mi, h)]).unwrap_err().to_string();
        assert!(e.contains("match no layer"), "{e}");
        let e = attach(r, vec![module("0.w13_proj", 2 * mi, h)]).unwrap_err().to_string();
        assert!(e.contains("match no layer"), "{e}");
        // A fused gate / up module per expert (how GGUF adapter stacks come apart) is taken,
        // once.
        assert_eq!(attach(r, vec![module("0.gate_up_proj", 2 * mi, h)]).unwrap(), 1);
        let e = attach(r, vec![module("0.gate_up_proj", 2 * mi, h), module("0.up_proj", mi, h)])
            .unwrap_err()
            .to_string();
        assert!(e.contains("twice"), "{e}");
        let e = attach(r, vec![module("0.down_proj", h, 2 * mi)]).unwrap_err().to_string();
        assert!(e.contains("another base model"), "{e}");
        // Both layouts on one weight.
        let e = attach(r, vec![stacked(h, mi, ne * r), module("1.down_proj", h, mi)])
            .unwrap_err()
            .to_string();
        assert!(e.contains("also targets"), "{e}");
    }

    /// Batched experts (one parallel region per stage, inputs quantized once) give bit-identical
    /// outputs to running each expert's matmuls on their own, for decode and short passes, fused
    /// and separate gate/up, in each quantized CPU format.
    #[test]
    fn batched_experts_match_one_at_a_time() {
        let _guard = BATCHED.lock().unwrap_or_else(|p| p.into_inner());
        crate::pool::init(3);
        let (ne, k, h) = (6usize, 3usize, 256usize);
        let mut seed = 5u64;
        for fmt in 0..4 {
            // Per-256 inputs and residual planes for several independent down jobs.
            let mi = if fmt == 3 { 256 } else { 96 };
            let _planes = (fmt == 3).then(|| crate::quant::act_planes_scope(crate::quant::ActPlanes::all(3)));
            for fused in [false, true] {
                let mut lin = |n_out: usize, n_in: usize| -> Lin<'static> {
                    let w: Vec<f32> = (0..n_out * n_in).map(|_| lcg(&mut seed)).collect();
                    match fmt {
                        0 => Lin::q8(crate::quant::quantize_f32(&w, n_out, n_in)),
                        1 => Lin::q4(crate::quant::quantize_q4_f32(&w, n_out, n_in)),
                        _ => {
                            let mut s = seed;
                            let kind = if fmt == 3 { GgmlType::Q4_K } else { GgmlType::Q8_0 };
                            let b = random_blocks(kind, n_out * n_in / kind.block_size(), &mut s);
                            Lin::gguf(GgufMatrix::from_bytes(kind, &b, n_out, n_in).unwrap())
                        }
                    }
                };
                let gate_up = (0..ne)
                    .map(|_| {
                        if fused {
                            GateUp::Fused(lin(2 * mi, h))
                        } else {
                            GateUp::Split(lin(mi, h), lin(mi, h))
                        }
                    })
                    .collect();
                let mut down: Vec<_> = (0..ne).map(|_| lin(h, mi)).collect();
                // Shared experts as wide as the routed ones (activations quantized with theirs)
                // and wider.
                let sh: Vec<(Lin, Lin, Lin, usize)> = [mi, 2 * mi]
                    .into_iter()
                    .map(|si| (lin(si, h), lin(si, h), lin(h, si), si))
                    .collect();
                let extra = lin(h, 2 * mi);
                if fmt == 3 {
                    // Mix per-32 and Q8K down activations in a single pool region.
                    for l in down.iter_mut().step_by(2) {
                        let b = random_blocks(GgmlType::Q8_0, h * mi / 32, &mut seed);
                        *l = Lin::gguf(GgufMatrix::from_bytes(GgmlType::Q8_0, &b, h, mi).unwrap());
                    }
                }
                let ex = Experts {
                    gate_up,
                    down,
                    top_k: k,
                    inter: mi,
                    act: Act::Silu,
                    dev: std::sync::OnceLock::new(),
                    wrap_per_pass: std::sync::atomic::AtomicBool::new(false),
                    interleaved: false,
                };
                for t in (1..TN).chain([TN, 15]) {
                    let _scope = (t >= TN).then(|| crate::kernels::decode_max_scope(t));
                    let x: Vec<f32> = (0..t * h).map(|_| lcg(&mut seed)).collect();
                    let routes: Vec<Vec<(usize, f32)>> = (0..t)
                        .map(|_| {
                            let l: Vec<f32> = (0..ne).map(|_| lcg(&mut seed)).collect();
                            route_top_k(&l, k)
                        })
                        .collect();
                    let scale: Vec<f32> = (0..t).map(|_| lcg(&mut seed)).collect();
                    // (Shared 2: the routed experts' width and activation, so it joins their
                    // fused region; 3: the same without a scale.)
                    for si in [None, Some(0), Some(1), Some(2), Some(3)] {
                        let shared = si.map(|i| {
                            let (g, u, d, n) = &sh[i % 2];
                            Shared {
                                gate: g,
                                up: u,
                                down: d,
                                inter: *n,
                                act: if i >= 2 { Act::Silu } else { Act::SiluClamp(0.7) },
                                hook: None,
                                scale: (i % 2 == 0).then(|| scale.clone()),
                            }
                        });
                        let run = |batched: bool| {
                            let mut y = vec![0.5f32; t * h];
                            if batched {
                                let batch = ex.batch(t, h, &routes, shared.as_ref()).expect("quantized expert batch");
                                ex.forward_batched(&x, t, h, &batch, &mut y, None, shared.as_ref(), None);
                            } else {
                                crate::kernels::set_moe_batched(false);
                                ex.forward(&x, t, h, &routes, &mut y, None, None, shared.as_ref());
                                crate::kernels::set_moe_batched(true);
                            }
                            y.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                        };
                        assert_eq!(run(true), run(false), "format {fmt} fused {fused} t={t} shared {si:?}");
                    }
                    // A matmul beside the experts (`forward_extra`): the same outputs as alone.
                    let xe: Vec<f32> = (0..t * 2 * mi).map(|_| lcg(&mut seed)).collect();
                    let qe = crate::quant::quantize_act(&xe, t, 2 * mi);
                    let (mut ye, mut y) = (vec![0f32; t * h], vec![0.5f32; t * h]);
                    ex.forward_extra(
                        &x,
                        t,
                        h,
                        &routes,
                        &mut y,
                        None,
                        None,
                        (&extra, qe.gather(&(0..t).collect::<Vec<_>>()), &mut ye),
                    );
                    let (mut ye1, mut y1) = (vec![0f32; t * h], vec![0.5f32; t * h]);
                    crate::model::linear_batch_q(std::slice::from_ref(&qe), &mut [(&extra, 0, &mut ye1)]);
                    crate::kernels::set_moe_batched(false);
                    ex.forward(&x, t, h, &routes, &mut y1, None, None, None);
                    crate::kernels::set_moe_batched(true);
                    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&y), bits(&y1), "extra: format {fmt} fused {fused} t={t}");
                    assert_eq!(bits(&ye), bits(&ye1), "extra output: format {fmt} fused {fused} t={t}");
                }
            }
        }
    }
}
