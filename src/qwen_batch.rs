//! Decode steps of several independent sequences in one pass (a submodule of `crate::qwen`):
//! the next token of each sequence is one column of the layer matmuls, as the tokens of a
//! multi-token pass are, while every sequence keeps its own session (KV caches, Gated DeltaNet
//! states, position). The weights are then read once per step for all the sequences, which is
//! what a memory-bound CPU decode pays for.
//!
//! The decode kernels give each column the bits of a one-token pass (int8 and BF16 up to
//! [`crate::kernels::decode_max_tokens`] columns; see `kernels.rs`), and the
//! attention of each sequence is the one-token attention over its own cache, so a batched step
//! equals the sequences' own one-token CPU steps bit for bit.

use super::*;

impl QwenModel<'_> {
    /// Most sequences [`Self::forward_hidden_batch`] runs as columns of one pass (wider batches
    /// are split): what the batch-invariant decode kernels take, so that each column keeps the
    /// bits of a one-token pass.
    pub fn batch_width(&self) -> usize {
        decode_max_tokens()
    }

    /// Raise the width just for this batched step. Mixed BF16 and
    /// quantized projections now use the same one-token arithmetic
    /// through fifteen columns.
    fn batch_scope(&self, b: usize) -> Option<crate::kernels::DecodeMaxScope> {
        (b > self.batch_width()).then(|| crate::kernels::decode_max_scope(b))
    }

    /// One decode step of `sess.len()` independent sequences: `tokens[i]` is appended to
    /// `sess[i]` at its own position. Returns the final-normed hidden states `[sess.len(),
    /// hidden]`, each row equal (bit for bit on the CPU) to
    /// `forward_hidden_mm(sess[i], &[tokens[i]], &[])` run on its own.
    ///
    /// The sequences share the layer matmuls on the CPU kernels (the device plans of
    /// `crate::gpu::decode` decode one sequence). Sessions with interventions or captures, the
    /// Qwen4 models (whose rows are `exp_forward_rows`, see [`Self::forward_batch`]) and a batch
    /// of one take the one-token path, one sequence after another.
    pub fn forward_hidden_batch(&self, sess: &mut [&mut QwenSession], tokens: &[u32]) -> Vec<f32> {
        let b = tokens.len();
        assert!(b > 0 && sess.len() == b, "one token per session");
        let h = self.cfg.hidden_size;
        let plain = sess.iter().all(|s| !s.iv.active() && s.capture.is_empty());
        // The MiniMax variants of this path (post-norm residuals, lightning attention, the
        // block-sparse indexer, norms over all heads) are not written for a batch: one by one.
        let minimax = self.cfg.postnorm
            || self.cfg.qk_norm_full()
            || self.cfg.use_gemma_norm
            || self.cfg.attn_type_list.is_some()
            || self.cfg.granite_scales().is_some()
            || self.layers.iter().any(|l| match &l.mixer {
                Mixer::Lightning(_) | Mixer::Conv(_) => true,
                // LFM3's gated heads (its sliding layers rotate with their own frequencies).
                Mixer::Attn(at) => at.indexer.is_some() || at.head_gate.is_some(),
                Mixer::Gdn(_) => false,
            });
        if b == 1 || self.exp.is_some() || !plain || minimax {
            let mut out = Vec::with_capacity(b * h);
            for (s, &t) in sess.iter_mut().zip(tokens) {
                out.extend(self.forward_hidden_mm(s, &[t], &[]));
            }
            return out;
        }
        let _wide = self.batch_scope(b);
        let width = self.batch_width().max(2);
        if b > width {
            let mut out = Vec::with_capacity(b * h);
            for (ss, ts) in sess.chunks_mut(width).zip(tokens.chunks(width)) {
                out.extend(self.forward_hidden_batch(ss, ts));
            }
            return out;
        }
        let cfg = &self.cfg;
        let eps = cfg.rms_norm_eps as f32;

        let timer = prof::start(Cat::Embed);
        if let Some(s) = &self.stream {
            let rows: Vec<(usize, usize)> = tokens.iter().flat_map(|&tk| self.embed.row_spans(tk as usize, h)).collect();
            s.need_ranges(&rows);
        }
        let mut x = vec![0f32; b * h];
        for_chunks(&mut x, h, true, |i, row| self.embed.row(tokens[i] as usize, row));
        // RoPE row `i`: the position of sequence `i`.
        let half = self.inv_freq.len();
        let mut cos = Vec::with_capacity(b * half);
        let mut sin = Vec::with_capacity(b * half);
        for s in sess.iter_mut() {
            s.gpu_rec = None;
            let (c, sn) = match &s.positions {
                Some(p) if p.len() > s.pos => self.rope_cs_at(&p[s.pos..s.pos + 1]),
                _ => self.rope_cs(&s.spans, s.pos, 1),
            };
            cos.extend(c);
            sin.extend(sn);
        }
        drop(timer);

        let mut hn = vec![0f32; b * h];
        let mut y = vec![0f32; b * h];
        for (l, layer) in self.layers.iter().enumerate() {
            let _unit = crate::stream::enter(&self.stream, l);
            rmsnorm_f32w_rows(&x, h, &layer.ln_in, eps, &mut hn);
            match &layer.mixer {
                // The recurrent state is per sequence: one-token passes.
                Mixer::Gdn(gd) => {
                    for (i, s) in sess.iter_mut().enumerate() {
                        s.gpu_states_kept = false;
                        let st = s.gdn[l].as_mut().unwrap();
                        self.gdn_forward(gd, st, None, &hn[i * h..(i + 1) * h], 1, &mut y[i * h..(i + 1) * h]);
                    }
                }
                Mixer::Attn(at) => {
                    let mut caches: Vec<&mut LayerCache> = sess.iter_mut().map(|s| s.kv[l].as_mut().unwrap()).collect();
                    self.attn_forward_caches(at, &mut caches, &hn, b, 0, &cos, &sin, None, &mut y);
                }
                Mixer::Lightning(_) | Mixer::Conv(_) => unreachable!("lightning attention and convs are not batched"),
            }
            add_inplace(&mut x, &y);
            rmsnorm_f32w_rows(&x, h, &layer.ln_post, eps, &mut hn);
            let need = |ids: &[usize]| {
                if let Some(s) = &self.stream {
                    s.need_parts(l, ids)
                }
            };
            layer
                .ffn
                .forward(&hn, b, h, &mut y, self.stream.as_ref().map(|_| &need as &dyn Fn(&[usize])), None);
            add_inplace(&mut x, &y);
            if let (Some(s), Some(next)) = (&self.stream, self.layers.get(l + 1))
                && let Ffn::Moe(m) = &next.ffn
                && s.options().predict_experts
            {
                s.prefetch_parts(l + 1, &m.predict(&x, b, h, &next.ln_post, eps));
            }
        }
        rmsnorm_f32w_rows(&x.clone(), h, &self.final_norm, eps, &mut x);
        for s in sess.iter_mut() {
            s.rec_span = None;
            s.pos += 1;
        }
        x
    }
}

/// Batched steps a device ran as rows of one plan step ([`QwenModel::gpu_row_steps`]).
static GPU_ROW_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl QwenModel<'_> {
    /// How many batched steps ([`Self::forward_batch`]) of this process a device ran as the rows
    /// of one plan step, rather than one step per session (tests and benchmarks: whether a
    /// model's concurrent requests are batched on the device).
    pub fn gpu_row_steps() -> u64 {
        GPU_ROW_STEPS.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// [`crate::generate::TextLm::forward_batch`]: one decode step of several sessions, the
    /// logits after each. On the GPU, one multi-token plan step whose rows are the sessions'
    /// tokens ([`crate::gpu::decode::DecodePlan::step_rows`]: the exact multi-token kernels,
    /// each session's attention on its own cache); on the CPU, [`Self::forward_hidden_batch`]
    /// (bit for bit the one-token steps) and the head over all rows. Sessions the batched paths
    /// do not take (interventions, captures, streamed weights on devices without
    /// `streamed_rows`, lightning attention, Qwen4 on a
    /// device whose plans have no [`crate::gpu::decode::DecodePlan::step_rows_capture`]) run
    /// one after the other. Gated DeltaNet layers run on each row's own recurrent states;
    /// Qwen4's rows also take their own n-gram rows, indexer keys and selections
    /// (`exp_gpu_step_rows` in `qwen4exp.rs`; on the CPU `exp_forward_rows`, up to 15 rows a
    /// pass on quantized or BF16 weights).
    pub fn forward_batch(&self, sess: &mut [&mut QwenSession], tokens: &[u32]) -> Vec<Vec<f32>> {
        let b = tokens.len();
        assert!(b > 0 && sess.len() == b, "one token per session");
        if self.is_front() {
            return self.split_batch(sess, tokens);
        }
        let one_by_one =
            |sess: &mut [&mut QwenSession]| -> Vec<Vec<f32>> { sess.iter_mut().zip(tokens).map(|(s, &t)| self.forward(s, &[t])).collect() };
        if b == 1 {
            return one_by_one(sess);
        }
        // With a device: its plan's rows, or one after the other where it has none. Without one
        // (`device=cpu`) the steps are the CPU kernels' whatever the GPU decoding switch says.
        if self.gpu_decode_on()
            && let Some(be) = crate::gpu::active()
        {
            let metal = be.name() == "metal";
            let width = if b > 8 && be.wide_qwen4_rows() && !crate::batch::fast_for(b) {
                self.gpu_rows_limit(be)
            } else {
                8
            };
            if b <= width
                && let Some(l) = self.gpu_step_rows(sess, tokens)
            {
                GPU_ROW_STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return l;
            }
            if b > 8 {
                // If a plan declined, try the next smaller width
                // before falling back to individual sessions.
                let limit = if b > width {
                    width
                } else if b > MULTI_TOKENS {
                    MULTI_TOKENS
                } else {
                    8
                };
                let per = crate::batch::rows_per_pass(b, limit, metal);
                return sess
                    .chunks_mut(per)
                    .zip(tokens.chunks(per))
                    .flat_map(|(s, t)| self.forward_batch(s, t))
                    .collect();
            }
            return one_by_one(sess);
        }
        let plain = sess.iter().all(|s| !s.iv.active() && s.capture.is_empty());
        if !plain {
            return one_by_one(sess);
        }
        let (h, v) = (self.cfg.hidden_size, self.cfg.vocab_size);
        // Qwen4: its own rows (`exp_forward_rows` in `qwen4exp.rs`), and the head over them.
        if let Some(ex) = &self.exp {
            if ((self.stream.is_some() || self.lamq_head.is_some()) && crate::gpu::active().is_some())
                || sess.iter().any(|s| s.exp.is_none() || s.deepstack.is_some())
            {
                return one_by_one(sess);
            }
            for s in sess.iter_mut() {
                s.gpu_rec = None;
            }
            // The wider columns `batch_scope` gives the other models: 8 to 15 rows are one
            // pass over the weights. (Until December 2026 they were split, 8 as two passes of
            // 4: as 8 columns the UD-Q4_K_M GGUF was 2.2e-4 off in the logits, because the
            // routed experts took the prompt's GEMM from 8 rows whatever the decode kernels'
            // limit was; see `decode_rows` in `moe.rs`.)
            let _wide = self.batch_scope(b);
            let pack = self.lamq_head.is_some().then(crate::lamq::independent_rows);
            let mut width = self.batch_width().max(1);
            if pack.is_some() {
                width = width.min(crate::lamq::DECODE_MAX_T);
            }
            let per = b.div_ceil(b.div_ceil(width));
            let mut logits = Vec::with_capacity(b);
            for (ss, ts) in sess.chunks_mut(per).zip(tokens.chunks(per)) {
                // The output mixer and LM head live in the same unit.
                // Read it once, even when no streamed weights are kept.
                let (hs, head) = self.exp_forward_rows(ex, ss, ts);
                let rows = self.logits_from_unit(&hs, ts.len());
                drop(head);
                logits.extend(self.prompt_heads(ss, &hs, split_rows(&rows, v)));
            }
            return logits;
        }
        let _wide = self.batch_scope(b);
        let hs = self.forward_hidden_batch(sess, tokens);
        // The head as the layers: at most `batch_width` rows a pass, on the decode kernels (more
        // would take the prompt's GEMM, whose rounding is not a one-token step's).
        let width = self.batch_width().max(1);
        let l = hs
            .chunks(width * h)
            .flat_map(|rows| split_rows(&self.logits(rows, rows.len() / h), v))
            .collect();
        self.prompt_heads(sess, &hs, l)
    }

    /// [`Self::prompt_head`] of each row of a step (`hidden`: `[rows, hidden]`).
    pub(crate) fn prompt_heads(&self, sess: &[&mut QwenSession], hidden: &[f32], mut logits: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
        let h = self.cfg.hidden_size;
        for ((s, l), row) in sess.iter().zip(logits.iter_mut()).zip(hidden.chunks(h)) {
            if crate::batch::prompt_head::<QwenSession>(s) {
                *l = self.logits_device(row, 1);
            }
        }
        logits
    }

    /// Number of independent sessions in a wide exact plan. Both GB10
    /// and M3 take 16 for Qwen3.5 MoE with Gated DeltaNet and MiniCPM5
    /// with sigmoid routing. GB10 also has 32-session kernels for Qwen4
    /// and dense stacks whose gates mostly use tiled GGUF or BF16 products.
    /// Native Q8 and Q4 tiles on GB10 cover up to 16 sessions.
    fn gpu_rows_limit(&self, be: &dyn crate::gpu::Backend) -> usize {
        if self.stream.is_some() {
            return 8;
        }
        let metal = be.name() == "metal";
        if self.exp.is_some() {
            return if metal { MULTI_TOKENS } else { QWEN4_ROWS };
        }
        if self.cfg.num_experts.is_some() && (self.cfg.router_sigmoid() || self.layers.iter().any(|l| matches!(l.mixer, Mixer::Gdn(_)))) {
            return MULTI_TOKENS;
        }
        if metal {
            return if self.layers.iter().all(|l| matches!(l.mixer, Mixer::Attn(_))) {
                MULTI_TOKENS
            } else {
                8
            };
        }
        if self.cfg.num_experts.is_some() {
            return 8;
        }
        let (mut wide, mut tiled) = (0, 0);
        for l in &self.layers {
            let Ffn::Dense(m) = &l.ffn else { continue };
            match &m.gate.w {
                crate::model::Weight::Gguf(w) if be.wide_ggml_rows(w.kind) => {
                    wide += 1;
                    if crate::gpu::ggml_mma32(w.kind, self.cfg.hidden_size) {
                        tiled += 1;
                    }
                }
                crate::model::Weight::Bf16(..) if self.cfg.hidden_size.is_multiple_of(256) => tiled += 1,
                crate::model::Weight::Q8(_) if self.cfg.hidden_size.is_multiple_of(512) => wide += 1,
                crate::model::Weight::Q4(m) if m.offsets.is_none() && self.cfg.hidden_size.is_multiple_of(1024) => wide += 1,
                _ => {}
            }
        }
        if tiled > self.layers.len() / 2 {
            QWEN4_ROWS
        } else if wide > self.layers.len() / 2 {
            MULTI_TOKENS
        } else {
            8
        }
    }

    /// The GPU side of [`Self::forward_batch`] (None, nothing changed, when it cannot;
    /// `OXINFER_BATCH_TRACE=1` says why).
    fn gpu_step_rows(&self, sess: &mut [&mut QwenSession], tokens: &[u32]) -> Option<Vec<Vec<f32>>> {
        let b = tokens.len();
        let why = if !(2..=QWEN4_ROWS).contains(&b) {
            Some("more rows than a plan's")
        } else if self.stream.is_some() && (self.exp.is_some() || !streamed_rows()) {
            Some("streamed weights")
        } else if self.choosing_device() && !self.stream_choice.measuring() && !self.stream_choice.want_gpu() {
            Some("streamed experts: steps measured faster on the host")
        } else if self.lamq_head.is_some() {
            Some("a LookAtMyQuant pack: one-token plans only")
        } else if crate::gpu::decode::check() {
            Some("OXINFER_GPU_DECODE_CHECK")
        } else if sess.iter().any(|s| s.iv.active() || !s.capture.is_empty()) {
            Some("a session with interventions or captures")
        } else if sess
            .iter()
            .any(|s| s.deepstack.is_some() || (s.positions.is_some() && self.exp.is_none()))
        {
            Some("a session with image positions")
        } else if self.layers.iter().any(|l| matches!(l.mixer, Mixer::Lightning(_) | Mixer::Conv(_))) {
            // (No batched device step for either.)
            Some("lightning attention or convolution layers")
        } else {
            None
        };
        let fallback = if b > 8 { "in smaller groups" } else { "one after the other" };
        if let Some(why) = why {
            if crate::batch::trace() {
                eprintln!("batch: {b} rows {fallback} ({why})");
            }
            return None;
        }
        // Qwen4: its own inputs and session state (`qwen4exp.rs`), the same plan step.
        if let Some(ex) = &self.exp {
            let l = self.exp_gpu_step_rows(ex, sess, tokens, crate::batch::fast_for(b));
            if l.is_none() && crate::batch::trace() {
                eprintln!("batch: the Qwen4 device plan did not take {b} rows: {fallback}");
            }
            return l;
        }
        // (Streamed weights: the exact rows, the plans that enter units.)
        let plan = self.gpu_rows_plan(b, crate::batch::fast_for(b) && self.stream.is_none())?;
        let _timer = prof::start(Cat::Matmul);
        let cfg = &self.cfg;
        let (h, v) = (cfg.hidden_size, cfg.vocab_size);
        let mut x = crate::kernels::zeros(b * h);
        for (j, &tok) in tokens.iter().enumerate() {
            self.embed.row(tok as usize, &mut x[j * h..(j + 1) * h]);
        }
        let cs: Vec<Vec<f32>> = sess
            .iter()
            .map(|s| {
                let (mut c, sn) = self.rope_cs(&s.spans, s.pos, 1);
                c.extend_from_slice(&sn);
                c
            })
            .collect();
        let mut hidden = crate::kernels::zeros(b * h);
        let mut logits = row_logits(b * v);
        type Part<'a> = (
            &'a mut crate::gpu::decode::Slot,
            Vec<&'a mut LayerCache>,
            Vec<&'a mut [f32]>,
            usize,
            bool,
        );
        // (Where the plan writes the new recurrent states beside the old ones: each row's
        // second set, [`crate::gpu::decode::DecodePlan::step_rows_aside`].)
        let aside = plan.steps_aside() && sess.iter().any(|s| s.gdn.iter().any(Option::is_some));
        let mut spares: Vec<Vec<&mut [f32]>> = Vec::new();
        let mut parts: Vec<Part> = sess
            .iter_mut()
            .map(|s| {
                let QwenSession {
                    kv,
                    gdn,
                    gpu,
                    pos,
                    gpu_states_kept,
                    states_spare: spare,
                    ..
                } = &mut **s;
                // The recurrent states in the plan's order, as a one-token step passes them.
                // (As the device takes them: a card that kept them from the last step has them.)
                let states: Vec<&mut [f32]> = gdn
                    .iter_mut()
                    .flatten()
                    .flat_map(|g| [g.s.device_mut(), g.conv.device_mut()])
                    .collect();
                if aside {
                    let sizes: Vec<usize> = states.iter().map(|s| s.len()).collect();
                    spares.push(spare.slices(&sizes));
                }
                (gpu, kv.iter_mut().flatten().collect(), states, *pos, *gpu_states_kept)
            })
            .collect();
        let mut rows: Vec<crate::gpu::decode::Row> = parts
            .iter_mut()
            .zip(&cs)
            .zip(x.chunks(h))
            .map(|(((slot, kv, states, pos, kept), cs), x)| crate::gpu::decode::Row {
                slot,
                pos: *pos,
                rope_cs: cs,
                x,
                x2: &[],
                kv: &mut kv[..],
                states: &mut states[..],
                states_kept: *kept,
                states_lazy: true,
            })
            .collect();
        let ok = if aside {
            plan.step_rows_aside(&mut rows, &mut spares, &mut hidden, Some(&mut logits[..b * v]))
        } else {
            plan.step_rows(&mut rows, &mut hidden, Some(&mut logits[..b * v]))
        };
        drop(rows);
        drop(parts);
        drop(spares);
        if ok && aside {
            for s in sess.iter_mut() {
                let QwenSession {
                    gdn, states_spare: spare, ..
                } = &mut **s;
                for (i, g) in gdn.iter_mut().flatten().enumerate() {
                    spare.swap(2 * i, &mut g.s);
                    spare.swap(2 * i + 1, &mut g.conv);
                }
            }
        }
        if !ok {
            if crate::batch::trace() {
                eprintln!("batch: the device plan did not take {b} rows: one after the other");
            }
            for s in sess.iter_mut() {
                s.gpu_pass_failed();
            }
            return None;
        }
        for s in sess.iter_mut() {
            s.gpu_states_kept = true;
            s.gpu_rec = None;
            s.rec_span = None;
            s.pos += 1;
        }
        Some(self.prompt_heads(sess, &hidden, split_logits(logits, b, v)))
    }
}

/// Whether the device's exact multi-token plans take a streamed model's batched rows, entering
/// its streamed units (and the routed experts its rows choose) as a one-token step does: CUDA
/// where the device reads the host's pages in place (`cuda::stream_units`, a DGX Spark's GB10).
/// Elsewhere a streamed model's rows are its sessions' steps one after the other.
fn streamed_rows() -> bool {
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    {
        crate::cuda::stream_units()
    }
    #[cfg(not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))))]
    {
        false
    }
}

// A thread can reuse the device's destination across steps. Sixteen rows
// of Qwen4 logits occupy 15 MiB, otherwise faulted in anew at each step.
thread_local! {
    static LOGITS: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) fn row_logits(n: usize) -> Vec<f32> {
    let logits = LOGITS.with(|l| std::mem::take(&mut *l.borrow_mut()));
    if logits.len() < n { crate::kernels::zeros(n) } else { logits }
}

pub(crate) fn split_logits(logits: Vec<f32>, b: usize, v: usize) -> Vec<Vec<f32>> {
    let rows = split_rows(&logits[..b * v], v);
    LOGITS.with(|l| *l.borrow_mut() = logits);
    rows
}

/// The rows of `v` each (`[rows, n]`) as vectors of their own, copied across the pool: megabytes
/// that the pool's threads just wrote (8 rows of logits over a 128k vocabulary: 4 MB), which one
/// thread alone would take back from their caches a line at a time.
fn split_rows(all: &[f32], n: usize) -> Vec<Vec<f32>> {
    let rows = all.len() / n;
    let mut out: Vec<Vec<f32>> = (0..rows).map(|_| Vec::with_capacity(n)).collect();
    let dst: Vec<SendPtrF> = out.iter_mut().map(|v| SendPtrF(v.as_mut_ptr())).collect();
    pool::run(rows, &|i| {
        // SAFETY: row `i`'s vector has room for `n` floats and is this task's alone.
        unsafe { std::ptr::copy_nonoverlapping(all.as_ptr().add(i * n), dst[i].get(), n) };
    });
    for v in &mut out {
        // SAFETY: all `n` elements were written above.
        unsafe { v.set_len(n) };
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::safetensors::ModelFiles;
    use std::path::{Path, PathBuf};

    fn lcg(s: &mut u64) -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }

    /// Writes `tensors` (`name`, shape, values) as one bf16 safetensors file.
    pub(crate) fn write_safetensors(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, vals) in tensors {
            assert_eq!(vals.len(), shape.iter().product::<usize>(), "{name}");
            let start = data.len();
            for &v in vals {
                data.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
            }
            header.insert(
                name.clone(),
                serde_json::json!({ "dtype": "BF16", "shape": shape, "data_offsets": [start, data.len()] }),
            );
        }
        let mut json = serde_json::to_vec(&header).unwrap();
        while !json.len().is_multiple_of(8) {
            json.push(b' ');
        }
        let mut out = (json.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&json);
        out.extend_from_slice(&data);
        std::fs::write(path, out).unwrap();
    }

    /// A random Llama checkpoint (tied output layer) in a new temporary directory; `boost`
    /// scales rows of the token table.
    pub(crate) fn tiny_llama(tag: &str, vocab: usize, hidden: usize, layers: usize, seed: u64, boost: &[(usize, f32)]) -> PathBuf {
        let dir = crate::testdir::path(&format!("tiny-llama-{tag}"));
        std::fs::create_dir_all(&dir).unwrap();
        let (heads, kv, inter) = (4usize, 2usize, 2 * hidden);
        let hd = hidden / heads;
        let cfg = serde_json::json!({
            "model_type": "llama", "hidden_size": hidden, "intermediate_size": inter, "num_hidden_layers": layers,
            "num_attention_heads": heads, "num_key_value_heads": kv, "vocab_size": vocab, "rms_norm_eps": 1e-5,
            "tie_word_embeddings": true,
        });
        std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
        let mut s = seed;
        let mut rnd = |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| lcg(&mut s) * scale).collect() };
        let mut embed = rnd(vocab * hidden, 2.0);
        for &(row, scale) in boost {
            embed[row * hidden..(row + 1) * hidden].iter_mut().for_each(|v| *v *= scale);
        }
        let mut t = vec![("model.embed_tokens.weight".to_string(), vec![vocab, hidden], embed)];
        t.push((
            "model.norm.weight".into(),
            vec![hidden],
            rnd(hidden, 0.2).iter().map(|v| 1.0 + v).collect(),
        ));
        for l in 0..layers {
            let p = format!("model.layers.{l}.");
            for (n, o, i) in [
                ("q", heads * hd, hidden),
                ("k", kv * hd, hidden),
                ("v", kv * hd, hidden),
                ("o", hidden, heads * hd),
            ] {
                t.push((format!("{p}self_attn.{n}_proj.weight"), vec![o, i], rnd(o * i, 0.5)));
            }
            for (n, o, i) in [("gate", inter, hidden), ("up", inter, hidden), ("down", hidden, inter)] {
                t.push((format!("{p}mlp.{n}_proj.weight"), vec![o, i], rnd(o * i, 0.4)));
            }
            for n in ["input_layernorm", "post_attention_layernorm"] {
                t.push((
                    format!("{p}{n}.weight"),
                    vec![hidden],
                    rnd(hidden, 0.2).iter().map(|v| 1.0 + v).collect(),
                ));
            }
        }
        write_safetensors(&dir.join("model.safetensors"), &t);
        dir
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Sequences of different lengths stepped together equal their own one-token steps, bit for
    /// bit, at every weight precision; also when sequences leave the batch and when it is wider
    /// than one pass.
    #[test]
    fn batch_steps_match_one_token_steps() {
        crate::pool::init(3);
        let dir = tiny_llama("batch", 300, 64, 3, 5, &[]);
        let cfg = QwenConfig::load(&dir).unwrap();
        let files = ModelFiles::open(&dir, true).unwrap();
        for quant in [Quant::Bf16, Quant::Q8, Quant::Q4] {
            let model = QwenModel::load(cfg.clone(), &files, quant).unwrap();
            assert_eq!(model.batch_width(), decode_max_tokens());
            let n = 16; // wider than the maximum decode width
            let prompts: Vec<Vec<u32>> = (0..n)
                .map(|i| (0..3 + 2 * i).map(|j| ((i * 37 + j * 11) % 300) as u32).collect())
                .collect();
            let prefill = |p: &[u32]| {
                let mut s = model.new_session();
                model.forward_hidden_mm(&mut s, p, &[]);
                s
            };
            let mut alone: Vec<QwenSession> = prompts.iter().map(|p| prefill(p)).collect();
            let mut batch: Vec<QwenSession> = prompts.iter().map(|p| prefill(p)).collect();
            for step in 0..6u32 {
                // Sequence `i` stops after `i % 5 + 2` steps: the batch shrinks.
                let live: Vec<usize> = (0..n).filter(|i| (i % 5 + 2) as u32 > step).collect();
                let toks: Vec<u32> = live.iter().map(|&i| (i as u32 * 13 + step * 29) % 300).collect();
                let want: Vec<f32> = live
                    .iter()
                    .zip(&toks)
                    .flat_map(|(&i, &t)| model.forward_hidden_mm(&mut alone[i], &[t], &[]))
                    .collect();
                let mut refs: Vec<&mut QwenSession> = batch
                    .iter_mut()
                    .enumerate()
                    .filter(|(i, _)| live.contains(i))
                    .map(|(_, s)| s)
                    .collect();
                let got = model.forward_hidden_batch(&mut refs, &toks);
                assert_eq!(bits(&got), bits(&want), "{quant:?} step {step}");
            }
            for (a, b) in alone.iter().zip(&batch) {
                assert_eq!(a.pos, b.pos);
                let (ca, cb) = (a.kv[0].as_ref().unwrap(), b.kv[0].as_ref().unwrap());
                assert_eq!(bits(ca.data().0), bits(cb.data().0));
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Qwen4 on the CPU (`exp_forward_rows`): one token of each of several sessions in one pass
    /// against each session's own one-token steps, on the tiny checkpoint and its looped form,
    /// bf16, Q8 and Q4. Six sessions at different positions (two short of the indexer's budget,
    /// the others attending sparsely; one across an EOS, where the n-grams restart), a set that
    /// changes from step to step and comes in either order, all six once (and nine rows once),
    /// steps some take alone in between. The logits and the residual streams the
    /// MTP head reads are the one-token steps', bit for bit.
    #[test]
    fn qwen4_batched_rows_match_one_token_steps_cpu() {
        crate::pool::init(3);
        let (g, a) = ("linear_attention", "full_attention");
        for (what, layers, looped) in [
            ("base", crate::qwen::tiny::QWEN4_LAYERS.to_vec(), false),
            ("looped", vec![g, g, a, g, a, g], true),
        ] {
            let dir = crate::testdir::path(&format!("cpu-qwen4-rows-{what}"));
            crate::qwen::tiny::write_qwen4_layers(&dir, false, &layers).unwrap();
            let ck = dir.join("loop").join(crate::qwen4_loop::CKPT);
            if looped {
                crate::qwen::tiny::write_qwen4_loop(&ck, (2, 5), &[2, 4], 0.15).unwrap();
            }
            let files = ModelFiles::open(&dir, true).unwrap();
            for quant in [Quant::Bf16, Quant::Q8, Quant::Q4] {
                let mut m = QwenModel::load(QwenConfig::load(&dir).unwrap(), &files, quant).unwrap();
                if looped {
                    m.attach_loop(&ck, &Default::default()).unwrap();
                }
                let lens = [3usize, 6, 17, 37, 61, 130, 9, 44, 75];
                let mut alone = Vec::new();
                let mut toks: Vec<u32> = Vec::new();
                for (i, &n) in lens.iter().enumerate() {
                    let mut prompt: Vec<u32> = (0..n as u32).map(|j| (j * 97 + 13 * i as u32 + 5) % 256).collect();
                    if i == 3 {
                        prompt[30] = crate::qwen::tiny::SPECIAL_BASE;
                    }
                    let mut s = m.new_session();
                    let l = m.forward(&mut s, &prompt);
                    toks.push(crate::sampler::argmax(&l));
                    alone.push(s);
                }
                let mut batch = alone.clone();
                for step in 0..16usize {
                    let live: Vec<usize> = match step {
                        5 => (0..6).collect(),
                        7 => (0..lens.len()).collect(),
                        9 => vec![1, 4],
                        _ => (0..6).filter(|j| (step * 5 + j * 3) % 7 < 4).collect(),
                    };
                    let ts: Vec<u32> = live.iter().map(|&j| toks[j]).collect();
                    let want: Vec<Vec<f32>> = live.iter().map(|&j| m.forward(&mut alone[j], &[toks[j]])).collect();
                    let got: Vec<Vec<f32>> = if step != 11 {
                        let mut refs: Vec<_> = batch
                            .iter_mut()
                            .enumerate()
                            .filter(|(j, _)| live.contains(j))
                            .map(|(_, s)| s)
                            .collect();
                        if step % 2 == 1 {
                            refs.reverse();
                            let ts: Vec<u32> = ts.iter().rev().copied().collect();
                            let mut got = m.forward_batch(&mut refs, &ts);
                            got.reverse();
                            got
                        } else {
                            m.forward_batch(&mut refs, &ts)
                        }
                    } else {
                        // A session goes from rows back to its own steps.
                        live.iter().map(|&j| m.forward(&mut batch[j], &[toks[j]])).collect()
                    };
                    for (k, &j) in live.iter().enumerate() {
                        assert_eq!(bits(&got[k]), bits(&want[k]), "{what} {quant:?}, step {step}, session {j}: logits");
                        assert_eq!(
                            bits(m.mtp_hidden(&batch[j], &[])),
                            bits(m.mtp_hidden(&alone[j], &[])),
                            "{what} {quant:?}, step {step}, session {j}: the residual streams"
                        );
                        assert_eq!(alone[j].pos, batch[j].pos);
                        toks[j] = crate::sampler::argmax(&want[k]);
                    }
                }
            }
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    /// A mixture of experts in a batched step of 8 to 15 rows: the routed experts stay on the
    /// decode kernels with the dense matrices of the pass (`decode_rows` in `moe.rs`; they took
    /// the prompt's GEMM from 8 rows, and a row was then not its one-token step). The tiny
    /// Qwen3.5 with experts (recurrent layers; `forward_hidden_batch`) and the tiny Qwen4
    /// (`exp_forward_rows`), BF16, Q8 and Q4, 5, 8, 9, 12 and 15 rows.
    #[test]
    fn expert_rows_past_seven_match_one_token_steps() {
        crate::pool::init(3);
        for what in ["qwen35-moe", "qwen4"] {
            let dir = crate::testdir::path(&format!("cpu-moe-rows-{what}"));
            match what {
                "qwen4" => crate::qwen::tiny::write_qwen4(&dir, false).unwrap(),
                _ => crate::qwen::tiny::write(&dir, true, false).unwrap(),
            }
            let files = ModelFiles::open(&dir, true).unwrap();
            for quant in [Quant::Q8, Quant::Q4, Quant::Bf16] {
                let m = QwenModel::load(QwenConfig::load(&dir).unwrap(), &files, quant).unwrap();
                for n in [5u32, 8, 9, 12, 15] {
                    let prefill = |i: u32| {
                        let p: Vec<u32> = (0..4 + 5 * (i % 6)).map(|j| (i * 31 + j * 7 + 3) % 256).collect();
                        let mut s = m.new_session();
                        m.forward(&mut s, &p);
                        s
                    };
                    let mut alone: Vec<QwenSession> = (0..n).map(prefill).collect();
                    let mut batch: Vec<QwenSession> = (0..n).map(prefill).collect();
                    for step in 0..3u32 {
                        let toks: Vec<u32> = (0..n).map(|i| (i * 17 + step * 23 + 1) % 256).collect();
                        let want: Vec<Vec<f32>> = alone.iter_mut().zip(&toks).map(|(s, &t)| m.forward(s, &[t])).collect();
                        let mut refs: Vec<&mut QwenSession> = batch.iter_mut().collect();
                        let got = m.forward_batch(&mut refs, &toks);
                        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                            assert_eq!(bits(g), bits(w), "{what} {quant:?}, {n} rows, step {step}, row {i}");
                        }
                    }
                    assert_eq!(crate::kernels::decode_max_tokens(), 7);
                }
            }
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    /// The logits of a batched step (the server's concurrent requests, `crate::batch`) are those
    /// of each session's own one-token step, bit for bit, the head included.
    #[test]
    fn forward_batch_logits_match_one_token_steps() {
        crate::pool::init(3);
        let dir = tiny_llama("fbatch", 300, 64, 2, 9, &[]);
        let cfg = QwenConfig::load(&dir).unwrap();
        let files = ModelFiles::open(&dir, true).unwrap();
        // 5 sequences, 8 and 9 (one pass, past the default 7 columns)
        // and 17 (two passes, and the head in two).
        for (quant, n) in [Quant::Bf16, Quant::Q8, Quant::Q4]
            .into_iter()
            .flat_map(|q| [5u32, 8, 9, 17].map(|n| (q, n)))
        {
            let model = QwenModel::load(cfg.clone(), &files, quant).unwrap();
            let prompts: Vec<Vec<u32>> = (0..n)
                .map(|i| (0..4 + 3 * (i % 6)).map(|j| (i * 31 + j * 7) % 300).collect())
                .collect();
            let prefill = |p: &[u32]| {
                let mut s = model.new_session();
                model.forward_hidden_mm(&mut s, p, &[]);
                s
            };
            let mut alone: Vec<QwenSession> = prompts.iter().map(|p| prefill(p)).collect();
            let mut batch: Vec<QwenSession> = prompts.iter().map(|p| prefill(p)).collect();
            for step in 0..4u32 {
                let toks: Vec<u32> = (0..n).map(|i| (i * 17 + step * 23) % 300).collect();
                let want: Vec<Vec<f32>> = alone.iter_mut().zip(&toks).map(|(s, &t)| model.forward(s, &[t])).collect();
                let mut refs: Vec<&mut QwenSession> = batch.iter_mut().collect();
                let got = model.forward_batch(&mut refs, &toks);
                assert_eq!(got.len(), want.len());
                for (g, w) in got.iter().zip(&want) {
                    assert_eq!(bits(g), bits(w), "{quant:?}, {n} sequences, step {step}");
                }
            }
            // The widened kernels were this step's only.
            assert_eq!(crate::kernels::decode_max_tokens(), 7);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
