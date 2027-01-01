//! Gemma 4 / Gemma 3 models too large for their CUDA card (`crate::gpu::decode::HybridCell`):
//! the first layers on the host's CPU kernels, the others and the head as device plans, each
//! pass crossing once with the residual stream, where the plans of the whole model found no
//! room and every pass ran on the host (as `crate::qwen`'s hybrid plans do for its models).
//!
//! Decode steps take the device's one-token plan after the host's layers as a one-token pass;
//! prompts the device's prefill plan after the host's layers over the whole prompt;
//! speculative verification up to the CPU decode kernels' width the device's multi-token plan
//! after the host's layers as columns of those kernels (each token its one-token step's bits);
//! batched Glimmer rows share both the CPU projections and the GPU plan. Other passes (short prompts,
//! interventions, captures) are the host's alone, under `gpu::cpu_scope` so that no host
//! layer's weights are sent to the card. A pass the device fails finishes its layers on the
//! host from the residual stream the host's layers gave.

use super::{LayerCache, Model, Session};
use crate::gpu::decode::{CardPlan, DecodePlan, HybridPlans, Step};
use std::sync::Arc;

/// The plans of a split: the device's layers from `from`, one-token and prompt plans.
pub(crate) struct Hybrid {
    from: usize,
    step: Arc<dyn DecodePlan>,
    prefill: Option<Arc<dyn DecodePlan>>,
    /// The host layers' prompt plan whose weights go to the card at each step
    /// ([`crate::gpu::decode::card_front`]): long prompts run every layer on the device.
    front: Option<(Arc<dyn DecodePlan>, usize)>,
    /// What its plans take besides the layers ([`crate::gpu::decode::HybridRoom`]).
    room: crate::gpu::decode::HybridRoom,
}

impl Model<'_> {
    /// The layers a model too large for its CUDA card runs there (the others on the host's
    /// CPU, each pass crossing once), once a plan was asked for; None while the whole model's
    /// passes are the device's or the host's.
    pub fn device_layers(&self) -> Option<std::ops::Range<usize>> {
        self.hybrid.current().map(|h| h.from..self.cfg.num_hidden_layers)
    }

    /// Whether a session's passes may take a hybrid model's plans: no interventions or
    /// captures.
    pub(super) fn hybrid_session(sess: &Session) -> bool {
        !sess.iv.active() && sess.capture.is_empty()
    }

    /// The model's hybrid plans when its device weights do not fit the card, decided the first
    /// time a plan is asked for and looked at again while it runs
    /// ([`crate::gpu::decode::HybridCell`]); None when the whole model's plans are for the
    /// device (or for none).
    pub(super) fn hybrid(&self) -> Option<Arc<Hybrid>> {
        if !self.gpu_decode_on() {
            return None;
        }
        let be = crate::gpu::active()?;
        self.hybrid.get(|| self.build_hybrid(be), |cur, free| self.rehybrid(be, cur, free))
    }

    /// Whether the plans of all of the model's layers are not for the device: it is split, or
    /// too large for the card and waiting for room for a split.
    pub(super) fn hybrid_whole_off(&self) -> bool {
        self.hybrid().is_some() || self.hybrid.is_split()
    }

    /// The device bytes of each layer: its weights (every expert), the keys and values of
    /// [`crate::gpu::decode::HYBRID_KV_TOKENS`] positions (a sliding layer's ring at most,
    /// [`crate::gpu::decode::hybrid_window_rows`]).
    fn hybrid_layer_bytes(&self) -> Vec<u64> {
        let kv = self.hybrid_kv_bytes();
        let w = self.hybrid_weights(&|w: &crate::model::Lin| w.bytes());
        self.layers
            .iter()
            .zip(kv)
            .zip(w)
            .map(|((l, kv), w)| w + kv + l.moe.as_ref().map_or(0, |m| 4 * m.router.len() as u64))
            .collect()
    }

    /// The bytes `w` gives each layer's weights (every expert).
    fn hybrid_weights(&self, w: &dyn Fn(&crate::model::Lin) -> usize) -> Vec<u64> {
        (0..self.layers.len())
            .map(|l| self.hybrid_lins(l).iter().map(|x| w(x) as u64).sum())
            .collect()
    }

    /// Layer `l`'s weights a split's plans read (every expert).
    fn hybrid_lins(&self, l: usize) -> Vec<&crate::model::Lin<'_>> {
        let l = &self.layers[l];
        let mut v = l.dense_lins();
        if let Some(m) = &l.moe {
            v.extend(m.experts.lins().into_iter().flatten());
        }
        v
    }

    /// Frees the device copies of the weights of layers `0..upto`, the host's side of the
    /// split in use (`crate::gpu::decode::hybrid_release`).
    fn hybrid_release(&self, upto: usize) {
        crate::gpu::decode::hybrid_release((0..upto.min(self.layers.len())).flat_map(|l| self.hybrid_lins(l)));
    }

    /// The bytes of each layer's weights and of the head that the device holds already
    /// ([`crate::model::Lin::resident_bytes`]), which a split needs no room for.
    fn hybrid_resident(&self) -> (Vec<u64>, u64) {
        (
            self.hybrid_weights(&|w: &crate::model::Lin| w.resident_bytes()),
            self.head.resident_bytes() as u64,
        )
    }

    /// The bytes of each layer's device copy of its keys and values over
    /// [`crate::gpu::decode::HYBRID_KV_TOKENS`] positions.
    fn hybrid_kv_bytes(&self) -> Vec<u64> {
        let moe = self.layers.iter().any(|l| l.moe.is_some());
        self.layers
            .iter()
            .map(|l| {
                if !l.own_kv {
                    return 0;
                }
                let n = if l.sliding {
                    crate::gpu::decode::hybrid_window_rows(self.cfg.sliding_window, moe)
                } else {
                    crate::gpu::decode::HYBRID_KV_TOKENS
                };
                (n * 2 * crate::gpu::kv_copy_row_bytes(l.n_kv, l.hd)) as u64
            })
            .collect()
    }

    /// Per layer, the floats of its key row (0 without a cache of its own).
    fn hybrid_kv_rows(&self) -> Vec<usize> {
        self.layers.iter().map(|l| if l.own_kv { l.n_kv * l.hd } else { 0 }).collect()
    }

    /// What a split's plans take besides its layers, measured on the plans of the last layers
    /// (from the last one of each kind on: sliding or full attention, its heads, its MLP's
    /// width, routed experts, a cache of its own) and the head
    /// ([`crate::gpu::decode::HybridRoom::measure`]).
    fn hybrid_room(&self, be: &'static dyn crate::gpu::Backend) -> crate::gpu::decode::HybridRoom {
        let nl = self.cfg.num_hidden_layers;
        // (Gemma 4's last layer is a full-attention one: alone, it left out the sliding
        // layers' buffers.)
        let kind: Vec<_> = self
            .layers
            .iter()
            .map(|l| (l.sliding, l.hd, l.n_kv, l.inter, l.moe.is_some(), l.own_kv, l.k_eq_v))
            .collect();
        let last = crate::gpu::decode::hybrid_probe_from(&kind[..nl.min(kind.len())]);
        if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
            eprintln!("[gemma hybrid room: measured on the plans of layers {last}..{nl} and the head]");
        }
        let step = self
            .gpu_graph_mode(None, None, false, last..nl, true)
            .and_then(|g| be.decode_plan(&g));
        let prompt = self
            .gpu_graph_mode(None, Some(&[]), true, last..nl, true)
            .and_then(|g| be.decode_plan_prefill(&g, crate::qwen::prefill_plan_tokens()));
        crate::gpu::decode::HybridRoom::measure(step.as_deref(), prompt.as_deref(), &self.hybrid_kv_rows())
            .with_copies(self.hybrid_kv_bytes())
    }

    /// The whole model's one-token and prompt plans, as its whole plans are built, for
    /// [`crate::gpu::decode::hybrid_split`] to measure.
    fn hybrid_whole_plans(&self, be: &'static dyn crate::gpu::Backend) -> crate::gpu::decode::WholePlans {
        let nl = self.cfg.num_hidden_layers;
        let step = self
            .gpu_graph_mode(None, None, false, 0..nl, false)
            .and_then(|g| be.decode_plan(&g));
        let prompt = step.as_ref().and_then(|_| {
            self.gpu_graph_mode(None, Some(&[]), true, 0..nl, false)
                .and_then(|g| be.decode_plan_prefill(&g, crate::qwen::prefill_plan_tokens()))
        });
        (step, prompt)
    }

    /// The step and prompt plans of a split whose device layers start at `from`, and, when a
    /// build found no room on the device, the most bytes an allocation lacked
    /// ([`crate::gpu::decode::take_alloc_short`]).
    fn hybrid_plans(&self, be: &'static dyn crate::gpu::Backend, from: usize, card: bool) -> (Option<HybridPlans>, Option<u64>) {
        let nl = self.cfg.num_hidden_layers;
        let t0 = crate::clock::Instant::now();
        let _ = crate::gpu::decode::take_alloc_short();
        let built = self
            .gpu_graph_mode(None, None, false, from..nl, true)
            .and_then(|g| be.decode_plan(&g))
            .map(|s| {
                // The two prompt plans share an arena.
                let (p, f, short) = crate::gpu::decode::card_pair(
                    card,
                    || {
                        self.gpu_graph_mode(None, Some(&[]), true, from..nl, true)
                            .and_then(|g| be.decode_plan_prefill(&g, crate::qwen::prefill_plan_tokens()))
                    },
                    || self.hybrid_card_plan(be, from),
                );
                ((s, p, f), short)
            });
        let (built, short) = match built {
            Some((b, short)) => (Some(b), short),
            None => (None, crate::gpu::decode::take_alloc_short()),
        };
        if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
            eprintln!(
                "[hybrid plans from layer {from}: {} in {:.2}s]",
                match &built {
                    Some((_, Some(_), Some(_))) => "built, and the host layers' card plan",
                    Some((_, Some(_), None)) => "built",
                    Some((_, None, _)) => "a step plan only",
                    None => "none",
                },
                t0.elapsed().as_secs_f64()
            );
        }
        (built, short)
    }

    /// The prompt plan of the host layers `0..upto` of a split whose weights go to the card at
    /// each step ([`crate::gpu::decode::card_front`]); None with `OXINFER_GPU_CARD=0`, or
    /// where it cannot be built (a format without device kernels, no room).
    fn hybrid_card_plan(&self, be: &'static dyn crate::gpu::Backend, upto: usize) -> Option<CardPlan> {
        if !crate::gpu::decode::card_on() || upto == 0 {
            return None;
        }
        let p = crate::gpu::decode::card_scope(|| {
            let g = self.gpu_graph_mode(None, Some(&[]), true, 0..upto, false)?;
            let min = crate::gpu::decode::card_min_tokens(&g);
            be.decode_plan_prefill(&g, crate::qwen::prefill_plan_tokens()).map(|p| (p, min))
        });
        if p.is_none() && !crate::gpu::decode::card_measuring() && std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
            eprintln!("[hybrid: no card plan of layers 0..{upto}]");
        }
        p
    }

    /// The bytes of a card plan's two slots ([`Self::hybrid_card_plan`]) of every layer but
    /// the last (a split's host layers are fewer: the most it takes).
    fn hybrid_slot(&self) -> crate::gpu::decode::CardSlots {
        if !crate::gpu::decode::card_on() {
            return Default::default();
        }
        let g = crate::gpu::decode::card_scope(|| self.gpu_graph_mode(None, Some(&[]), true, 0..self.layers.len() - 1, false));
        crate::gpu::decode::card_slot_bytes(g.as_ref())
    }

    /// [`Self::hybrid`]'s decision, as `QwenModel`'s: a model whose device bytes fit an empty
    /// card keeps its whole plans; one that does not gets the last layers that fit the card's
    /// free memory less what the plans take ([`crate::gpu::decode::hybrid_split`]) and the head,
    /// fewer when a plan still finds no room, by what its allocation lacked
    /// ([`crate::gpu::decode::hybrid_build`]), or waits on the host for room for a useful split.
    /// `OXINFER_GPU_SPLIT=N`: N layers on the device (0: no hybrid plans). Not for models with
    /// per-layer embeddings or layers that read another layer's cache (Gemma 4 E2B / E4B, small
    /// enough for any card), bidirectional models or streamed weights that
    /// the device reads in place.
    fn build_hybrid(&self, be: &'static dyn crate::gpu::Backend) -> crate::gpu::decode::Split<Hybrid> {
        use crate::gpu::decode::{HybridFit, HybridRoom, Split, hybrid_initial, hybrid_split};
        let cfg = &self.cfg;
        let nl = cfg.num_hidden_layers;
        let policy = crate::gpu::decode::HybridPolicy::read();
        let forced = policy.forced();
        if forced == Some(0)
            || nl < 2
            || (self.stream.is_some() && !self.stream_copies())
            || self.ple.is_some()
            || cfg.bidirectional()
            || cfg.num_kv_shared_layers > 0
            || self.layers.iter().enumerate().any(|(l, y)| y.kv_src != l)
            || be.prefers_mapped_weights()
        {
            return Split::Whole;
        }
        let Some((free, total)) = be.device_memory() else {
            return Split::Whole;
        };
        let layer = self.hybrid_layer_bytes();
        let head = self.head.bytes() as u64;
        let whole = layer.iter().sum::<u64>() + head;
        let rows = self.hybrid_kv_rows();
        // (What the device holds before the room's probes, as `free` was read.)
        let resident0 = self.hybrid_resident();
        let total = policy.capacity(free, total, &resident0, self.stream.is_some());
        let (from, room) = match forced {
            Some(n) => (nl.saturating_sub(n), HybridRoom::measure(None, None, &rows)),
            None => match hybrid_split(
                free,
                total,
                &layer,
                head,
                &rows,
                &resident0,
                || self.hybrid_room(be),
                || self.hybrid_whole_plans(be),
            ) {
                Some(s) => s,
                None => return Split::Whole,
            },
        };
        // A measured native split can sometimes be replaced by a whole
        // model with just a subset of its BF16 matrices compressed.
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
        if forced.is_none()
            && from > 0
            && room.prompt_own != 0
            && self.stream.is_none()
            && self.layers.iter().all(|l| l.moe.is_none())
            && crate::cuda::dfloat11::fits_whole(be, &room, &layer, &self.head, (0..nl).flat_map(|i| self.hybrid_lins(i)), || {
                self.gpu_graph_mode(None, None, false, 0..nl, false)
            })
        {
            return Split::Whole;
        }
        // (The host layers' card plan and its slots, counted beside the plans; a split forced
        // by `OXINFER_GPU_SPLIT` counts nothing, and builds one.)
        // Host-side streamed weights can be evicted between layers. Do not
        // lend those mappings to a card plan across the whole prompt.
        let (from, room) = match forced {
            _ if self.stream.is_some() => (from, HybridRoom { card: false, ..room }),
            Some(_) => (
                from,
                HybridRoom {
                    card: crate::gpu::decode::card_on(),
                    ..room
                },
            ),
            None => crate::gpu::decode::hybrid_with_card((from, room), free, &layer, head, &resident0, self.hybrid_slot()),
        };
        let counted = room.with_layers(&layer);
        let resident = || self.hybrid_resident();
        let fit = HybridFit {
            be,
            upto: nl,
            beside: room.margin + head,
            resident: &resident,
            release: &|upto| self.hybrid_release(upto),
            head: true,
        };
        // (The host layers' weights the room's probes sent up, freed before the build looks at
        // the free memory again: a split counting the card plan has host layers where the
        // whole model's plans, measured, had sent up every layer's.)
        self.hybrid_release(from);
        let built = hybrid_initial(&counted, from, Some(fit), policy, |from| self.hybrid_plans(be, from, room.card));
        let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
        let why = match forced {
            Some(_) => "OXINFER_GPU_SPLIT".to_string(),
            None => format!("the model's {:.1} GiB do not fit the card ({:.1} GiB)", gb(whole), gb(total)),
        };
        match built {
            Split::Built((from, (s, p, f))) => {
                self.hybrid_release(from);
                if let Some(stream) = &self.stream {
                    stream.prefetch_prefix(self.layer_unit(from));
                }
                eprintln!("[device: {why}: layers {from}..{nl} on the device, 0..{from} on the host]");
                Split::Built(Hybrid {
                    from,
                    step: Arc::from(s),
                    prefill: p.map(Arc::from),
                    front: f.map(|(p, n)| (Arc::from(p), n)),
                    room,
                })
            }
            Split::NoRoom => {
                self.hybrid_release(nl);
                eprintln!("[device: {why}, and has no room for a split now: the host runs it until there is]");
                Split::NoRoom
            }
            Split::Whole => Split::Whole,
        }
    }

    /// [`Self::hybrid`]'s look at a split while the model runs (`free` MB free on the card):
    /// room for clearly more of the layers there builds the plans of the new split beside the
    /// old ones.
    fn rehybrid(&self, be: &'static dyn crate::gpu::Backend, cur: &Hybrid, free: usize) -> crate::gpu::decode::Relook<Hybrid> {
        use crate::gpu::decode::{
            Build, HybridFit, Relook, Split, hybrid_better, hybrid_build, hybrid_from, hybrid_kv_need, hybrid_last, hybrid_less,
            kv_copies_held_by,
        };
        if crate::gpu::decode::HybridPolicy::read().forced().is_some() {
            return Relook::Keep;
        }
        let nl = self.cfg.num_hidden_layers;
        let layer = cur.room.with_layers(&self.hybrid_layer_bytes());
        // (Besides the new plans' buffers, the room the device layers' KV copies still take.)
        let kv = hybrid_kv_need(self.hybrid_kv_bytes()[cur.from..].iter().sum(), kv_copies_held_by(&*cur.step));
        let beside = cur.room.margin_beside(cur.from) + kv;
        let from = hybrid_from(
            &hybrid_less(&layer, &self.hybrid_resident().0),
            cur.from,
            ((free as u64) << 20).saturating_sub(beside),
        )
        .max(1);
        if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
            eprintln!(
                "[hybrid look: {free} MB free, {} MB of it for the device layers' KV copies to come: layers from {from}]",
                kv >> 20
            );
        }
        if !hybrid_better(cur.from, from, nl) {
            return Relook::Keep;
        }
        // (Plans that find no room: fewer of the layers, as long as clearly more than now.)
        let resident = || self.hybrid_resident();
        let fit = HybridFit {
            be,
            upto: cur.from,
            beside,
            resident: &resident,
            release: &|upto| self.hybrid_release(upto),
            head: false,
        };
        let built = hybrid_build(&layer, from, hybrid_last(nl, Some(cur.from)), Some(fit), |from| {
            match self.hybrid_plans(be, from, cur.room.card) {
                (Some((s, Some(p), f)), _) => Build::Plans((s, p, f)),
                (_, Some(short)) => Build::Short(short),
                _ => Build::Never,
            }
        });
        match built {
            Split::Built((from, (s, p, f))) => {
                self.hybrid_release(from);
                if let Some(stream) = &self.stream {
                    stream.prefetch_prefix(self.layer_unit(from));
                }
                eprintln!(
                    "[device: room for more of the model: layers {from}..{nl} on the device, 0..{from} on the host (were {}..{nl})]",
                    cur.from
                );
                let old = cur.from as u64;
                self.gpu_plans.forget(|k| k >> 58 == 1 && (k >> 16) & 0xffff == old);
                Relook::Built(Hybrid {
                    from,
                    step: Arc::from(s),
                    prefill: Some(Arc::from(p)),
                    front: f.map(|(p, n)| (Arc::from(p), n)),
                    room: cur.room.clone(),
                })
            }
            _ => {
                self.hybrid_release(cur.from);
                crate::gpu::decode::release_uploads();
                Relook::NoRoom
            }
        }
    }

    /// The multi-token plan of the device's layers from `from`, `tokens` rows (`fast`: on the
    /// batched fast-verification kernels), compiled on first use.
    fn hybrid_multi_plan(&self, from: usize, tokens: usize, fast: bool) -> Option<Arc<dyn DecodePlan>> {
        let fast = fast && tokens > 1;
        let key = (1u64 << 58) | ((fast as u64) << 57) | ((from as u64) << 16) | tokens as u64;
        self.gpu_plans.get(key, || {
            let be = crate::gpu::active()?;
            let g = self.gpu_graph_mode(None, Some(&[]), false, from..self.cfg.num_hidden_layers, true)?;
            if fast {
                be.decode_plan_multi_fast(&g, tokens)
            } else {
                be.decode_plan_multi(&g, tokens)
            }
        })
    }

    /// Most tokens of a hybrid verification pass: what the CPU's decode kernels take as columns
    /// with the bits of one-token passes (7 for bf16 weights).
    fn hybrid_cols(&self) -> usize {
        let bf16 = self
            .layers
            .first()
            .is_some_and(|l| matches!(l.q.as_ref(), crate::gpu::WeightRef::Bf16(_)));
        if bf16 { 7 } else { crate::kernels::decode_max_tokens() }
    }

    /// The host's layers `0..upto` of a pass over `tokens`: the residual stream entering layer
    /// `upto`, `[t, hidden]`, their keys and values in the session's caches, its position where
    /// it was.
    fn host_front(&self, sess: &mut Session, tokens: &[u32], upto: usize) -> Vec<f32> {
        let start = sess.pos;
        let x = self.forward_cpu_part(sess, tokens, &[], None, upto);
        sess.pos = start;
        x
    }

    /// [`Self::host_front`] on the device: the host layers' card plan `front`
    /// ([`crate::gpu::decode::card_front`], their weights sent to the card at each step), the
    /// rest of the tokens on the host should a chunk fail there.
    fn card_front(&self, front: &dyn DecodePlan, sess: &mut Session, tokens: &[u32], upto: usize) -> Vec<f32> {
        let (t, h) = (tokens.len(), self.cfg.hidden_size);
        let start = sess.pos;
        let mut x0 = Vec::with_capacity(t * h);
        for &tok in tokens {
            x0.extend_from_slice(&self.embed_scaled(tok));
        }
        let rope = |pos: usize, m: usize| self.rope_rows(pos, m);
        // (The device layers' KV copies the split counted, a sliding layer's as its ring's
        // rows: a session keeps the card plan's copies in what its own leave of them.)
        let moe = self.layers.iter().any(|l| l.moe.is_some());
        let planned: Vec<(u64, usize)> = self.layers[upto..]
            .iter()
            .zip(&self.hybrid_kv_bytes()[upto..])
            .filter(|&(_, &b)| b > 0)
            .map(|(l, &b)| {
                let rows = if l.sliding {
                    crate::gpu::decode::hybrid_window_rows(self.cfg.sliding_window, moe)
                } else {
                    crate::gpu::decode::HYBRID_KV_TOKENS
                };
                (b, rows)
            })
            .collect();
        let (mut x, c) = {
            let _timer = crate::prof::start(crate::prof::Cat::Matmul);
            let Session { caches, gpu, .. } = sess;
            let mut kv: Vec<&mut LayerCache> = caches[..upto].iter_mut().flatten().collect();
            crate::gpu::decode::card_front(front, start, &x0, h, h, &rope, &mut kv, &mut [], gpu, &planned)
        };
        if c < t {
            // (The rest on the host, from where the device stopped.)
            sess.pos = start + c;
            x.extend_from_slice(&self.host_front(sess, &tokens[c..], upto));
        }
        sess.pos = start;
        x
    }

    /// The device's layers `from..` of a pass it failed, on the host from the residual stream
    /// `x` its host layers gave: the final-normed hidden states, the session past the tokens.
    fn host_back(&self, sess: &mut Session, tokens: &[u32], x: Vec<f32>, from: usize) -> Vec<f32> {
        self.forward_cpu_part(sess, tokens, &[], Some((from, x)), self.cfg.num_hidden_layers)
    }

    /// One pass of `plan` (the device's layers from `from`) over `t` tokens whose residual
    /// stream entering them is `x`: whether the device ran it.
    #[allow(clippy::too_many_arguments)]
    fn hybrid_run(
        &self,
        plan: &dyn DecodePlan,
        sess: &mut Session,
        from: usize,
        t: usize,
        x: &[f32],
        hidden: &mut [f32],
        logits: Option<&mut [f32]>,
    ) -> bool {
        let _timer = crate::prof::start(crate::prof::Cat::Matmul);
        let cs = self.rope_rows(sess.pos, t);
        let Session { caches, gpu, pos, .. } = sess;
        let mut kv: Vec<&mut LayerCache> = caches[from..].iter_mut().flatten().collect();
        plan.step(
            gpu,
            Step {
                pos: *pos,
                t,
                rope_cs: &cs,
                x,
                x2: &[],
                kv: &mut kv,
                states: &mut [],
                hidden,
                logits,
                params: None,
                capture: None,
                scratch: false,
                states_kept: false,
            },
        )
    }

    /// A decode step of a split model: the final-normed hidden state and, if wanted, the
    /// (softcapped) logits.
    pub(super) fn hybrid_step(&self, hy: &Hybrid, sess: &mut Session, tok: u32, want_logits: bool) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
        let x = self.host_front(sess, &[tok], hy.from);
        Some(self.hybrid_finish(hy, sess, tok, &x, want_logits))
    }

    /// Gemma and Glimmer decode on the CPU, including the CPU layers of a Glimmer split.
    /// Each projection reads its weights for several sessions at once.
    /// Balance the sessions across groups no wider than the decode
    /// kernels, so each projection keeps the bits of a one-token step.
    pub(super) fn host_rows(&self, hy: Option<&Hybrid>, sess: &mut [&mut Session], tokens: &[u32]) -> Vec<Vec<f32>> {
        let (b, h) = (tokens.len(), self.cfg.hidden_size);
        let upto = hy.map_or(self.layers.len(), |p| p.from);
        let mut x = vec![0.; b * h];
        let hy = {
            let _wide = crate::kernels::decode_max_scope(b);
            let groups = b.div_ceil(crate::kernels::decode_max_tokens());
            let _cpu = crate::gpu::cpu_scope(true);
            let _planes = self.act_planes.map(|p| crate::quant::act_planes_scope_at_least(p.0));
            let _gemm = crate::kernels::prompt_gemm_scope(self.prompt_gemm);
            let pli = self.input_rows(tokens, &[], &mut x, b.div_ceil(groups));
            let p = self.cfg.hidden_size_per_layer_input * self.cfg.num_hidden_layers;
            let mut ranges = Vec::with_capacity(groups);
            let mut start = 0;
            for i in 0..groups {
                let end = start + b / groups + usize::from(i < b % groups);
                let positions: Vec<_> = sess[start..end].iter().map(|s| s.pos).collect();
                let sliding = crate::kernels::rope_tables(&positions, &self.inv_freq_sliding);
                let full = crate::kernels::rope_tables(&positions, &self.inv_freq_full);
                ranges.push((start..end, sliding, full));
                start = end;
            }
            for (l, layer) in self.layers.iter().take(upto).enumerate() {
                // With streamed weights, keep this layer through every group.
                let _unit = crate::stream::enter(&self.stream, self.layer_unit(l));
                for (r, sliding, full) in &ranges {
                    let rope = if layer.sliding { sliding } else { full };
                    self.layer_forward(
                        l,
                        layer,
                        &mut x[r.start * h..r.end * h],
                        r.len(),
                        pli.as_ref().map(|inputs| &inputs[r.start * p..r.end * p]),
                        &mut sess[r.clone()],
                        rope,
                        None,
                        None,
                    );
                }
            }
            // A solo step ends the layer precision scopes before the
            // head. In particular, Gemma 4 MoE uses three activation
            // planes in the layers and only two in the projection.
            drop(_planes);
            drop(_gemm);
            let Some(hy) = hy else {
                crate::kernels::rmsnorm_f32w_rows_inplace(&mut x, h, &self.final_norm, self.cfg.rms_norm_eps as f32);
                for s in sess {
                    s.pos += 1;
                }
                let _unit = crate::stream::enter(&self.stream, self.layer_unit(self.layers.len()));
                let mut result = Vec::with_capacity(b);
                for (r, _, _) in ranges {
                    let logits = self.softcap(self.project_logits(&x[r.start * h..r.end * h], r.len()));
                    result.extend(logits.chunks_exact(self.cfg.vocab_size).map(<[f32]>::to_vec));
                }
                return result;
            };
            hy
        };
        // Even when the CPU projections needed two passes, send all
        // residuals together. Each row still has its own cache and slot.
        if let Some(plan) = self.hybrid_multi_plan(hy.from, 8, crate::batch::fast_for(b)) {
            let _timer = crate::prof::start(crate::prof::Cat::Matmul);
            if let Some(rows) = self.finish_device_rows(&*plan, hy.from, sess, &x, &[]) {
                return rows;
            }
        }
        // Never replay the CPU layers, whose caches already contain this
        // token. The one-token plan can still run if the batched one failed.
        sess.iter_mut()
            .zip(tokens)
            .zip(x.chunks_exact(h))
            .map(|((s, &tok), row)| {
                let (hidden, logits) = self.hybrid_finish(hy, s, tok, row, true);
                if crate::batch::prompt_head::<Session>(s) {
                    self.logits_device(&hidden, 1)
                } else {
                    logits.unwrap()
                }
            })
            .collect()
    }

    fn hybrid_finish(&self, hy: &Hybrid, sess: &mut Session, tok: u32, x: &[f32], want_logits: bool) -> (Vec<f32>, Option<Vec<f32>>) {
        let cfg = &self.cfg;
        let mut hidden = vec![0f32; cfg.hidden_size];
        let mut logits = want_logits.then(|| vec![0f32; cfg.vocab_size]);
        if !self.hybrid_run(&*hy.step, sess, hy.from, 1, x, &mut hidden, logits.as_deref_mut()) {
            let hs = self.host_back(sess, &[tok], x.to_vec(), hy.from);
            let l = want_logits.then(|| self.logits(&hs, 1));
            return (hs, l);
        }
        sess.pos += 1;
        (hidden, logits)
    }

    /// A prompt pass of a split model: the host's layers over all of `tokens`, then the
    /// device's prefill plan chunk by chunk; the final-normed hidden states. None (nothing
    /// changed) without a prompt plan.
    pub(super) fn hybrid_prefill(&self, hy: &Hybrid, sess: &mut Session, tokens: &[u32]) -> Option<Vec<f32>> {
        let plan = hy.prefill.clone()?;
        let (t, h, from) = (tokens.len(), self.cfg.hidden_size, hy.from);
        let n = plan.tokens();
        // The prompt's keys and values come down chunk by chunk: room for all of them at once.
        let ahead = crate::generate::prompt_ahead();
        for c in sess.caches.iter_mut().flatten() {
            c.reserve(t + ahead);
        }
        let t0 = crate::clock::Instant::now();
        // (A long prompt: the host layers on the device too, their weights sent to it.)
        let x = match hy.front.as_ref().filter(|f| t >= crate::gpu::decode::card_min(f.1)) {
            Some((f, _)) => self.card_front(&**f, sess, tokens, from),
            None => self.host_front(sess, tokens, from),
        };
        let t1 = crate::clock::Instant::now();
        let mut hidden = vec![0f32; t * h];
        let mut c = 0;
        while c < t {
            let m = n.min(t - c);
            if !self.hybrid_run(&*plan, sess, from, m, &x[c * h..(c + m) * h], &mut hidden[c * h..(c + m) * h], None) {
                break;
            }
            sess.pos += m;
            c += m;
        }
        let t2 = crate::clock::Instant::now();
        // (A pass the device did not finish, its copy of the caches finding no room say: its
        // layers on the host for the rest, from the host layers' output.)
        if c < t {
            let hs = self.host_back(sess, &tokens[c..], x[c * h..].to_vec(), from);
            hidden.truncate(c * h);
            hidden.extend_from_slice(&hs);
        }
        if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
            let back = if c < t {
                format!(
                    ", then the host for layers {from}.. over the last {} tokens {:.0} ms",
                    t - c,
                    t2.elapsed().as_secs_f64() * 1e3
                )
            } else {
                String::new()
            };
            eprintln!(
                "[hybrid prompt of {t} tokens: host layers 0..{from} {:.0} ms, device {:.0} ms{back}]",
                t1.duration_since(t0).as_secs_f64() * 1e3,
                t2.duration_since(t1).as_secs_f64() * 1e3
            );
        }
        Some(hidden)
    }

    /// A verification pass of a split model (up to [`Self::hybrid_cols`] tokens): the
    /// final-normed hidden states and the (softcapped) logits of every token, each its
    /// one-token step's bits. None (nothing changed) for longer passes.
    pub(super) fn hybrid_verify(&self, hy: &Hybrid, sess: &mut Session, tokens: &[u32], fast: bool) -> Option<(Vec<f32>, Vec<f32>)> {
        let t = tokens.len();
        if t > self.hybrid_cols() || !Self::hybrid_session(sess) {
            return None;
        }
        let plan = match t {
            1 => hy.step.clone(),
            _ => self.hybrid_multi_plan(hy.from, if t <= 8 { 8 } else { 16 }, fast)?,
        };
        let (h, v) = (self.cfg.hidden_size, self.cfg.vocab_size);
        let x = self.host_front(sess, tokens, hy.from);
        let mut hidden = vec![0f32; t * h];
        let mut logits = vec![0f32; t * v];
        if !self.hybrid_run(&*plan, sess, hy.from, t, &x, &mut hidden, Some(&mut logits)) {
            let hs = self.host_back(sess, tokens, x, hy.from);
            let l = self.logits(&hs, t);
            return Some((hs, l));
        }
        sess.pos += t;
        Some((hidden, logits))
    }
}
