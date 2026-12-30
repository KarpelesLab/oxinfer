//! Nemotron-H models too large for their CUDA card (`crate::gpu::decode::HybridCell`): the
//! first blocks on the host's CPU kernels, the others and the head as device plans, each pass
//! crossing once with the residual stream, where the plans of the whole model found no room
//! and every pass ran on the host (as `crate::qwen`'s hybrid plans do for Gated DeltaNet
//! models). Each Mamba-2 block's states and each attention block's cache stay on the side that
//! runs the block: the host's in the session, the device's copies of its own blocks' as for
//! whole plans.
//!
//! Decode steps take the device's one-token plan after the host's blocks as a one-token pass;
//! prompts the device's prefill plan after the host's blocks over the whole prompt; batched
//! rows run as one-token steps one after the other. Other passes (interventions, captured
//! features, another time step floor) are the host's alone, under `gpu::cpu_scope` so that no
//! host block's weights are sent to the card. A pass the device fails finishes its blocks on
//! the host from the residual stream the host's blocks gave (running every block again would
//! add the tokens twice to the host blocks' states).

use super::{LayerState, Mixer, NemotronModel, NemotronSession};
use crate::gpu::decode::{DecodePlan, Step};
use crate::model::LayerCache;
use std::sync::Arc;

/// The plans of a split: the device's blocks from `from`, one-token and prompt plans.
pub(crate) struct Hybrid {
    from: usize,
    step: Arc<dyn DecodePlan>,
    prefill: Option<Arc<dyn DecodePlan>>,
    /// The host blocks' prompt plan whose weights go to the card at each step
    /// ([`crate::gpu::decode::card_front`]): long prompts run every block on the device.
    front: Option<(Arc<dyn DecodePlan>, usize)>,
    /// What its plans take besides the blocks ([`crate::gpu::decode::HybridRoom`]).
    room: crate::gpu::decode::HybridRoom,
}

/// What a split's build makes ([`NemotronModel::hybrid_plans`]): the device blocks' one-token
/// and prompt plans, the host blocks' card plan.
type HybridPlans = (Box<dyn DecodePlan>, Option<Box<dyn DecodePlan>>, Option<CardPlan>);

/// A split's host layers' card plan and the fewest tokens of a prompt it runs
/// ([`crate::gpu::decode::card_min_tokens`]).
type CardPlan = (Box<dyn DecodePlan>, usize);

impl NemotronModel<'_> {
    /// The blocks a model too large for its CUDA card runs there (the others on the host's
    /// CPU, each pass crossing once), once a plan was asked for; None while the whole model's
    /// passes are the device's or the host's.
    pub fn device_layers(&self) -> Option<std::ops::Range<usize>> {
        self.hybrid.current().map(|h| h.from..self.layers.len())
    }

    /// The model's hybrid plans when its device weights do not fit the card, decided the first
    /// time a plan is asked for and looked at again while it runs
    /// ([`crate::gpu::decode::HybridCell`]); None when the whole model's plans are for the
    /// device (or for none).
    pub(super) fn hybrid(&self) -> Option<Arc<Hybrid>> {
        if !crate::gpu::decode_enabled() || crate::gpu::withheld() || self.host_only {
            return None;
        }
        let be = crate::gpu::active()?;
        self.hybrid.get(|| self.build_hybrid(be), |cur, free| self.rehybrid(be, cur, free))
    }

    /// Whether the plans of all of the model's blocks are not for the device: it is split, or
    /// too large for the card and waiting for room for a split.
    pub(super) fn hybrid_whole_off(&self) -> bool {
        self.hybrid().is_some() || self.hybrid.is_split()
    }

    /// The device bytes of each block: its weights (every expert), the keys and values of
    /// [`crate::gpu::decode::HYBRID_KV_TOKENS`] positions, a Mamba-2 block's states (two sets:
    /// a step writes the new ones beside the old).
    fn hybrid_layer_bytes(&self) -> Vec<u64> {
        let c = &self.cfg;
        let states = ((c.conv_kernel - 1) * c.conv_dim() + c.mamba_inner() * c.ssm_state_size) * 4 * 2;
        let w = self.hybrid_weights(&|w: &crate::model::Lin| w.bytes());
        self.layers
            .iter()
            .zip(w)
            .zip(self.hybrid_kv_bytes())
            .map(|((l, w), kv)| {
                w + (match &l.mixer {
                    Mixer::Mamba(_) => states,
                    Mixer::Attn(_) => kv as usize,
                    Mixer::Moe(m) => 4 * m.router.len(),
                    Mixer::Mlp(_) => 0,
                }) as u64
            })
            .collect()
    }

    /// The bytes of each block's device copy of its keys and values over
    /// [`crate::gpu::decode::HYBRID_KV_TOKENS`] positions (0 but for attention blocks).
    fn hybrid_kv_bytes(&self) -> Vec<u64> {
        let c = &self.cfg;
        let kv_row = 2 * crate::gpu::kv_copy_row_bytes(c.num_key_value_heads, c.head_dim);
        self.layers
            .iter()
            .map(|l| match l.mixer {
                Mixer::Attn(_) => (crate::gpu::decode::HYBRID_KV_TOKENS * kv_row) as u64,
                _ => 0,
            })
            .collect()
    }

    /// The bytes `w` gives each block's weights (every expert).
    fn hybrid_weights(&self, w: &dyn Fn(&crate::model::Lin) -> usize) -> Vec<u64> {
        (0..self.layers.len())
            .map(|l| self.hybrid_lins(l).iter().map(|x| w(x) as u64).sum())
            .collect()
    }

    /// Block `l`'s weights a split's plans read (every expert).
    fn hybrid_lins(&self, l: usize) -> Vec<&crate::model::Lin<'_>> {
        match &self.layers[l].mixer {
            Mixer::Mamba(m) => vec![&m.in_proj, &m.out_proj],
            Mixer::Attn(a) => vec![&a.q, &a.k, &a.v, &a.o],
            Mixer::Moe(m) => [&m.shared.up, &m.shared.down]
                .into_iter()
                .chain(m.up.iter().chain(&m.down))
                .collect(),
            Mixer::Mlp(m) => vec![&m.up, &m.down],
        }
    }

    /// Frees the device copies of the weights of blocks `0..upto`, the host's side of the
    /// split in use (`crate::gpu::decode::hybrid_release`).
    fn hybrid_release(&self, upto: usize) {
        crate::gpu::decode::hybrid_release((0..upto.min(self.layers.len())).flat_map(|l| self.hybrid_lins(l)));
    }

    /// The bytes of each block's weights and of the head that the device holds already
    /// ([`crate::model::Lin::resident_bytes`]), which a split needs no room for.
    fn hybrid_resident(&self) -> (Vec<u64>, u64) {
        (
            self.hybrid_weights(&|w: &crate::model::Lin| w.resident_bytes()),
            self.lm_head.resident_bytes() as u64,
        )
    }

    /// Per block, the floats of its key row (0 but for attention blocks).
    fn hybrid_kv_rows(&self) -> Vec<usize> {
        let row = self.cfg.num_key_value_heads * self.cfg.head_dim;
        self.layers
            .iter()
            .map(|l| if matches!(l.mixer, Mixer::Attn(_)) { row } else { 0 })
            .collect()
    }

    /// What a split's plans take besides its blocks, measured on the plans of the last blocks
    /// (from the last one of each kind on) and the head
    /// ([`crate::gpu::decode::HybridRoom::measure`]).
    fn hybrid_room(&self, be: &'static dyn crate::gpu::Backend) -> crate::gpu::decode::HybridRoom {
        // (From the last block of each kind on, Mamba-2, attention and routed experts: a prompt
        // plan's buffers are its blocks' kinds' at most. The last block alone,
        // Nemotron-3.5-Lightning's routed experts, left out the attention's: its device
        // blocks' prompt plan took 34 MB more than counted, and its card plan as much.)
        let nl = self.layers.len();
        let last_of = |f: fn(&Mixer) -> bool| (0..nl).rev().find(|&l| f(&self.layers[l].mixer));
        let last = [
            last_of(|m| matches!(m, Mixer::Mamba(_))),
            last_of(|m| matches!(m, Mixer::Attn(_))),
            last_of(|m| matches!(m, Mixer::Moe(_))),
        ]
        .into_iter()
        .flatten()
        .fold(nl - 1, usize::min);
        if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
            eprintln!("[nemotron hybrid room: measured on the plans of blocks {last}..{nl} and the head]");
        }
        let step = self.gpu_graph_from(false, true, last).and_then(|g| be.decode_plan(&g));
        let prompt = self
            .gpu_graph_from(false, false, last)
            .and_then(|g| be.decode_plan_prefill(&g, crate::qwen::prefill_plan_tokens()));
        crate::gpu::decode::HybridRoom::measure(step.as_deref(), prompt.as_deref(), &self.hybrid_kv_rows())
            .with_copies(self.hybrid_kv_bytes())
    }

    /// The whole model's one-token and prompt plans, as its whole plans are built, for
    /// [`crate::gpu::decode::hybrid_split`] to measure.
    fn hybrid_whole_plans(&self, be: &'static dyn crate::gpu::Backend) -> crate::gpu::decode::WholePlans {
        let step = self.gpu_graph(false, true).and_then(|g| be.decode_plan(&g));
        let prompt = step.as_ref().and_then(|_| {
            self.gpu_graph(false, false)
                .and_then(|g| be.decode_plan_prefill(&g, crate::qwen::prefill_plan_tokens()))
        });
        (step, prompt)
    }

    /// The step and prompt plans of a split whose device blocks start at `from`, and, when a
    /// build found no room on the device, the most bytes an allocation lacked
    /// ([`crate::gpu::decode::take_alloc_short`]).
    fn hybrid_plans(&self, be: &'static dyn crate::gpu::Backend, from: usize, card: bool) -> (Option<HybridPlans>, Option<u64>) {
        let t0 = crate::clock::Instant::now();
        let _ = crate::gpu::decode::take_alloc_short();
        let built = self.gpu_graph_from(false, true, from).and_then(|g| be.decode_plan(&g)).map(|s| {
            // (The host blocks' card plan in the arena of the device blocks' prompt plan: one
            // that finds no room leaves the split's long prompts to the host as before.)
            let (p, f, short) = crate::gpu::decode::card_pair(
                card,
                || {
                    self.gpu_graph_from(false, false, from)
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
                "[nemotron hybrid plans from layer {from}: {} in {:.2}s]",
                match &built {
                    Some((_, Some(_), Some(_))) => "built, and the host blocks' card plan",
                    Some((_, Some(_), None)) => "built",
                    Some((_, None, _)) => "a step plan only",
                    None => "none",
                },
                t0.elapsed().as_secs_f64()
            );
        }
        (built, short)
    }

    /// The prompt plan of the host blocks `0..upto` of a split whose weights go to the card at
    /// each step ([`crate::gpu::decode::card_front`]); None with `OXINFER_GPU_CARD=0`, or
    /// where it cannot be built (a format without device kernels, no room).
    fn hybrid_card_plan(&self, be: &'static dyn crate::gpu::Backend, upto: usize) -> Option<CardPlan> {
        if !crate::gpu::decode::card_on() || upto == 0 {
            return None;
        }
        let p = crate::gpu::decode::card_scope(|| {
            let g = self.gpu_graph_part(false, false, 0..upto)?;
            let min = crate::gpu::decode::card_min_tokens(&g);
            be.decode_plan_prefill(&g, crate::qwen::prefill_plan_tokens()).map(|p| (p, min))
        });
        if p.is_none() && !crate::gpu::decode::card_measuring() && std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
            eprintln!("[nemotron hybrid: no card plan of blocks 0..{upto}: long prompts run them on the host]");
        }
        p
    }

    /// The bytes of a card plan's two slots ([`Self::hybrid_card_plan`]) of every layer but
    /// the last (a split's host layers are fewer: the most it takes).
    fn hybrid_slot(&self) -> crate::gpu::decode::CardSlots {
        if !crate::gpu::decode::card_on() {
            return Default::default();
        }
        let g = crate::gpu::decode::card_scope(|| self.gpu_graph_part(false, false, 0..self.layers.len() - 1));
        crate::gpu::decode::card_slot_bytes(g.as_ref())
    }

    /// [`Self::hybrid`]'s decision, as `QwenModel`'s: a model whose device bytes fit an empty
    /// card keeps its whole plans; one that does not gets the last blocks that fit the card's
    /// free memory less what the plans take ([`crate::gpu::decode::hybrid_split`]) and the head,
    /// fewer when a plan still finds no room, by what its allocation lacked
    /// ([`crate::gpu::decode::hybrid_build`]), or waits on the host for room for a useful split.
    /// `OXINFER_GPU_SPLIT=N`: N blocks on the device (0: no hybrid plans). Not on a device that
    /// maps the host's weights (unified memory: [`Self::host_only`] decides there).
    fn build_hybrid(&self, be: &'static dyn crate::gpu::Backend) -> crate::gpu::decode::Split<Hybrid> {
        use crate::gpu::decode::{Build, HybridFit, HybridRoom, Split, hybrid_build, hybrid_last, hybrid_split};
        let nl = self.layers.len();
        let policy = crate::gpu::decode::HybridPolicy::read();
        let forced = policy.forced();
        if forced == Some(0) || nl < 2 || be.prefers_mapped_weights() {
            return Split::Whole;
        }
        let Some((free, total)) = be.device_memory() else {
            return Split::Whole;
        };
        let layer = self.hybrid_layer_bytes();
        let head = self.lm_head.bytes() as u64;
        let whole = layer.iter().sum::<u64>() + head;
        let rows = self.hybrid_kv_rows();
        // (What the device holds before the room's probes, as `free` was read.)
        let resident0 = self.hybrid_resident();
        let total = policy.capacity(free, total, &resident0, false);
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
        // (The host blocks' card plan and its slots, counted beside the plans; a split forced
        // by `OXINFER_GPU_SPLIT` counts nothing, and builds one.)
        let (from, room) = match forced {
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
        // (The host blocks' weights the room's probes sent up, freed before the build looks at
        // the free memory again: a split counting the card plan has host blocks where the
        // whole model's plans, measured, had sent up every block's.)
        self.hybrid_release(from);
        let built = hybrid_build(&counted, from, hybrid_last(nl, None), Some(fit), |from| {
            match self.hybrid_plans(be, from, room.card) {
                // (A prompt plan without room: more blocks to the host, as for the steps.)
                (Some((_, None, _)) | None, Some(short)) => Build::Short(short),
                (None, None) => Build::Never,
                (Some(p), _) => Build::Plans(p),
            }
        });
        let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
        let why = match forced {
            Some(_) => "OXINFER_GPU_SPLIT".to_string(),
            None => format!("the model's {:.1} GiB do not fit the card ({:.1} GiB)", gb(whole), gb(total)),
        };
        match built {
            Split::Built((from, (s, p, f))) => {
                self.hybrid_release(from);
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
    /// room for clearly more of the blocks there builds the plans of the new split beside the
    /// old ones.
    fn rehybrid(&self, be: &'static dyn crate::gpu::Backend, cur: &Hybrid, free: usize) -> crate::gpu::decode::Relook<Hybrid> {
        use crate::gpu::decode::{
            Build, HybridFit, Relook, Split, hybrid_better, hybrid_build, hybrid_from, hybrid_kv_need, hybrid_last, hybrid_less,
            kv_copies_held_by,
        };
        if crate::gpu::decode::HybridPolicy::read().forced().is_some() {
            return Relook::Keep;
        }
        let nl = self.layers.len();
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

    /// The one-token plan of the device's blocks from `from` with the head of
    /// [`Self::load_head_rows`] (`rows`), compiled on first use.
    fn hybrid_rows_plan(&self, from: usize) -> Option<Arc<dyn DecodePlan>> {
        let key = (1u64 << 58) | ((from as u64) << 16) | 1;
        self.gpu_plans.get(key, || {
            let be = crate::gpu::active()?;
            be.decode_plan(&self.gpu_graph_from(true, true, from)?)
        })
    }

    /// The host's blocks `0..upto` of a pass over `tokens`: the residual stream entering block
    /// `upto`, `[t, hidden]`, their states and caches in the session, its position where it
    /// was.
    fn host_front(&self, sess: &mut NemotronSession, tokens: &[u32], mm: &[(usize, &[f32])], upto: usize) -> Vec<f32> {
        self.forward_host_part(sess, tokens, mm, &[], &mut Vec::new(), None, upto)
    }

    /// [`Self::host_front`] on the device: the host blocks' card plan `front`
    /// ([`crate::gpu::decode::card_front`], their weights sent to the card at each step), the
    /// rest of the tokens on the host should a chunk fail there.
    fn card_front(
        &self,
        front: &dyn DecodePlan,
        sess: &mut NemotronSession,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        upto: usize,
    ) -> Vec<f32> {
        let (t, h) = (tokens.len(), self.cfg.hidden_size);
        let start = sess.pos;
        let mut x0 = crate::kernels::zeros(t * h);
        for (row, &tok) in x0.chunks_mut(h).zip(tokens) {
            self.embed.row(tok as usize, row);
        }
        for &(i, emb) in mm {
            x0[i * h..(i + 1) * h].copy_from_slice(emb);
        }
        // (The device blocks' KV copies the split counted: a session keeps the card plan's
        // copies in what its own leave of them.)
        let planned: Vec<(u64, usize)> = self.hybrid_kv_bytes()[upto..]
            .iter()
            .filter(|&&b| b > 0)
            .map(|&b| (b, crate::gpu::decode::HYBRID_KV_TOKENS))
            .collect();
        let (mut x, c) = {
            let _timer = crate::prof::start(crate::prof::Cat::Matmul);
            let NemotronSession { layers, gpu, .. } = &mut *sess;
            let (mut kv, mut states) = Self::device_side(&mut layers[..upto]);
            crate::gpu::decode::card_front(front, start, &x0, h, h, &|_, _| Vec::new(), &mut kv, &mut states, gpu, &planned)
        };
        if c < t {
            // (The rest on the host, from where the device stopped.)
            sess.pos = start + c;
            let rest: Vec<(usize, &[f32])> = mm.iter().filter(|m| m.0 >= c).map(|&(i, e)| (i - c, e)).collect();
            x.extend_from_slice(&self.host_front(sess, &tokens[c..], &rest, upto));
        }
        sess.pos = start;
        x
    }

    /// The device's blocks `from..` of a pass it failed, on the host from the residual stream
    /// `x` its host blocks gave: the final-normed hidden states, the session past the tokens.
    fn host_back(&self, sess: &mut NemotronSession, tokens: &[u32], x: Vec<f32>, from: usize) -> Vec<f32> {
        self.forward_host_part(sess, tokens, &[], &[], &mut Vec::new(), Some((from, x)), self.layers.len())
    }

    /// The caches and states of `layers` (a session's blocks from the first of the device's),
    /// in the device plan's order.
    fn device_side(layers: &mut [LayerState]) -> (Vec<&mut LayerCache>, Vec<&mut [f32]>) {
        let mut kv: Vec<&mut LayerCache> = Vec::new();
        let mut states: Vec<&mut [f32]> = Vec::new();
        for l in layers.iter_mut() {
            match l {
                LayerState::Attn(cache) => kv.push(cache),
                LayerState::Mamba { conv, ssm } => {
                    states.push(&mut conv[..]);
                    states.push(&mut ssm[..]);
                }
                LayerState::None => {}
            }
        }
        (kv, states)
    }

    /// A decode step of a split model (`rows`: the head of [`Self::load_head_rows`]): the
    /// final-normed hidden state and, if wanted, the logits. None (nothing changed) without
    /// the rows' plan.
    pub(super) fn hybrid_step(
        &self,
        hy: &Hybrid,
        sess: &mut NemotronSession,
        tok: u32,
        want_logits: bool,
        rows: bool,
    ) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
        let from = hy.from;
        let (plan, n_logits) = match (&self.head_rows, rows) {
            (Some((r, Some(_))), true) => (self.hybrid_rows_plan(from)?, r.len()),
            _ => (hy.step.clone(), self.cfg.vocab_size),
        };
        let h = self.cfg.hidden_size;
        let start = sess.pos;
        let x = self.host_front(sess, &[tok], &[], from);
        let mut hidden = vec![0f32; h];
        let mut logits = want_logits.then(|| vec![0f32; n_logits]);
        let aside = plan.steps_aside();
        let ok = {
            let _timer = crate::prof::start(crate::prof::Cat::Matmul);
            let sizes = sess.mamba_sizes(from);
            let NemotronSession {
                layers,
                pos,
                gpu,
                gpu_kept,
                spare,
                ..
            } = &mut *sess;
            let (mut kv, mut states) = Self::device_side(&mut layers[from..]);
            let step = Step {
                pos: *pos,
                t: 1,
                rope_cs: &[],
                x: &x,
                x2: &[],
                kv: &mut kv,
                states: &mut states,
                hidden: &mut hidden,
                logits: logits.as_deref_mut(),
                params: None,
                capture: None,
                scratch: false,
                states_kept: *gpu_kept,
            };
            // (The new Mamba-2 states beside the old ones where the plan can: a step the
            // device fails then runs again from states that are whole.)
            if aside {
                plan.step_aside(gpu, step, &mut spare.slices(&sizes))
            } else {
                plan.step(gpu, step)
            }
        };
        if ok && aside {
            sess.swap_spare(from);
        }
        sess.gpu_kept = ok;
        if !ok {
            sess.gpu_step_failed();
            debug_assert_eq!(sess.pos, start);
            let hs = self.host_back(sess, &[tok], x, from);
            let l = want_logits.then(|| match (&self.head_rows, rows) {
                (Some((r, Some(_))), true) => self.logits(&hs, 1)[r.clone()].to_vec(),
                _ => self.logits(&hs, 1),
            });
            return Some((hs, l));
        }
        sess.pos += 1;
        Some((hidden, logits))
    }

    /// A prompt pass of a split model: the host's blocks over all of `tokens`, then the
    /// device's prefill plan chunk by chunk; the final-normed hidden states. None (nothing
    /// changed) without a prompt plan.
    pub(super) fn hybrid_prefill(
        &self,
        hy: &Hybrid,
        sess: &mut NemotronSession,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
    ) -> Option<Vec<f32>> {
        let plan = hy.prefill.clone()?;
        let (t, h, from) = (tokens.len(), self.cfg.hidden_size, hy.from);
        let n = plan.tokens();
        // The prompt's keys and values come down chunk by chunk: room for all of them at once.
        let ahead = crate::generate::prompt_ahead();
        for l in sess.layers.iter_mut() {
            if let LayerState::Attn(cache) = l {
                cache.reserve(t + ahead);
            }
        }
        let t0 = crate::clock::Instant::now();
        // (A long prompt: the host blocks on the device too, their weights sent to it.)
        let x = match hy.front.as_ref().filter(|f| t >= crate::gpu::decode::card_min(f.1)) {
            Some((f, _)) => self.card_front(&**f, sess, tokens, mm, from),
            None => self.host_front(sess, tokens, mm, from),
        };
        let t1 = crate::clock::Instant::now();
        let mut hidden = crate::kernels::zeros(t * h);
        let mut c = 0;
        // (Whether the chunk is being run a second time.)
        let mut again = false;
        while c < t {
            let m = n.min(t - c);
            // (The device blocks' states from before the chunk: the device updates them in
            // place, and a chunk it fails part of the way must leave them as they were.)
            let before = sess.mamba_states(from);
            let ok = {
                let _timer = crate::prof::start(crate::prof::Cat::Matmul);
                let NemotronSession { layers, pos, gpu, .. } = &mut *sess;
                let (mut kv, mut states) = Self::device_side(&mut layers[from..]);
                plan.step(
                    gpu,
                    Step {
                        pos: *pos,
                        t: m,
                        rope_cs: &[],
                        x: &x[c * h..(c + m) * h],
                        x2: &[],
                        kv: &mut kv,
                        states: &mut states,
                        hidden: &mut hidden[c * h..(c + m) * h],
                        logits: None,
                        params: None,
                        capture: None,
                        scratch: false,
                        states_kept: false,
                    },
                )
            };
            if !ok {
                if sess.gpu.take_failed() {
                    // The device blocks' states from before the chunk, and the chunk again on
                    // the device, once; failing a second time, the request ends.
                    sess.put_mamba_states(from, &before);
                    if !again {
                        again = true;
                        continue;
                    }
                    crate::gpu::pass_lost("a prompt pass failed a second time when run again (the session is as before it)");
                }
                break;
            }
            again = false;
            sess.pos += m;
            c += m;
        }
        sess.gpu_kept = false;
        let t2 = crate::clock::Instant::now();
        // (A pass the device did not finish: its blocks on the host for the rest, from the
        // host blocks' output.)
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
                "[nemotron hybrid prompt of {t} tokens: host layers 0..{from} {:.0} ms, device {:.0} ms{back}]",
                t1.duration_since(t0).as_secs_f64() * 1e3,
                t2.duration_since(t1).as_secs_f64() * 1e3
            );
        }
        Some(hidden)
    }
}
