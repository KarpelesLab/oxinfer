//! Text generation building blocks shared by the CLI and [`crate::engine`]: the common surface of
//! the model families ([`TextLm`]), chunked prefill, the decoding loops (plain sampling, Qwen MTP
//! and DSpark rounds, Gemma 4 drafter speculative decoding) with a per-token callback that can
//! stop them, and incremental detokenization for streaming ([`TextStream`]).
//!
//! The loops never print; the callback receives the tokens generated so far (the new one last)
//! for every token except a stop token, and returns [`Flow::Stop`] to end generation early.

use crate::chat::ChatFormat;
use crate::clock::Instant;
use crate::drafter::Drafter;
use crate::model::{Model, Session};
use crate::prof;
use crate::qwen::{QwenModel, QwenSession};
use crate::qwen_mtp::MtpDecoder;
use crate::sampler::{DeviceSampling, Sampler, argmax};
use crate::tokenizer::Tokenizer;

/// Tokens per prefill chunk on the CPU (the CLI's and the engine's default without a GPU
/// backend). Each matmul's weight rows are unpacked once per chunk and a mixture of experts'
/// experts get twice the tokens of 256: on an M5 Max, pp512 / pp2048 +5-10% against 256 (Qwen3-8B
/// Q8_0, Gemma 4 12B and 26B-A4B, Llama 3.2 1B), 1024 no faster.
pub const CPU_PREFILL_CHUNK: usize = 512;

/// Common surface of the model families (Gemma 4 / Gemma 3, Qwen 3.5/3.8 and Qwen3) used by the
/// generation loops.
pub trait TextLm: Sync {
    /// (Sent: a batched step of [`crate::batch`] may run a session on another request's thread.)
    type Sess: Send;
    fn new_session(&self) -> Self::Sess;
    fn hidden_size(&self) -> usize;
    /// Decoder layers.
    fn n_layers(&self) -> usize;
    /// The session's intervention state ([`crate::intervene`]), when the family supports it.
    fn iv_state<'s>(&self, _sess: &'s mut Self::Sess) -> Option<&'s mut crate::intervene::State> {
        None
    }
    /// Tokens in the session's cache (the position of the next token).
    fn session_len(&self, sess: &Self::Sess) -> usize;
    /// Whether the device self-check ([`crate::devcheck`]) compares this model by a prompt
    /// pass long enough for the device's matrix products, and by nothing else: a family
    /// without a decode plan on the device, whose one-token steps and short passes are the
    /// host's and whose long prompt passes send products to the device (Mistral 5, Mistral
    /// Large 4, GLM-5, LongCat, Kimi, Ripple, Raon, DeepSeek V4). A load's check then goes
    /// straight to that pass, with the host's share of it on its exact prompt products on
    /// both sides (`devcheck::products`): the device's are then within 0.00001 nats of the
    /// CPU's on every one of these families' tiny models, in every format, on CUDA.
    /// False by default: a family with a decode plan is checked by its steps, and its prompt
    /// passes on CUDA run on a prefill plan that rounds otherwise than the CPU's on purpose
    /// (f16 and int8 GEMMs), which is not a fault of the device. On Metal a model that does
    /// not say so is still compared this way when the device ran none of its short prompt
    /// and steps (found out by running them).
    fn products_checked(&self) -> bool {
        false
    }
    /// The bytes of the weights a device computes with, where that is not the checkpoint
    /// (None): what a load's check asks room for on a card with memory of its own
    /// ([`crate::devcheck::room_at_load`]). Mistral 5 sends a device its trunk and never
    /// its routed experts, most of the checkpoint: a card smaller than the model takes the
    /// trunk all the same, and is checked.
    fn device_weight_bytes(&self) -> Option<u64> {
        None
    }
    /// Before a decode step of `tokens` tokens joins a batched step ([`crate::batch::decode_step`],
    /// on the request's own thread), since a batched step cannot wait for one of its rows: a
    /// model whose sessions take room in a device's memory as they grow waits here until
    /// `sess` has it (Inkling-2 on CUDA), or returns true for the step to run alone, in the
    /// request's own turn, where the pass itself may wait (a session whose device copy of
    /// the KV caches must grow, on CUDA). False and nothing by default.
    fn await_room(&self, _sess: &mut Self::Sess, _tokens: usize) -> bool {
        false
    }
    /// Runs `tokens` through the model, with the embeddings of some positions replaced by
    /// multimodal soft tokens; returns the final-normed hidden states `[tokens, hidden]`.
    fn forward_hidden_mm(&self, sess: &mut Self::Sess, tokens: &[u32], mm: &[(usize, &[f32])]) -> Vec<f32>;
    /// [`Self::forward_hidden_mm`] for a prompt chunk whose hidden states nothing reads but the
    /// last token's (`last`), or none: a model may then skip work only those rows need (Gemma's
    /// KV-sharing layers) and return the last token's alone (or, without `last`, anything).
    fn prefill_hidden(&self, sess: &mut Self::Sess, tokens: &[u32], mm: &[(usize, &[f32])], _last: bool) -> Vec<f32> {
        self.forward_hidden_mm(sess, tokens, mm)
    }
    /// LM-head logits `[t, vocab]` for the last `t` hidden states given.
    fn logits(&self, hidden: &[f32], t: usize) -> Vec<f32>;
    /// Declares `gh` x `gw` vision tokens at sequence position `start` before they are fed
    /// (Qwen's M-RoPE positions); models without multimodal positions ignore it.
    fn add_vision_span(&self, _sess: &mut Self::Sess, _start: usize, _gh: usize, _gw: usize) {}
    /// The soft tokens of one image attend to each other both ways, so a forward pass must hold
    /// a whole run of them (prefill chunks are stretched to the end of a run).
    fn mm_runs_whole(&self) -> bool {
        false
    }
    /// The prefill chunk the model prefers over `chunk` (see `QwenModel::prefill_chunk`).
    fn prefill_chunk(&self, chunk: usize) -> usize {
        chunk
    }
    /// Whether a prompt is fed to this session in the parts of [`prompt_cuts`]: the session has
    /// state it cannot cut back (recurrent layers, Qwen4's n-gram conv, windows, compressors) and goes back to
    /// checkpoints taken between those parts. Every loop that feeds such a session a prompt
    /// (the engine, the command line's own) cuts it there, so that all run the same passes: a
    /// pass's kernels, and so its rounding, follow from its length.
    fn cuts_prompts(&self, _sess: &Self::Sess) -> bool {
        false
    }
    /// Whether the engine feeds this session's prompts in the parts of [`prompt_cuts`] though
    /// it keeps no checkpoints: a session whose state is cut back to any position (Gemma, the
    /// models on the Qwen path without recurrent layers), so that what it keeps of a prompt is
    /// what any session computes for it
    /// ([`crate::engine::EngineOptions::prompt_reuse_exact`]). The command line's own loops
    /// then do too, as for [`TextLm::cuts_prompts`] (not the loop of an MTP head, whose
    /// session the engine does not cut back).
    fn reads_in_parts(&self, _sess: &Self::Sess) -> bool {
        false
    }
    /// Runs `tokens` and returns the logits after the last one.
    fn forward(&self, sess: &mut Self::Sess, tokens: &[u32]) -> Vec<f32> {
        let h = self.hidden_size();
        let hs = self.forward_hidden_mm(sess, tokens, &[]);
        self.logits(&hs[hs.len() - h..], 1)
    }
    /// Greedy decoding with the passes chained on the device (see
    /// `Inkling2Model::decode_greedy`): runs `first` and the argmax tokens after it, at most
    /// `max` passes, `on` getting each kept pass's token in order ([`Chain`]). The passes kept
    /// (the session advanced by them), or None (nothing run) when the model does not do it.
    fn decode_greedy(&self, _sess: &mut Self::Sess, _first: u32, _max: usize, _on: &mut dyn FnMut(u32) -> Chain) -> Option<usize> {
        None
    }
    /// [`TextLm::decode_greedy`] for the sampling `samp` ([`Sampler::device_sampling`]: greedy
    /// or a temperature draw, with top-k, top-p, min-p and a repetition penalty): each pass's
    /// token chosen on the device as [`DeviceSampling::pick`] chooses it, from the uniform
    /// `draw(j)` returns for the chain's pass `j` (asked for in order as passes are queued; a
    /// pass queued past the last kept one draws too, and a pass run again draws its index
    /// again).
    fn decode_sampled(
        &self,
        _sess: &mut Self::Sess,
        _first: u32,
        _max: usize,
        _samp: &DeviceSampling,
        _draw: &mut dyn FnMut(usize) -> f32,
        _on: &mut dyn FnMut(u32) -> Chain,
    ) -> Option<usize> {
        None
    }
    /// One decode step of several independent sessions (`tokens[i]` appended to `sess[i]`):
    /// the logits after each, as [`Self::forward`] of the one token would give them. Families
    /// with a batched pass read the weights once for all of them ([`crate::batch`]); by default
    /// the sessions run one after the other. A batched pass is exact where the family's batched
    /// kernels are (each row the bits of its one-token step; see the implementations).
    fn forward_batch(&self, sess: &mut [&mut Self::Sess], tokens: &[u32]) -> Vec<Vec<f32>> {
        sess.iter_mut().zip(tokens).map(|(s, &t)| self.forward(s, &[t])).collect()
    }
    /// A pass of `tokens` of a prompt (appended to `sess`) read together with the passes of
    /// the other requests that wait for the model, where the family has a pass of several
    /// sessions' prompts whose rows are the bits of each session's own pass
    /// ([`Self::forward_runs`]; the implementation asks [`crate::batch::prompt_run`]): its
    /// hidden states (`[tokens, hidden]`). None, with nothing run, when the pass is the
    /// request's own to read ([`TextLm::prefill_hidden`]): by default, always.
    fn prompt_run(&self, _sess: &mut Self::Sess, _tokens: &[u32]) -> Option<Vec<f32>> {
        None
    }
    /// The prompt passes `runs` (the tokens appended to each session) and their hidden
    /// states, each as [`Self::forward_hidden_mm`] of the session's own tokens gives them,
    /// bit for bit. A family that offers [`Self::prompt_run`] reads the weights once for all
    /// of them; by default the sessions run one after the other.
    fn forward_runs(&self, runs: &mut [(&mut Self::Sess, &[u32])]) -> Vec<Vec<f32>> {
        runs.iter_mut().map(|(s, t)| self.forward_hidden_mm(s, t, &[])).collect()
    }
    /// Whether a decode step of `sess` that reads a prompt's last token
    /// ([`crate::batch::prompt_head`]) gives the logits the engine takes after a prompt's own
    /// pass, bit for bit: [`prompt_row`] reads the token as a step (a row beside other
    /// requests) only then.
    fn prompt_step_head(&self, _sess: &Self::Sess) -> bool {
        false
    }
}

/// Runs `run` (a chain of passes that choose their tokens on the device: [`TextLm::decode_sampled`]
/// and its kin) with the sampler's [`DeviceSampling`] and its generator's uniforms, then leaves the
/// sampler as one-token steps would have for the first `used()` tokens the chain gave `on`: the
/// generator advanced by their draws only, those tokens seen by the repetition penalty. None
/// (nothing run) without device sampling for this sampler (a guide) or when `run` returns None.
pub fn chain_sampled(
    sampler: &mut Sampler,
    on: &mut dyn FnMut(u32) -> Chain,
    used: &dyn Fn() -> usize,
    run: &mut ChainRun<'_>,
) -> Option<usize> {
    let ds = sampler.device_sampling()?;
    let st = sampler.state();
    let mut toks: Vec<u32> = Vec::new();
    let n = {
        let mut us: Vec<f32> = Vec::new();
        let s = &mut *sampler;
        let mut draw = |j: usize| -> f32 {
            while us.len() <= j {
                us.push(s.uniform());
            }
            us[j]
        };
        let mut on2 = |t: u32| -> Chain {
            toks.push(t);
            on(t)
        };
        run(&ds, &mut draw, &mut on2)
    };
    let u = if n.is_some() { used().min(toks.len()) } else { 0 };
    sampler.set_state(st, if ds.temperature > 0.0 { u } else { 0 });
    if ds.penalized() {
        sampler.observe(&toks[..u]);
    }
    n
}

/// A chain run by [`chain_sampled`]: given the device's sampling, the uniform of each pass and
/// the per-token callback, the passes kept (None: nothing run).
pub type ChainRun<'a> = dyn FnMut(&DeviceSampling, &mut dyn FnMut(usize) -> f32, &mut dyn FnMut(u32) -> Chain) -> Option<usize> + 'a;

/// Chained device passes for `sampler` ([`TextLm::decode_greedy`], or
/// [`TextLm::decode_sampled`] with uniforms from the sampler's generator); `used` says, after
/// the chain, how many of its tokens were taken: the generator is left as if it had drawn for
/// those only, as one-token steps would have. None (nothing run) when the model does not chain
/// for this sampler.
pub fn decode_chain<M: TextLm + ?Sized>(
    model: &M,
    sess: &mut M::Sess,
    sampler: &mut Sampler,
    first: u32,
    max: usize,
    on: &mut dyn FnMut(u32) -> Chain,
    used: &dyn Fn() -> usize,
) -> Option<usize> {
    if sampler.plain_greedy() {
        return model.decode_greedy(sess, first, max, on);
    }
    chain_sampled(sampler, on, used, &mut |ds, draw, on| {
        model.decode_sampled(sess, first, max, ds, draw, on)
    })
}

/// What a chain of greedy passes on the device does after a pass's token ([`TextLm::decode_greedy`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Chain {
    /// Run the token, and go on.
    Go,
    /// Do not run the token (a pass already queued for it is undone).
    Stop,
    /// Queue no more passes: the passes already queued run (their tokens still come).
    Last,
}

impl TextLm for Model<'_> {
    type Sess = Session;
    fn await_room(&self, sess: &mut Session, tokens: usize) -> bool {
        let pos = sess.pos + tokens;
        sess.gpu_slot().kv_grows(pos)
    }
    fn new_session(&self) -> Session {
        Model::new_session(self)
    }
    fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }
    fn n_layers(&self) -> usize {
        self.cfg.num_hidden_layers
    }
    fn iv_state<'s>(&self, sess: &'s mut Session) -> Option<&'s mut crate::intervene::State> {
        Some(&mut sess.iv)
    }
    fn session_len(&self, sess: &Session) -> usize {
        sess.pos
    }
    fn forward_hidden_mm(&self, sess: &mut Session, tokens: &[u32], mm: &[(usize, &[f32])]) -> Vec<f32> {
        Model::forward_hidden_mm(self, sess, tokens, mm)
    }
    fn reads_in_parts(&self, _sess: &Session) -> bool {
        true
    }
    fn prefill_hidden(&self, sess: &mut Session, tokens: &[u32], mm: &[(usize, &[f32])], last: bool) -> Vec<f32> {
        Model::prefill_hidden(self, sess, tokens, mm, last)
    }
    fn logits(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        Model::logits(self, hidden, t)
    }
    fn mm_runs_whole(&self) -> bool {
        self.cfg.image_blocks().is_some()
    }
    fn forward(&self, sess: &mut Session, tokens: &[u32]) -> Vec<f32> {
        Model::forward(self, sess, tokens)
    }
    fn decode_greedy(&self, sess: &mut Session, first: u32, max: usize, on: &mut dyn FnMut(u32) -> Chain) -> Option<usize> {
        Model::decode_greedy(self, sess, first, max, on)
    }
    fn decode_sampled(
        &self,
        sess: &mut Session,
        first: u32,
        max: usize,
        samp: &DeviceSampling,
        draw: &mut dyn FnMut(usize) -> f32,
        on: &mut dyn FnMut(u32) -> Chain,
    ) -> Option<usize> {
        Model::decode_sampled(self, sess, first, max, samp, draw, on)
    }
    fn forward_batch(&self, sess: &mut [&mut Session], tokens: &[u32]) -> Vec<Vec<f32>> {
        Model::forward_batch(self, sess, tokens)
    }
    fn prompt_step_head(&self, _sess: &Session) -> bool {
        true
    }
    fn prefill_chunk(&self, chunk: usize) -> usize {
        Model::prefill_chunk(self, chunk)
    }
}

impl TextLm for QwenModel<'_> {
    type Sess = QwenSession;
    fn await_room(&self, sess: &mut QwenSession, tokens: usize) -> bool {
        sess.gpu.kv_grows(self.session_len(sess) + tokens)
    }
    fn new_session(&self) -> QwenSession {
        QwenModel::new_session(self)
    }
    fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }
    fn n_layers(&self) -> usize {
        self.cfg.num_hidden_layers
    }
    fn iv_state<'s>(&self, sess: &'s mut QwenSession) -> Option<&'s mut crate::intervene::State> {
        Some(&mut sess.iv)
    }
    fn session_len(&self, sess: &QwenSession) -> usize {
        sess.pos
    }
    fn forward_hidden_mm(&self, sess: &mut QwenSession, tokens: &[u32], mm: &[(usize, &[f32])]) -> Vec<f32> {
        QwenModel::forward_hidden_mm(self, sess, tokens, mm)
    }
    fn logits(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        QwenModel::logits(self, hidden, t)
    }
    fn add_vision_span(&self, sess: &mut QwenSession, start: usize, gh: usize, gw: usize) {
        sess.add_vision_span(start, gh, gw)
    }
    fn prefill_chunk(&self, chunk: usize) -> usize {
        QwenModel::prefill_chunk(self, chunk)
    }
    fn reads_in_parts(&self, sess: &QwenSession) -> bool {
        crate::snapshot::SessionState::truncatable(sess)
    }
    fn cuts_prompts(&self, sess: &QwenSession) -> bool {
        sess.checkpointable()
    }
    fn prefill_hidden(&self, sess: &mut QwenSession, tokens: &[u32], mm: &[(usize, &[f32])], last: bool) -> Vec<f32> {
        QwenModel::prefill_hidden_last(self, sess, tokens, mm, last)
    }
    fn forward(&self, sess: &mut QwenSession, tokens: &[u32]) -> Vec<f32> {
        QwenModel::forward(self, sess, tokens)
    }
    fn decode_greedy(&self, sess: &mut QwenSession, first: u32, max: usize, on: &mut dyn FnMut(u32) -> Chain) -> Option<usize> {
        QwenModel::decode_greedy(self, sess, first, max, on)
    }
    fn decode_sampled(
        &self,
        sess: &mut QwenSession,
        first: u32,
        max: usize,
        samp: &DeviceSampling,
        draw: &mut dyn FnMut(usize) -> f32,
        on: &mut dyn FnMut(u32) -> Chain,
    ) -> Option<usize> {
        QwenModel::decode_sampled(self, sess, first, max, samp, draw, on)
    }
    fn forward_batch(&self, sess: &mut [&mut QwenSession], tokens: &[u32]) -> Vec<Vec<f32>> {
        QwenModel::forward_batch(self, sess, tokens)
    }
    fn prompt_step_head(&self, _sess: &QwenSession) -> bool {
        // (A split model's passes end on the last machine: its prompts keep their own pass.)
        !self.is_front()
    }
}

/// Where a prompt of `len` tokens is cut into separate passes for a session that keeps
/// checkpoints of its prompts ([`TextLm::cuts_prompts`]) and holds the first `skip` of them:
/// after the `shared` tokens every conversation with its system prompt and tools starts with,
/// and before the last token (where a request sent again, a regenerated reply and the next
/// turn come back to), in order. A cut is a position from `skip` (a cut there feeds nothing:
/// the place is one to take a checkpoint of) to `len - 1`, never 0 and never past `limit`
/// (the first soft token of a prompt whose images take position tables of the session's).
///
/// The engine and the command line's own loops both feed `ids[skip..]` as the parts between
/// these cuts, each part in chunks of the same size ([`default_prefill_chunk`]), so the passes
/// over a prompt, and the logits after it, are the same in both.
pub fn prompt_cuts(shared: usize, skip: usize, len: usize, limit: Option<usize>) -> impl Iterator<Item = usize> {
    let last = len.saturating_sub(1);
    let ok = move |b: usize| b != 0 && b >= skip && b < len && limit.is_none_or(|l| b <= l);
    [Some(shared), Some(last).filter(|&l| l != shared)]
        .into_iter()
        .flatten()
        .filter(move |&b| ok(b))
}

/// [`prompt_cuts`] with the cuts of a conversation's earlier turns (`turns`: where each earlier
/// turn's prompt ended, less its last token; those after `shared` and before the last token
/// count), ascending: the passes over a prompt that follow from the prompt alone, whatever the
/// session holds. A session, or a stored snapshot, whose entries were read to one of these
/// cuts in these same passes holds there what a session that held nothing computes
/// ([`crate::engine::EngineOptions::prompt_reuse_exact`]).
pub fn prompt_cuts_at(shared: usize, turns: &[usize], skip: usize, len: usize, limit: Option<usize>) -> Vec<usize> {
    let last = len.saturating_sub(1);
    let mut cuts: Vec<usize> = std::iter::once(shared)
        .chain(turns.iter().copied().filter(|&t| t > shared && t < last))
        .chain(std::iter::once(last))
        .filter(|&b| b != 0 && b >= skip && b < len && limit.is_none_or(|l| b <= l))
        .collect();
    cuts.sort_unstable();
    cuts.dedup();
    cuts
}

/// [`prompt_cuts_at`] less the cuts with fewer than `min` tokens before them: a cut is made
/// only where the prompt up to it is at least `min` tokens (the head when it is that long, an
/// earlier turn's prompt less its last token and the prompt less its own last token when they
/// are), so a short system prompt is read with the first message in one pass, and a prompt
/// shorter than `min` whole, its last token in that pass. A device whose passes have a floor
/// of time reads such a prompt faster, and what is not cut is not kept: the next prompt
/// reads those tokens again, fewer than `min` of them before its first cut
/// ([`crate::engine::EngineOptions::prompt_cut_min`], 0 by default: every cut).
///
/// Whether a cut is there follows from its position alone, so two prompts with the same
/// tokens up to a cut both have it or both lack it, and the passes over a prompt still follow
/// from the prompt, the chunk and `min` alone. Callers give `min` at most the tokens of a pass
/// (the chunk): a prompt without any cut is then read in one.
pub fn prompt_cuts_min(shared: usize, turns: &[usize], skip: usize, len: usize, limit: Option<usize>, min: usize) -> Vec<usize> {
    let mut cuts = prompt_cuts_at(shared, turns, skip, len, limit);
    cuts.retain(|&b| b >= min);
    cuts
}

/// Where the pass that starts at `start` of a prompt part ending at `to` ends: `chunk` tokens
/// on, or at `to`; inside a run of the soft tokens `soft` (ascending positions, those of a
/// model that reads an image's tokens in one pass, [`TextLm::mm_runs_whole`]; none for the
/// others) at the run's end. The one rule of every loop that reads a prompt in chunks
/// ([`prefill`]), so that where a prompt's passes end follows from the prompt, the places it
/// is cut at and the chunk alone ([`pass_ends`]).
pub fn pass_end(start: usize, to: usize, chunk: usize, soft: &[usize]) -> usize {
    let mut end = start.saturating_add(chunk.max(1)).min(to);
    let is = |p: usize| soft.binary_search(&p).is_ok();
    while end < to && !soft.is_empty() && is(end - 1) && is(end) {
        end += 1;
    }
    end
}

/// Where the passes over the positions `from..to` of a prompt end when they are read as one
/// part in chunks of `chunk` tokens ([`pass_end`]), ascending, `to` last (none when the part
/// is empty).
pub fn pass_ends(from: usize, to: usize, chunk: usize, soft: &[usize]) -> Vec<usize> {
    let mut ends = Vec::new();
    let mut at = from;
    while at < to {
        at = pass_end(at, to, chunk, soft);
        ends.push(at);
    }
    ends
}

/// Tokens per prefill chunk when none is asked for, of the engine and of the command line:
/// `inkling` (Inkling-2, whose 128 experts want big chunks) [`crate::inkling::default_prefill_chunk`],
/// at most 512 where the app's memory is limited (`limited`: a chunk of 2048 holds about 3 GB);
/// with a GPU backend (`gpu`) 1024, which keeps the device busier; else [`CPU_PREFILL_CHUNK`].
pub fn default_prefill_chunk(inkling: bool, gpu: bool, limited: bool) -> usize {
    match (inkling, gpu) {
        (true, _) if limited => crate::inkling::default_prefill_chunk().min(512),
        (true, _) => crate::inkling::default_prefill_chunk(),
        (false, true) => 1024,
        (false, false) => CPU_PREFILL_CHUNK,
    }
}

type PrefillHook<'f> = dyn FnMut(usize, usize) + 'f;

thread_local! {
    static PREFILL_HOOK: std::cell::Cell<Option<*mut PrefillHook<'static>>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` on this thread with `hook` receiving the progress of every [`prefill`] of more than
/// one token inside it: `(tokens done, tokens of the prompt)`, before the first chunk and after
/// each one. For callers that want to show something while a long prompt is read on a slow
/// device (the server's streamed responses).
pub fn with_prefill_progress<T>(hook: &mut PrefillHook<'_>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<*mut PrefillHook<'static>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PREFILL_HOOK.with(|h| h.set(self.0));
        }
    }
    let p: *mut PrefillHook<'_> = hook;
    // SAFETY: the pointer is only dereferenced on this thread while `hook` is borrowed: the
    // guard removes it before this returns, also when unwinding.
    let p: *mut PrefillHook<'static> = unsafe { std::mem::transmute(p) };
    let _restore = Restore(PREFILL_HOOK.with(|h| h.replace(Some(p))));
    f()
}

thread_local! {
    static PROMPT_HOOK: std::cell::Cell<Option<*mut PrefillHook<'static>>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` on this thread with `hook` told the size of each chat prompt inside it once it is
/// known, before it is read: `(tokens of the prompt, tokens of it taken from the cache)` (the
/// usage a streamed answer can report before its first token: Anthropic's `message_start`).
pub fn with_prompt_known<T>(hook: &mut PrefillHook<'_>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<*mut PrefillHook<'static>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PROMPT_HOOK.with(|h| h.set(self.0));
        }
    }
    let p: *mut PrefillHook<'_> = hook;
    // SAFETY: as `with_prefill_progress`'s: dereferenced on this thread only while `hook` is
    // borrowed; the guard removes it before this returns, also when unwinding.
    let p: *mut PrefillHook<'static> = unsafe { std::mem::transmute(p) };
    let _restore = Restore(PROMPT_HOOK.with(|h| h.replace(Some(p))));
    f()
}

/// Tells [`with_prompt_known`]'s hook the size of the prompt about to be read.
pub(crate) fn report_prompt_known(total: usize, cached: usize) {
    if let Some(h) = PROMPT_HOOK.with(|c| c.take()) {
        // SAFETY: see `with_prompt_known`.
        unsafe { (*h)(total, cached) };
        PROMPT_HOOK.with(|c| c.set(Some(h)));
    }
}

fn report_prefill(done: usize, total: usize) {
    // Taken while called, so the hook is never re-entered.
    if let Some(h) = PREFILL_HOOK.with(|c| c.take()) {
        // SAFETY: see `with_prefill_progress`.
        unsafe { (*h)(done, total) };
        PREFILL_HOOK.with(|c| c.set(Some(h)));
    }
}

/// Prefills `ids` in chunks of `chunk` tokens with multimodal overrides (`(position in ids,
/// embedding)`); returns the hidden states of the last chunk (at least its last token's: models
/// may skip work only the others' need, see [`TextLm::prefill_hidden`]). A chunk ending inside a run of
/// consecutive overrides is stretched to the run's end when the model needs whole runs
/// ([`TextLm::mm_runs_whole`]).
pub fn prefill<M: TextLm + ?Sized>(model: &M, sess: &mut M::Sess, ids: &[u32], chunk: usize, overrides: &[(usize, Vec<f32>)]) -> Vec<f32> {
    crate::kernels::lm_prefill(|| prefill_inner(model, sess, ids, chunk, overrides))
}

thread_local! {
    /// Prompt tokens still to come after the chunk [`prefill`] is running on this thread.
    static PROMPT_AHEAD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Prompt tokens [`prefill`] will feed after the chunk it is running (0 outside it): a model
/// whose chunks append to caches takes room for all of them at the first chunk, instead of
/// growing (and moving) the caches every few chunks of a long prompt.
pub(crate) fn prompt_ahead() -> usize {
    PROMPT_AHEAD.with(|c| c.get())
}

fn prefill_inner<M: TextLm + ?Sized>(
    model: &M,
    sess: &mut M::Sess,
    ids: &[u32],
    chunk: usize,
    overrides: &[(usize, Vec<f32>)],
) -> Vec<f32> {
    // Interventions limited to prompt / generated positions: the last prompt token is the first
    // "generated" position (its output is sampled).
    let base = model.session_len(sess);
    if let Some(st) = model.iv_state(sess) {
        st.gen_from = base + ids.len().saturating_sub(1);
    }
    let mut hs = Vec::new();
    let mut start = 0;
    let chunk = model.prefill_chunk(chunk);
    let whole = model.mm_runs_whole() && !overrides.is_empty();
    let mut mm_pos: Vec<usize> = if whole {
        overrides.iter().map(|o| o.0).collect()
    } else {
        Vec::new()
    };
    mm_pos.sort_unstable();
    let report = ids.len() > 1;
    if report {
        report_prefill(0, ids.len());
    }
    while start < ids.len() {
        // Other requests on the model ([`crate::batch`]) go between the chunks, the shortest
        // prompt left first.
        let tw = Instant::now();
        if start > 0 {
            crate::batch::set_remaining(ids.len() - start);
            crate::batch::yield_now();
        }
        let waited = tw.elapsed();
        let end = pass_end(start, ids.len(), crate::batch::chunk_for(chunk), &mm_pos);
        let c = &ids[start..end];
        let local: Vec<(usize, &[f32])> = overrides
            .iter()
            .filter(|(p, _)| *p >= start && *p < end)
            .map(|(p, e)| (p - start, e.as_slice()))
            .collect();
        let tr = Instant::now();
        PROMPT_AHEAD.with(|a| a.set(ids.len() - end));
        // (With the other requests' prompts that wait, where the family reads them as one
        // pass: `TextLm::prompt_run`.)
        hs = match local.is_empty().then(|| model.prompt_run(sess, c)).flatten() {
            Some(hs) => hs,
            None => model.prefill_hidden(sess, c, &local, end == ids.len()),
        };
        PROMPT_AHEAD.with(|a| a.set(0));
        if crate::batch::trace() {
            eprintln!(
                "[prompt chunk: {} tokens at {start} of {}, waited {:.2} ms, ran in {:.2} ms]",
                c.len(),
                ids.len(),
                waited.as_secs_f64() * 1e3,
                tr.elapsed().as_secs_f64() * 1e3
            );
        }
        start = end;
        if start == ids.len() {
            crate::batch::set_remaining(0);
        }
        if report {
            report_prefill(end, ids.len());
        }
    }
    hs
}

/// The logits after a prompt's last token, read as a decode step ([`crate::batch::first_step`])
/// by a request of a model's sessions (a server's, [`crate::engine::EnginePool`]): a row of
/// the next batched step of the model's decoding requests when there are others, a step of
/// its own when it is alone. None when the part left to read is not that one token (`ids`
/// longer, soft tokens, interventions), the thread is in no group or the model's step has
/// not the head of its prompts ([`TextLm::prompt_step_head`]): [`prefill`] reads it then.
///
/// A prompt's last token is a one-token pass by the rule of its cuts ([`prompt_cuts`]). The
/// requests that come together each took a pass of the model for it, one after the other,
/// where one step now gives all of them their first token (Qwen3.8-27B on a DGX Spark: 71
/// ms a step whatever its rows up to 8).
///
/// The first token must not depend on what else runs, nor on whether the engine is a
/// server's: a row computes what a one-token pass computes, bit for bit, up to the final
/// hidden state, but a step takes its logits from the head inside it where a prompt's pass
/// is followed by `logits_device`, another kernel on a device, whose last bits differ. 1 of
/// 24 requests of Qwen3.8-27B on a DGX Spark (CUDA) began "Tacking" as a row where it began
/// "The" alone. So the step of a prompt's last token gives the logits of the prompt's head
/// over its hidden state ([`crate::batch::prompt_head`]), and the request alone in its
/// group reads the token as such a step too.
///
/// With the logits comes the request's registration as a decoding one when the step ran as
/// a row: the caller keeps it while it decodes the reply plainly ([`decode`]: its steps are
/// rows of the same steps) and drops it after; the thread is without the model's turn until
/// then, as between two steps of a decoding loop. Dropped here, the registration took the
/// turn back first, behind the prompts of every request that came with this one: 24
/// requests of Qwen3.8-27B with prompts of 130 tokens had their first tokens computed after
/// 0.4 to 8.6 s and given after 9.3 to 11.1 s. None with a step of the request's own: the
/// thread holds the turn, and what follows may be rounds.
pub fn prompt_row<M: TextLm>(
    model: &M,
    sess: &mut M::Sess,
    ids: &[u32],
    overrides: &[(usize, Vec<f32>)],
) -> Option<(Vec<f32>, Option<crate::batch::Decoding>)> {
    let &[token] = ids else { return None };
    if !overrides.is_empty() || crate::batch::member_id().is_none() || !model.prompt_step_head(sess) || !prompt_rows() {
        return None;
    }
    let base = model.session_len(sess);
    if let Some(st) = model.iv_state(sess) {
        if st.active() {
            return None;
        }
        st.gen_from = base;
    }
    crate::batch::set_remaining(0);
    let t0 = Instant::now();
    let batched = crate::batch::decoding();
    let logits = {
        let _decode = crate::pool::decode_scope();
        crate::batch::first_step(model, sess, token)
    };
    // (A step of its own ran in the request's turn, which it still holds.)
    let row = (!crate::batch::holding()).then_some(batched);
    if crate::batch::trace() {
        eprintln!(
            "[prompt's last token: {}, {:.2} ms with its wait]",
            if row.is_some() { "a row" } else { "a step of its own" },
            t0.elapsed().as_secs_f64() * 1e3
        );
    }
    Some((logits, row))
}

/// `OXINFER_PROMPT_ROW=0`: a prompt's last token is a pass of [`prefill`] for every request,
/// as before December 18, 2026 ([`prompt_row`]).
fn prompt_rows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_PROMPT_ROW").map_or(true, |v| v != "0"))
}

/// What a per-token callback wants next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    Continue,
    Stop,
}

/// Why a decoding loop ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StopReason {
    /// A stop token was generated (it is the last of `tokens`).
    Stop,
    /// The token limit was reached.
    Length,
    /// The callback returned [`Flow::Stop`].
    Cancelled,
}

/// The result of a decoding loop.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Decoded {
    /// Generated tokens, including the stop token if one ended generation.
    pub tokens: Vec<u32>,
    /// Main-model forward passes run while decoding (one per token for plain decoding, one per
    /// verification round for speculative decoding).
    pub forwards: usize,
    /// Wall time of the loop.
    pub secs: f64,
    pub reason: StopReason,
    /// The last generated token when it was not run through the model and is not a stop token:
    /// a later turn must feed it first to keep the cache consistent with the conversation.
    pub unfed: Option<u32>,
}

/// Plain decoding: samples a token from `logits`, runs it, repeats. Stops after a stop token (not
/// run), `max_tokens` tokens (all run, as the CLI always has), or when `on_token` says so (the
/// last token is then not run: see [`Decoded::unfed`]).
#[allow(clippy::too_many_arguments)]
pub fn decode<M: TextLm>(
    model: &M,
    sess: &mut M::Sess,
    logits: Vec<f32>,
    sampler: &mut Sampler,
    stop: &[u32],
    max_tokens: usize,
    on_token: &mut dyn FnMut(&[u32]) -> Flow,
) -> Decoded {
    decode_from(model, sess, Vec::new(), Start::Logits(logits), sampler, stop, max_tokens, on_token)
}

/// Where [`decode_from`] starts.
#[non_exhaustive]
pub enum Start {
    /// The logits to sample the next token from.
    Logits(Vec<f32>),
    /// A token to run first (the last of the reply so far, which the model has not run).
    Run(u32),
}

/// [`decode`] continuing a reply: `out` holds its tokens so far (`on_token` gets them all, the
/// new ones after them; `max_tokens` counts them too). Speculative rounds hand over to it when
/// other requests start decoding on the model ([`decode_rounds_until`]).
#[allow(clippy::too_many_arguments)]
pub fn decode_from<M: TextLm>(
    model: &M,
    sess: &mut M::Sess,
    mut out: Vec<u32>,
    start: Start,
    sampler: &mut Sampler,
    stop: &[u32],
    max_tokens: usize,
    on_token: &mut dyn FnMut(&[u32]) -> Flow,
) -> Decoded {
    let t0 = Instant::now();
    let mut forwards = 0usize;
    let mut reason = StopReason::Length;
    let mut unfed = None;
    // With other requests on the model, the steps join theirs ([`crate::batch::decode_step`]).
    let _batched = crate::batch::decoding();
    let mut logits = match start {
        Start::Logits(l) => l,
        Start::Run(t) => {
            forwards += 1;
            let _decode = crate::pool::decode_scope();
            crate::batch::decode_step(model, sess, t)
        }
    };
    // `OXINFER_BATCH_TRACE`: where this request's time goes between two steps.
    let trace = crate::batch::trace();
    let (mut t_sample, mut t_token, mut t_step) = (0f64, 0f64, 0f64);
    while out.len() < max_tokens {
        let ts = Instant::now();
        let id = sampler.sample(&logits);
        out.push(id);
        if stop.contains(&id) {
            reason = StopReason::Stop;
            break;
        }
        t_sample += ts.elapsed().as_secs_f64();
        let tt = Instant::now();
        let flow = on_token(&out);
        t_token += tt.elapsed().as_secs_f64();
        if flow == Flow::Stop {
            reason = StopReason::Cancelled;
            unfed = Some(id);
            break;
        }
        // The token to run next.
        let mut run = id;
        // Decoding the device chains (the rest of the reply in one call), alone on the model:
        // the chain ends when another request comes, its last token not run.
        if sampler.chainable() && !crate::batch::contended() {
            let n0 = out.len();
            let budget = max_tokens - (n0 - 1);
            let taken = std::cell::Cell::new(0usize);
            let mut stopped = None;
            let mut yielded = false;
            let mut on = |t: u32| -> Chain {
                if out.len() >= max_tokens {
                    // (The last pass: its token is not one of the reply's.)
                    return Chain::Stop;
                }
                out.push(t);
                taken.set(out.len() - n0);
                if stop.contains(&t) {
                    stopped = Some((StopReason::Stop, None));
                } else if on_token(&out) == Flow::Stop {
                    stopped = Some((StopReason::Cancelled, Some(t)));
                } else if crate::batch::contended() {
                    yielded = true;
                }
                if stopped.is_none() && !yielded { Chain::Go } else { Chain::Stop }
            };
            if let Some(n) = decode_chain(model, sess, sampler, id, budget, &mut on, &|| taken.get()) {
                forwards += n;
                if let Some((r, u)) = stopped {
                    (reason, unfed) = (r, u);
                    break;
                }
                // (A chain that ends before the reply does, without a stop: another request
                // came, or the device failed one of its passes and kept those before it. The
                // reply goes on from the last token given, in one-token steps.)
                if !yielded && out.len() >= max_tokens {
                    break;
                }
                run = *out.last().unwrap();
            }
        }
        // A one-token step: on fewer threads where that leaves cores to the rest of the system.
        let _decode = crate::pool::decode_scope();
        let tf = Instant::now();
        logits = crate::batch::decode_step(model, sess, run);
        t_step += tf.elapsed().as_secs_f64();
        forwards += 1;
    }
    if trace && forwards > 0 {
        let per = |t: f64| t * 1e6 / out.len().max(1) as f64;
        eprintln!(
            "[decode: {} tokens, per token {:.0} us sampling, {:.0} us in the callback, {:.0} us for the step (its wait included)]",
            out.len(),
            per(t_sample),
            per(t_token),
            per(t_step)
        );
    }
    Decoded {
        tokens: out,
        forwards,
        secs: t0.elapsed().as_secs_f64(),
        reason,
        unfed,
    }
}

/// A speculative decoder run in verification rounds (Qwen MTP, DSpark): `push` commits the
/// first token of a reply, `step` drafts, verifies and returns the committed tokens.
pub trait RoundDecoder {
    fn push(&mut self, token: u32);
    fn step(&mut self, sampler: &mut Sampler, max_new: usize) -> Vec<u32>;
    /// [`RoundDecoder::step`] that hands each committed token to `emit` as soon as it has it
    /// (a decoder that commits many tokens in one step streams them); `emit` returns false to
    /// stop there (a stop token, or the caller's cancel). By default after the step.
    fn step_emit(&mut self, sampler: &mut Sampler, max_new: usize, emit: &mut dyn FnMut(u32) -> bool) -> Vec<u32> {
        let out = self.step(sampler, max_new);
        for &id in &out {
            emit(id);
        }
        out
    }
    /// Verification rounds run so far.
    fn rounds(&self) -> usize;
}

impl RoundDecoder for MtpDecoder<'_> {
    fn push(&mut self, token: u32) {
        MtpDecoder::push(self, token)
    }
    fn step(&mut self, sampler: &mut Sampler, max_new: usize) -> Vec<u32> {
        MtpDecoder::step(self, sampler, max_new)
    }
    fn rounds(&self) -> usize {
        self.stats.rounds
    }
}

/// Qwen MTP speculative decoding after `dec.prefill(..)` returned `logits` (see
/// [`decode_rounds`]).
pub fn decode_mtp(
    dec: &mut MtpDecoder,
    logits: &[f32],
    sampler: &mut Sampler,
    stop: &[u32],
    max_tokens: usize,
    on_token: &mut dyn FnMut(&[u32]) -> Flow,
) -> Decoded {
    decode_rounds(dec, logits, sampler, stop, max_tokens, on_token)
}

/// Speculative decoding in rounds after the decoder's prefill returned `logits`: samples the
/// first token, then runs verification rounds until a stop token, `max_tokens` tokens (at least
/// one is always generated) or `on_token` stops it (the tokens of the current round are still
/// committed and returned, without further callbacks). `forwards` counts verification rounds.
pub fn decode_rounds<D: RoundDecoder + ?Sized>(
    dec: &mut D,
    logits: &[f32],
    sampler: &mut Sampler,
    stop: &[u32],
    max_tokens: usize,
    on_token: &mut dyn FnMut(&[u32]) -> Flow,
) -> Decoded {
    decode_rounds_until(dec, logits, sampler, stop, max_tokens, on_token, &|| false).0
}

/// [`decode_rounds`] that ends between two rounds once `yield_if` says so (true with the
/// result: its last token was committed but not run, [`Decoded::unfed`]), for the caller to go
/// on with plain steps ([`decode_from`] with [`Start::Run`]): what speculative decoders do when
/// other requests start decoding on the model ([`crate::batch::contended`]), so that their steps
/// join the batched ones.
#[allow(clippy::too_many_arguments)]
pub fn decode_rounds_until<D: RoundDecoder + ?Sized>(
    dec: &mut D,
    logits: &[f32],
    sampler: &mut Sampler,
    stop: &[u32],
    max_tokens: usize,
    on_token: &mut dyn FnMut(&[u32]) -> Flow,
    yield_if: &dyn Fn() -> bool,
) -> (Decoded, bool) {
    let mut yielded = false;
    let t0 = Instant::now();
    let rounds0 = dec.rounds();
    // The prompt is read: among the requests waiting for the model the fewest prompt tokens
    // left go first, and a count left from the prompt (the decoders' own prefills do not end
    // with it) gave every round to the request with the shortest prompt, the others standing
    // still until its reply ended.
    crate::batch::set_remaining(0);
    let first = sampler.sample(logits);
    let mut out = vec![first];
    dec.push(first);
    let mut cancelled = !stop.contains(&first) && on_token(&out) == Flow::Stop;
    // (A round's buffers are a decode step's to the allocator: [`crate::pool::round_scope`].)
    let _rounds = crate::pool::round_scope();
    while !cancelled && !stop.contains(out.last().unwrap()) && out.len() < max_tokens {
        if yield_if() {
            yielded = true;
            break;
        }
        // Other requests on the model ([`crate::batch`]) go between the rounds.
        crate::batch::yield_now();
        dec.step_emit(sampler, max_tokens - out.len(), &mut |id| {
            out.push(id);
            if !cancelled && !stop.contains(&id) && on_token(&out) == Flow::Stop {
                cancelled = true;
            }
            !cancelled && !stop.contains(&id)
        });
    }
    let last = *out.last().unwrap();
    let reason = if stop.contains(&last) {
        StopReason::Stop
    } else if cancelled {
        StopReason::Cancelled
    } else {
        StopReason::Length
    };
    (
        Decoded {
            tokens: out,
            forwards: dec.rounds() - rounds0,
            secs: t0.elapsed().as_secs_f64(),
            reason,
            // The decoder never runs the last committed token until the next round or prefill.
            unfed: (reason != StopReason::Stop).then_some(last),
        },
        yielded,
    )
}

impl Decoded {
    /// This reply's first part followed by `rest`, which went on from it ([`decode_from`]).
    pub fn then(self, rest: Decoded) -> Decoded {
        Decoded {
            forwards: self.forwards + rest.forwards,
            secs: self.secs + rest.secs,
            ..rest
        }
    }
}

/// Statistics of Gemma 4 drafter speculative decoding.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct SpecStats {
    pub forwards: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// Histogram of accepted-draft counts per round.
    pub per_pos: [usize; 16],
}

/// Greedy speculative decoding with the Gemma 4 drafter. Produces exactly the plain greedy
/// sequence. `hidden_last` is the final-normed hidden state of the last prompt token, whose
/// forward the caller already ran. `k` is the maximum draft length: with `fixed` every round
/// drafts it, else each round drafts the length (0 = a plain step) with the most expected tokens
/// per second, starting from 3 ([`crate::spec_cost::ChainPolicy`]). The cache
/// may hold accepted drafts past the last returned token when the limit or the callback ended the
/// loop inside a round: truncate it to the conversation if it continues.
#[allow(clippy::too_many_arguments)]
pub fn decode_speculative(
    model: &Model,
    drafter: &Drafter,
    sess: &mut Session,
    hidden_last: Vec<f32>,
    k: usize,
    fixed: bool,
    eos: &[u32],
    max_tokens: usize,
    on_token: &mut dyn FnMut(&[u32]) -> Flow,
) -> (Decoded, SpecStats) {
    let t0 = Instant::now();
    let h = model.cfg.hidden_size;
    let (ls, lg) = model.cfg.shared_kv_layers();
    let mut stats = SpecStats::default();
    let mut out: Vec<u32> = Vec::new();
    let mut cancelled = false;

    // First token from the prompt's logits (the prefill forward already counted by the caller).
    let logits = model.logits(&hidden_last, 1);
    let mut last = argmax(&logits);
    let mut h_prev = hidden_last; // hidden state of the token that produced `last`
    out.push(last);
    if !eos.contains(&last) && on_token(&out) == Flow::Stop {
        cancelled = true;
    }

    // The draft length policy: the verification passes run the exact kernels.
    let k_max = k.max(1);
    let mut policy = crate::spec_cost::ChainPolicy::new(crate::spec_cost::CostPrior::detect(false));
    // (A round's buffers are a decode step's to the allocator: [`crate::pool::round_scope`].)
    let _rounds = crate::pool::round_scope();
    'outer: while !cancelled && !eos.contains(&last) && out.len() < max_tokens {
        // Draft k tokens from the drafter, chaining its projected hidden state.
        let pos = sess.pos; // index of `last` (not yet in the cache)
        let k_cur = if fixed { k_max } else { policy.choose(k_max, 3) };
        let k = k_cur.min(max_tokens - out.len() - 1);
        let t_round = Instant::now();
        let mut drafts = Vec::with_capacity(k);
        let mut hid = h_prev.clone();
        let mut cur = last;
        for _ in 0..k {
            let _t = prof::start(prof::Cat::Other);
            let emb = model.embed_scaled(cur);
            let (d, nh) = drafter.step(&emb, &hid, pos, sess.cache(ls), sess.cache(lg));
            drafts.push(d);
            hid = nh;
            cur = d;
        }
        stats.drafted += drafts.len();
        let draft_secs = t_round.elapsed().as_secs_f64();
        if stats.forwards == 0 && std::env::var("OXINFER_DEBUG_DRAFT").is_ok() {
            eprintln!("[debug: pos {pos} last {last} drafts {drafts:?}]");
        }

        // Verify: one main forward over [last, drafts...].
        let mut seq = Vec::with_capacity(drafts.len() + 1);
        seq.push(last);
        seq.extend_from_slice(&drafts);
        let check = std::env::var("OXINFER_CHECK_SPEC").is_ok();
        let sess_before = if check { Some(sess.clone()) } else { None };
        let (hs, logits) = model.verify_hidden(sess, &seq);
        stats.forwards += 1;
        let v = model.cfg.vocab_size;
        if let Some(mut s2) = sess_before {
            // Debug: recompute every position through single-token forwards and compare argmaxes.
            for (i, &tk) in seq.iter().enumerate() {
                let l1 = model.forward(&mut s2, &[tk]);
                let lk = &logits[i * v..(i + 1) * v];
                let (a1, ak) = (argmax(&l1), argmax(lk));
                if a1 != ak {
                    eprintln!(
                        "[check: pos {} token {}: t=1 argmax {} ({:.4}) vs t={} argmax {} ({:.4}); cross: t1[{}]={:.4} tk[{}]={:.4}]",
                        pos + i,
                        tk,
                        a1,
                        l1[a1 as usize],
                        seq.len(),
                        ak,
                        lk[ak as usize],
                        ak,
                        l1[ak as usize],
                        a1,
                        lk[a1 as usize]
                    );
                }
            }
        }
        let mut n = 0;
        while n < drafts.len() && argmax(&logits[n * v..(n + 1) * v]) == drafts[n] {
            n += 1;
        }
        stats.accepted += n;
        if n < stats.per_pos.len() {
            stats.per_pos[n] += 1;
        }
        if k == k_cur {
            policy.record(k, n, draft_secs, t_round.elapsed().as_secs_f64() - draft_secs);
        }
        if std::env::var_os("OXINFER_DEBUG_DRAFT").is_some() {
            eprintln!(
                "[drafter: k {k} accepted {n}; ms: draft {:.1} verify {:.1}]",
                draft_secs * 1e3,
                (t_round.elapsed().as_secs_f64() - draft_secs) * 1e3
            );
        }
        if stats.forwards == 1 && std::env::var("OXINFER_DEBUG_DRAFT").is_ok() {
            let truth: Vec<u32> = (0..seq.len()).map(|i| argmax(&logits[i * v..(i + 1) * v])).collect();
            eprintln!("[debug: main argmax after each of {seq:?} = {truth:?}; accepted {n}]");
        }
        for &d in &drafts[..n] {
            if out.len() >= max_tokens {
                sess.truncate(pos + n + 1);
                break 'outer;
            }
            out.push(d);
            if eos.contains(&d) {
                sess.truncate(pos + n);
                break 'outer;
            }
            if on_token(&out) == Flow::Stop {
                sess.truncate(pos + n + 1);
                cancelled = true;
                break 'outer;
            }
        }
        let bonus = argmax(&logits[n * v..(n + 1) * v]);
        // Keep only [last, drafts[..n]] in the cache; `bonus` is processed by the next round.
        sess.truncate(pos + n + 1);
        h_prev = hs[n * h..(n + 1) * h].to_vec();
        last = bonus;
        if out.len() >= max_tokens {
            break;
        }
        out.push(bonus);
        if !eos.contains(&bonus) && on_token(&out) == Flow::Stop {
            cancelled = true;
        }
    }
    let end = *out.last().unwrap();
    let reason = if eos.contains(&end) {
        StopReason::Stop
    } else if cancelled {
        StopReason::Cancelled
    } else {
        StopReason::Length
    };
    let d = Decoded {
        tokens: out,
        forwards: stats.forwards,
        secs: t0.elapsed().as_secs_f64(),
        reason,
        unfed: (reason != StopReason::Stop).then_some(end),
    };
    (d, stats)
}

/// Incremental detokenizer for streaming: turns the growing list of generated tokens into text
/// deltas, holding back an incomplete UTF-8 sequence, dropping the thinking delimiters and
/// stopping at the first tool call (the host runs the call; its text is not shown).
pub struct TextStream {
    printed: usize,
    /// The text of the ids [`TextStream::delta`] decoded last.
    decoded: TextSoFar,
    soc: u32,
    eoc: u32,
    call: Option<u32>,
    /// The call token came outside a thinking block.
    call_seen: bool,
    thinking: bool,
    /// Whether the reply starts inside a thinking block.
    think0: bool,
    /// No tool call is looked for: a raw continuation is all text ([`TextStream::continuing`]).
    no_calls: bool,
    tags: Option<Tags>,
    /// The token that opens a message header and those that end it ([`ChatFormat::message_header`]).
    header: Option<(u32, Vec<u32>)>,
    /// Special tokens are part of the text ([`ChatFormat::keeps_special_tokens`]).
    keep_special: bool,
    marks: Option<Marks>,
    /// The token inside the text that opens the tool calls, the text before it that belongs to
    /// them ([`ChatFormat::tool_call_lead`]), and whether the token came.
    lead: Option<(u32, &'static str, bool)>,
    recips: Option<Recips>,
    /// The format's calls are also bare JSON objects in the text ([`ChatFormat::json_calls`]).
    json_fmt: bool,
    /// Where those are looked for: the tools are declared ([`TextStream::with_tools`]).
    json: Option<JsonCalls>,
}

/// The calls of a format whose calls are JSON objects in the text (Llama 3), while a reply is
/// read: the declared tools' names, how far the text is known to hold no call's start, and
/// where the calls start once found.
struct JsonCalls {
    names: Vec<String>,
    from: usize,
    at: Option<usize>,
}

/// The token ids of a format whose reply is messages addressed to a recipient
/// ([`crate::chat::Recipients`]), and where the reply is.
struct Recips {
    open: u32,
    sep: u32,
    role: Vec<u32>,
    think: Vec<u32>,
    text: Vec<Vec<u32>>,
    /// The tokens that end a message.
    end: Vec<u32>,
    /// The tokens of the header the reply starts inside, if it starts inside one: a chat
    /// reply does (the generation prompt opens it), a raw continuation only when its prompt
    /// ends in one ([`TextStream::continuing`]).
    start: Option<Vec<u32>>,
    /// The tokens of the header being read.
    header: Option<Vec<u32>>,
    called: bool,
    /// The last token was a header's or a message's delimiter, not content.
    markup: bool,
}

/// What a message is, by its header.
#[derive(Clone, Copy, PartialEq)]
enum To {
    Think,
    Text,
    Call,
}

impl Recips {
    fn to(&self, header: &[u32]) -> To {
        let name = header.strip_prefix(&self.role[..]).unwrap_or(header);
        if name == self.think {
            To::Think
        } else if self.text.iter().any(|t| name == t) {
            To::Text
        } else {
            To::Call
        }
    }
}

/// The state of a format whose blocks are marked in plain text ([`crate::chat::TextMarks`]).
struct Marks {
    m: crate::chat::TextMarks,
    /// Bytes of the decoded reply read so far.
    raw: usize,
    called: bool,
    /// A thinking block opened or closed since the last [`TextStream::on_token`].
    flipped: bool,
    /// The line break after a mark is still to drop.
    skip_nl: bool,
}

/// The decoded text of a reply's ids, extended token by token: [`TextStream::delta`] decoded
/// the whole reply again at every token (2 ms a token at 16k tokens).
#[derive(Default)]
struct TextSoFar {
    ids: Vec<u32>,
    skip: bool,
    text: String,
}

impl TextSoFar {
    /// The tokens before the new ones that are decoded again with them, so that a decoder that
    /// reads its neighbours (byte fallback, a stripped first space, UTF-8 split across tokens)
    /// sees them.
    const WINDOW: usize = 16;

    /// `tok.decode(ids, skip)`. When `ids` extend the last ids, only the new ones and the
    /// window before them are decoded: the window's text must be the end of the text so far
    /// and the start of its text with the new ones, else (a character split at the window's
    /// start, a decoder that changed earlier text) the whole is decoded.
    fn decode(&mut self, tok: &Tokenizer, ids: &[u32], skip: bool) -> anyhow::Result<&str> {
        let a = self.ids.len();
        if skip == self.skip
            && a >= Self::WINDOW
            && ids.len() >= a
            && ids[..a] == self.ids[..]
            && let Some(tail) = self.tail(tok, ids)?
        {
            self.text.push_str(&tail);
            self.ids.extend_from_slice(&ids[a..]);
            return Ok(&self.text);
        }
        self.text = tok.decode(ids, skip)?;
        self.ids.clear();
        self.ids.extend_from_slice(ids);
        self.skip = skip;
        Ok(&self.text)
    }

    /// The text `ids` add after the last ids, None when the window cannot tell.
    fn tail(&self, tok: &Tokenizer, ids: &[u32]) -> anyhow::Result<Option<String>> {
        let a = self.ids.len();
        if ids.len() == a {
            return Ok(Some(String::new()));
        }
        // A window that starts inside a character starts with U+FFFD: start a token earlier.
        for w in (a.saturating_sub(Self::WINDOW + 4)..=a - Self::WINDOW).rev() {
            let head = tok.decode(&ids[w..a], self.skip)?;
            if head.is_empty() || head.starts_with('\u{FFFD}') {
                continue;
            }
            if !self.text.ends_with(&head) {
                return Ok(None);
            }
            let all = tok.decode(&ids[w..], self.skip)?;
            return Ok(all.strip_prefix(head.as_str()).map(str::to_string));
        }
        Ok(None)
    }
}

/// How much of `text`, a reply decoded so far, can be shown: all of it when it is `final_`,
/// else up to the U+FFFD it ends in, which wait for the character to complete. A byte-level
/// decoder gives one for the incomplete bytes, byte fallback one per byte of the whole run of
/// byte tokens (the characters it completed before included): holding one character's bytes
/// printed the others, then skipped the text that replaced them.
pub fn stable_len(text: &str, final_: bool) -> usize {
    if final_ {
        text.len()
    } else {
        text.trim_end_matches('\u{FFFD}').len()
    }
}

impl JsonCalls {
    /// How much of `text` (the reply's text so far, decoded without special tokens) is text:
    /// up to the calls (the white space before them left out), and before the end of the reply
    /// (not `final_`) up to what may start one and to white space at the end. At the end, calls
    /// that do not parse are text. Inside reasoning (`thinking`) nothing is looked for.
    fn cut(&mut self, text: &str, thinking: bool, final_: bool) -> usize {
        // (Only the text whose characters are complete is read.)
        let stable = stable_len(text, false);
        if thinking {
            self.from = self.from.max(stable);
            return text.len();
        }
        let from = self.from.min(stable);
        let mut maybe = None;
        if self.at.is_none() && text.is_char_boundary(from) && text.is_char_boundary(stable) {
            match crate::tools::llama::call_start(&text[from..stable], Some(&self.names)) {
                Some(crate::tools::llama::CallStart::At(i)) => self.at = Some(from + i),
                Some(crate::tools::llama::CallStart::Maybe(i)) => {
                    self.from = from + i;
                    maybe = Some(from + i);
                }
                None => self.from = stable,
            }
        }
        if final_
            && let Some(a) = self.at
            && crate::tools::llama::calls_from(&text[a..], false).is_empty()
        {
            self.at = None;
        }
        match (self.at, maybe) {
            (Some(a), _) => text[..a].trim_end().len(),
            _ if final_ => text.len(),
            (None, Some(m)) => text[..m].trim_end().len(),
            (None, None) => text.trim_end().len(),
        }
    }
}

/// The length of the longest suffix of `text` that starts `mark` without completing it.
fn partial_suffix(text: &str, mark: &str) -> usize {
    (1..mark.len().min(text.len() + 1))
        .rev()
        .find(|&i| text.is_char_boundary(text.len() - i) && mark.starts_with(&text[text.len() - i..]))
        .unwrap_or(0)
}

/// The token ids of a format whose blocks are tags of several tokens
/// ([`crate::chat::TagTokens`]), and the tag being read (whether it opens, its name's tokens).
struct Tags {
    open: u32,
    close: u32,
    sep: u32,
    think: Vec<u32>,
    calls: Vec<u32>,
    tag: Option<(bool, Vec<u32>)>,
    called: bool,
}

impl TextStream {
    pub fn new(fmt: &dyn ChatFormat, think: bool, tok: &Tokenizer) -> Self {
        let (soc, eoc) = fmt.think_tokens();
        let id = |t: &str| if t.is_empty() { None } else { tok.token_to_id(t) };
        let (soc, eoc) = (id(soc).unwrap_or(u32::MAX), id(eoc).unwrap_or(u32::MAX));
        let tags = fmt.tag_tokens().and_then(|t| {
            let name = |s: &str| tok.encode(s, false).ok().map(|e| e.get_ids().to_vec());
            Some(Tags {
                open: tok.token_to_id(t.open)?,
                close: tok.token_to_id(t.close)?,
                sep: tok.token_to_id(t.sep)?,
                think: name(t.think)?,
                calls: name(t.calls)?,
                tag: None,
                called: false,
            })
        });
        Self {
            printed: 0,
            decoded: TextSoFar::default(),
            soc,
            eoc,
            call: id(fmt.tool_call_marker()),
            call_seen: false,
            thinking: fmt.starts_in_thinking(think),
            think0: fmt.starts_in_thinking(think),
            no_calls: false,
            tags,
            header: fmt
                .message_header()
                .and_then(|(open, ends)| Some((tok.token_to_id(open)?, ends.iter().filter_map(|t| tok.token_to_id(t)).collect()))),
            keep_special: fmt.keeps_special_tokens(),
            marks: fmt.text_marks().map(|m| Marks {
                m,
                raw: 0,
                called: false,
                flipped: false,
                skip_nl: false,
            }),
            lead: fmt
                .tool_call_lead()
                .and_then(|(token, before)| Some((tok.token_to_id(token)?, before, false))),
            recips: fmt.recipients().and_then(|r| {
                let ids = |s: &str| tok.encode(s, false).ok().map(|e| e.get_ids().to_vec());
                Some(Recips {
                    open: tok.token_to_id(r.open)?,
                    sep: tok.token_to_id(r.sep)?,
                    role: ids(r.role)?,
                    think: ids(r.think)?,
                    text: r.text.iter().map(|t| ids(t)).collect::<Option<_>>()?,
                    end: r.end.iter().filter_map(|t| tok.token_to_id(t)).collect(),
                    start: Some(Vec::new()),
                    header: Some(Vec::new()),
                    called: false,
                    markup: false,
                })
            }),
            json_fmt: fmt.json_calls(),
            json: None,
        }
    }

    /// Declares the turn's tools. A format whose calls are also bare JSON objects in the text,
    /// which only their shape tells from text ([`ChatFormat::json_calls`]: Llama 3's `{"name":
    /// NAME, "parameters": {...}}`), has them looked for only then, and only for these names: a
    /// JSON answer such as `{"name": "Ada"}` is text. From where one starts nothing is shown,
    /// and what may be its start (a `{`, white space) is held until the next tokens tell; if
    /// the reply ends without calls that parse there, it is text after all.
    pub fn with_tools(mut self, tools: &[crate::tools::ToolSpec]) -> Self {
        if self.json_fmt && !self.no_calls && !tools.is_empty() {
            self.json = Some(JsonCalls {
                names: tools.iter().map(|t| t.name.clone()).collect(),
                from: 0,
                at: None,
            });
        }
        self
    }

    /// Whether what the reply is (its reasoning, its calls) is read in its decoded text (marks
    /// in plain text, calls as JSON), which [`TextStream::delta`] then reads at every token.
    pub fn reads_text(&self) -> bool {
        self.marks.is_some() || self.json.is_some()
    }

    /// The stream of a raw continuation of `context` (the tokens the model continues, no chat
    /// template: [`crate::engine::Engine::complete`] and the like), without thinking mode.
    ///
    /// A format whose reply is addressed messages ([`crate::chat::Recipients`]) reads a chat
    /// reply from inside the header its generation prompt opens. A raw prompt opens one only
    /// when it ends in one (after the token that opens a message, before the one that ends its
    /// header): then the stream goes on from that header. Otherwise (plain text, or a prompt
    /// that ends inside a message, a reply given to continue) what the model writes is text
    /// from its first token, where it was read as a header that never ended and nothing of it
    /// was shown.
    ///
    /// No tool call is looked for: what the model writes after a call's opening token is text
    /// of the continuation too (it was cut there, its tokens counted and not returned).
    pub fn continuing(fmt: &dyn ChatFormat, tok: &Tokenizer, context: &[u32]) -> Self {
        let mut s = Self::new(fmt, false, tok);
        (s.call, s.lead, s.no_calls, s.json) = (None, None, true, None);
        if let Some(r) = &mut s.recips {
            let last = context.iter().rposition(|&t| t == r.open || t == r.sep);
            r.start = last.filter(|&i| context[i] == r.open).map(|i| context[i + 1..].to_vec());
            r.header = r.start.clone();
        }
        s
    }

    /// Whether the last token given to [`TextStream::on_token`] was markup of a reply written
    /// as addressed messages (a header's token, a message's end): not content, whatever
    /// [`TextStream::thinking`] says.
    pub fn markup(&self) -> bool {
        self.recips.as_ref().is_some_and(|r| r.markup)
    }

    /// Whether the reply has opened its tool calls (outside a thinking block: a call the model
    /// writes in its reasoning is reasoning, as vLLM and llama.cpp read it).
    pub fn called(&self) -> bool {
        self.call_seen
            || self.tags.as_ref().is_some_and(|t| t.called)
            || self.marks.as_ref().is_some_and(|m| m.called)
            || self.lead.is_some_and(|l| l.2)
            || self.recips.as_ref().is_some_and(|r| r.called)
            || self.json.as_ref().is_some_and(|j| j.at.is_some())
    }

    /// The token ids that open and close a thinking block (`u32::MAX` if none).
    pub fn think_tokens(&self) -> (u32, u32) {
        (self.soc, self.eoc)
    }

    /// Whether the text so far ends inside a thinking block.
    pub fn thinking(&self) -> bool {
        self.thinking
    }

    /// Tracks thinking blocks; call for each new token before [`TextStream::delta`]. Returns
    /// true if the token opened or closed a thinking block.
    pub fn on_token(&mut self, id: u32) -> bool {
        // Marks in plain text are found in the decoded text ([`TextStream::delta`]): the change
        // is reported with the next token.
        if let Some(m) = &mut self.marks {
            return std::mem::take(&mut m.flipped);
        }
        if let Some(t) = &mut self.tags {
            if id == t.open || id == t.close {
                t.tag = Some((id == t.open, Vec::new()));
            } else if id == t.sep {
                if let Some((opens, name)) = t.tag.take() {
                    if name == t.think {
                        self.thinking = opens;
                        return true;
                    }
                    t.called |= opens && name == t.calls && !self.thinking && !self.no_calls;
                }
            } else if let Some((_, name)) = &mut t.tag {
                name.push(id);
            }
            return false;
        }
        if let Some(r) = &mut self.recips {
            let was = self.thinking;
            if id == r.open {
                (r.header, r.markup) = (Some(Vec::new()), true);
            } else if id == r.sep && r.header.is_some() {
                let header = r.header.take().unwrap_or_default();
                let to = r.to(&header);
                self.thinking = to == To::Think;
                r.called |= to == To::Call;
                r.markup = true;
            } else if let Some(h) = &mut r.header {
                h.push(id);
                r.markup = true;
            } else {
                // (A message's end is a special token, of which `delta` shows nothing.)
                r.markup = r.end.contains(&id);
            }
            return self.thinking != was;
        }
        if let Some((token, _, called)) = &mut self.lead {
            *called |= id == *token && !self.thinking;
        }
        self.call_seen |= Some(id) == self.call && !self.thinking;
        if id == self.soc {
            self.thinking = true;
        } else if id == self.eoc {
            self.thinking = false;
        } else {
            return false;
        }
        true
    }

    /// The new stable text of `out` since the last call (empty if none; `final_` flushes an
    /// incomplete character too). `out` must not include a stop token.
    pub fn delta(&mut self, tok: &Tokenizer, out: &[u32], final_: bool) -> String {
        if self.marks.is_some() {
            return self.delta_marks(tok, out, final_);
        }
        // Thinking delimiters are rendered as dimming, never as text (some tokenizers keep them).
        // Nothing is shown from the call token on (outside a thinking block: in one it is
        // reasoning).
        let visible = match self.call.and_then(|c| self.outside_thinking(out, c)) {
            Some(i) => &out[..i],
            None => out,
        };
        // Calls opened by a token inside their text (`\n\n<｜DSML｜`): nothing is shown from that
        // token on, nor the text that leads to it.
        let led = self
            .lead
            .and_then(|(token, before, _)| Some((self.outside_thinking(visible, token)?, before)));
        let visible = match led {
            Some((i, _)) => &visible[..i],
            None => visible,
        };
        let shown: Vec<u32> = match (&self.recips, &self.tags) {
            // Headers are not text, and nothing is shown from the header of a tool call.
            (Some(r), _) => {
                let (mut shown, mut header) = (Vec::new(), r.start.clone());
                for &id in visible {
                    if id == r.open {
                        header = Some(Vec::new());
                    } else if id == r.sep && header.is_some() {
                        if r.to(&header.take().unwrap_or_default()) == To::Call {
                            break;
                        }
                    } else if let Some(h) = &mut header {
                        h.push(id);
                    } else {
                        shown.push(id);
                    }
                }
                shown
            }
            // Tags are not text, and nothing is shown from the tag that opens the tool calls.
            (None, Some(t)) => {
                let (mut shown, mut tag): (Vec<u32>, Option<(bool, Vec<u32>)>) = (Vec::new(), None);
                let mut thinking = self.think0;
                for &id in visible {
                    if id == t.open || id == t.close {
                        tag = Some((id == t.open, Vec::new()));
                    } else if id == t.sep && tag.is_some() {
                        let (opens, name) = tag.take().unwrap_or_default();
                        if name == t.think {
                            thinking = opens;
                        } else if opens && name == t.calls && !thinking && !self.no_calls {
                            break;
                        }
                    } else if let Some((_, name)) = &mut tag {
                        name.push(id);
                    } else {
                        shown.push(id);
                    }
                }
                shown
            }
            (None, None) => {
                // What a message header holds between its opening token and its content kind is a name.
                let mut in_header = false;
                visible
                    .iter()
                    .copied()
                    .filter(|&t| {
                        if let Some((open, ends)) = &self.header {
                            if t == *open {
                                in_header = true;
                            } else if in_header && !ends.contains(&t) {
                                return false;
                            } else {
                                in_header = false;
                            }
                        }
                        t != self.soc && t != self.eoc
                    })
                    .collect()
            }
        };
        if let Ok(full) = self.decoded.decode(tok, &shown, !self.keep_special) {
            let text = match (led, self.lead) {
                // The calls came: the reply's text ends before what leads to them (the whole
                // of it, or the part the model wrote).
                (Some((_, before)), _) => {
                    let cut = (0..before.len())
                        .find(|&i| before.is_char_boundary(i) && full.ends_with(&before[i..]))
                        .map_or(0, |i| before.len() - i);
                    &full[..full.len() - cut]
                }
                // What could lead to them is held back until the next token tells.
                (None, Some((_, before, _))) if !final_ => {
                    let held = if full.ends_with(before) {
                        before.len()
                    } else {
                        partial_suffix(full, before)
                    };
                    &full[..full.len() - held]
                }
                _ => full,
            };
            let text = match &mut self.json {
                Some(j) => &text[..j.cut(text, self.thinking, final_)],
                None => text,
            };
            let stable = stable_len(text, final_);
            if stable > self.printed && text.is_char_boundary(stable) {
                let from = std::mem::replace(&mut self.printed, stable);
                return text[from..stable].to_string();
            }
        }
        String::new()
    }

    /// The position of the first `token` in `out` that is outside a thinking block (formats
    /// whose blocks open and close with single tokens).
    fn outside_thinking(&self, out: &[u32], token: u32) -> Option<usize> {
        let mut thinking = self.think0;
        out.iter().position(|&t| {
            if t == self.soc {
                thinking = true;
            } else if t == self.eoc {
                thinking = false;
            }
            t == token && !thinking
        })
    }

    /// The reply `out` (all its tokens, of a stream that has seen none) decoded with its
    /// special tokens, without its reasoning: what its tool calls are read from. A call the
    /// model writes inside its reasoning is reasoning (vLLM and llama.cpp read calls from the
    /// text after the reasoning only). A reply of addressed messages is all of it: what a
    /// message is, its header says.
    pub fn without_reasoning(mut self, tok: &Tokenizer, out: &[u32]) -> anyhow::Result<String> {
        if let Some(m) = &self.marks {
            // Marks in plain text: what is between them goes, up to the calls, after which
            // nothing is looked for (as [`TextStream::delta`] reads them).
            let raw = tok.decode(out, false)?;
            let (mut rest, mut kept, mut thinking) = (raw.as_str(), String::new(), self.thinking);
            loop {
                let at = |mark: &str| rest.find(mark).filter(|_| !mark.is_empty());
                if thinking {
                    let Some(i) = at(m.m.think_close) else { break };
                    rest = &rest[i + m.m.think_close.len()..];
                    thinking = false;
                    continue;
                }
                match (at(m.m.think_open), at(m.m.call)) {
                    (Some(t), c) if c.is_none_or(|c| t < c) => {
                        kept.push_str(&rest[..t]);
                        rest = &rest[t + m.m.think_open.len()..];
                        thinking = true;
                    }
                    _ => {
                        kept.push_str(rest);
                        break;
                    }
                }
            }
            return Ok(kept);
        }
        if self.recips.is_some() {
            return tok.decode(out, false);
        }
        let mut kept = Vec::with_capacity(out.len());
        for &id in out {
            let was = self.thinking;
            self.on_token(id);
            if !was && !self.thinking {
                kept.push(id);
            }
        }
        tok.decode(&kept, false)
    }

    /// The tool calls of the reply `out` (all its tokens, of a stream that has seen none), read
    /// from the reply without its reasoning ([`TextStream::without_reasoning`]): the engine's,
    /// the CLI's and the browser build's rule.
    pub fn tool_calls(
        self,
        fmt: &dyn ChatFormat,
        tok: &Tokenizer,
        out: &[u32],
        tools: &[crate::tools::ToolSpec],
    ) -> anyhow::Result<Vec<crate::tools::ToolCall>> {
        Ok(fmt.parse_tool_calls_for(&self.without_reasoning(tok, out)?, tools))
    }

    /// [`TextStream::delta`] for marks in plain text: the marks are not shown, nor the line break
    /// that leads to the closing one or to the tool calls, nor the one after a thinking mark;
    /// nothing is shown from the tool calls on. The text stops at a thinking mark, which is
    /// applied by the next call (so that [`TextStream::thinking`] says what the returned text
    /// is), and the start of a possible mark is held back until `final_`.
    fn delta_marks(&mut self, tok: &Tokenizer, out: &[u32], final_: bool) -> String {
        let Ok(text) = self.decoded.decode(tok, out, true) else {
            return String::new();
        };
        let stable = stable_len(text, final_);
        let m = self.marks.as_mut().unwrap();
        let mut shown = String::new();
        while !m.called && m.raw < stable && text.is_char_boundary(stable) {
            let rest = &text[m.raw..stable];
            if m.skip_nl {
                m.skip_nl = false;
                m.raw += usize::from(rest.starts_with('\n'));
                continue;
            }
            let toggle = if self.thinking { m.m.think_close } else { m.m.think_open };
            let at = |mark: &str| rest.find(mark).filter(|_| !mark.is_empty());
            // (Calls are not looked for inside a thinking block.)
            let calls = !self.thinking && !self.no_calls;
            let call = if calls { at(m.m.call) } else { None };
            let next = match (at(toggle), call) {
                (Some(t), Some(c)) if c < t => Some((c, true)),
                (Some(t), _) => Some((t, false)),
                (None, Some(c)) => Some((c, true)),
                (None, None) => None,
            };
            let Some((i, is_call)) = next else {
                let hold = if final_ {
                    0
                } else {
                    let lead = |mark: &str| partial_suffix(rest, &format!("\n{mark}")).max(partial_suffix(rest, mark));
                    lead(toggle).max(if calls { lead(m.m.call) } else { 0 })
                };
                shown.push_str(&rest[..rest.len() - hold]);
                m.raw += rest.len() - hold;
                break;
            };
            let before = &rest[..i];
            let lead = self.thinking || is_call;
            shown.push_str(if lead {
                before.strip_suffix('\n').unwrap_or(before)
            } else {
                before
            });
            m.raw += i;
            if is_call {
                m.called = true;
            } else if shown.is_empty() || final_ {
                m.raw += toggle.len();
                self.thinking = !self.thinking;
                (m.flipped, m.skip_nl) = (true, true);
                if !final_ {
                    break;
                }
            } else {
                break;
            }
        }
        shown
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The text a reply's ids decode to, extended token by token, is the text of the whole at
    /// every length, also where a character is split across tokens or a token is no UTF-8.
    #[cfg(has_test_data)]
    #[test]
    fn extended_decoding_is_whole_decoding() {
        let fallback = r#"{
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
            "decoder": {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"}, {"type": "Strip", "content": " ", "start": 1, "stop": 0}]},
            "added_tokens": [{"id": 7, "content": "<end>", "special": true, "normalized": false}],
            "model": {"type": "BPE", "byte_fallback": true, "vocab": {"<unk>": 0, "a": 1, "▁": 2, "▁a": 3, "<0xE2>": 4, "<0x82>": 5, "<0xAC>": 6, "<end>": 7, "<0xFF>": 8}, "merges": [["▁", "a"]]}
        }"#;
        let metaspace = r#"{
            "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
            "model": {"type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0.0], ["▁he", -1.0], ["llo", -1.5], ["▁", -3.0], ["é", -4.0]]}
        }"#;
        let toks = [
            Tokenizer::from_bytes(include_str!("../tests/data/deepseek41_tokenizer_small.json")).unwrap(),
            Tokenizer::from_bytes(fallback).unwrap(),
            Tokenizer::from_bytes(metaspace).unwrap(),
        ];
        for tok in &toks {
            let n = tok.get_vocab_size(true) as u64;
            for seed in 1..20u64 {
                let mut x = seed;
                let ids: Vec<u32> = (0..120)
                    .map(|_| {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        ((x >> 33) % n) as u32
                    })
                    .collect();
                for skip in [false, true] {
                    let mut d = TextSoFar::default();
                    for k in 0..=ids.len() {
                        let want = tok.decode(&ids[..k], skip).unwrap();
                        assert_eq!(d.decode(tok, &ids[..k], skip).unwrap(), want, "seed {seed}, {k} tokens");
                    }
                }
            }
        }
    }

    /// Characters a byte-fallback vocabulary spells in byte tokens (Mistral's and Llama 2's
    /// CJK): a run of byte tokens that does not end on a character decodes to one U+FFFD per
    /// byte, the run's whole characters included, so the streamed text is held back until the
    /// run reads again. Holding three bytes printed the U+FFFDs and then skipped the text that
    /// replaced them.
    #[test]
    fn byte_runs_stream_their_characters() {
        let tok = Tokenizer::from_bytes(
            r#"{
            "decoder": {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"}]},
            "model": {"type": "BPE", "byte_fallback": true, "vocab": {"<unk>": 0, "a": 1, "▁b": 2,
                "<0xE4>": 3, "<0xB8>": 4, "<0xAD>": 5, "<0xE6>": 6, "<0x96>": 7, "<0x87>": 8, "<0xF0>": 9, "<0x9F>": 10, "<0x98>": 11, "<0x80>": 12},
                "merges": []}
        }"#,
        )
        .unwrap();
        // a 中文 b, a 😀 b, 中 alone at the end.
        for ids in [vec![1, 3, 4, 5, 6, 7, 8, 2], vec![1, 9, 10, 11, 12, 2], vec![1, 3, 4, 5]] {
            let mut ts = TextStream::new(&crate::chat::GemmaChat, false, &tok);
            let mut text = String::new();
            for k in 1..=ids.len() {
                ts.on_token(ids[k - 1]);
                let d = ts.delta(&tok, &ids[..k], false);
                assert!(!d.contains('\u{FFFD}'), "{ids:?} at {k}: {d:?}");
                text.push_str(&d);
            }
            text.push_str(&ts.delta(&tok, &ids, true));
            assert_eq!(text, tok.decode(&ids, false).unwrap());
        }
    }

    /// [`stable_len`] as a caller that decodes the whole reply at every token uses it
    /// (Unlimited-OCR's command line): a run of byte-fallback tokens that does not end on a
    /// character shows none of its U+FFFD, and the text is the reply's. Holding back the last
    /// three bytes printed the U+FFFD of the run's earlier bytes.
    #[test]
    fn stable_len_holds_a_whole_byte_run() {
        let tok = Tokenizer::from_bytes(
            r#"{
            "decoder": {"type": "Sequence", "decoders": [{"type": "ByteFallback"}, {"type": "Fuse"}]},
            "model": {"type": "BPE", "byte_fallback": true, "vocab": {"<unk>": 0, "a": 1, "<0xE4>": 2, "<0xB8>": 3, "<0xAD>": 4, "<0xE6>": 5, "<0x96>": 6, "<0x87>": 7}, "merges": []}
        }"#,
        )
        .unwrap();
        // a 中文 a
        let ids = [1, 2, 3, 4, 5, 6, 7, 1];
        let (mut printed, mut shown) = (0, String::new());
        for k in 1..=ids.len() {
            let text = tok.decode(&ids[..k], false).unwrap();
            let stable = stable_len(&text, k == ids.len());
            if stable > printed && text.is_char_boundary(stable) {
                shown.push_str(&text[printed..stable]);
                printed = stable;
            }
        }
        assert_eq!(shown, "a中文a");
    }

    /// Kimi K3's tags: a `tools` block the model opens inside its `think` block is reasoning,
    /// streamed as such, and no call is read from it; one after the reasoning is a call.
    #[test]
    fn kimi_calls_in_reasoning_are_reasoning() {
        use crate::tools::kimi::{self, close, open};
        let chars = crate::kimi::byte_chars();
        let normal: Vec<(String, u32)> = chars.iter().enumerate().map(|(b, c)| (c.to_string(), b as u32)).collect();
        let added: Vec<(String, u32, bool)> = ["<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"]
            .iter()
            .enumerate()
            .map(|(i, s)| (s.to_string(), 300 + i as u32, i == 3))
            .collect();
        let tok = crate::tokenizer::from_value(&crate::kimi::bpe_json(&normal, &added)).unwrap();
        let call = |tz: &str| {
            let mut args = serde_json::Map::new();
            args.insert("tz".into(), tz.into());
            crate::tools::ToolCall::new("get_time", args)
        };
        for real in [false, true] {
            let tail = if real { kimi::calls(&[call("UTC")]) } else { String::new() };
            let reply = format!(
                "hm{} no{}{}Yes.{}{tail}",
                kimi::calls(&[call("Mars")]),
                close("think"),
                open("response", &[]),
                close("response"),
            );
            let ids = tok.encode(reply.as_str(), false).unwrap().get_ids().to_vec();
            let mut stream = TextStream::new(&crate::chat::KimiChat, true, &tok);
            let (mut thinking, mut text) = (String::new(), String::new());
            for n in 1..=ids.len() {
                stream.on_token(ids[n - 1]);
                let d = stream.delta(&tok, &ids[..n], n == ids.len());
                if stream.thinking() { &mut thinking } else { &mut text }.push_str(&d);
                if stream.thinking() {
                    assert!(!stream.called(), "{real}: called at {n}");
                }
            }
            assert!(thinking.starts_with("hm") && thinking.ends_with(" no"), "{real}: {thinking:?}");
            assert_eq!((text.as_str(), stream.called()), ("Yes.", real));
            let raw = TextStream::new(&crate::chat::KimiChat, true, &tok)
                .without_reasoning(&tok, &ids)
                .unwrap();
            let want = if real { vec![call("UTC")] } else { Vec::new() };
            assert_eq!(kimi::parse_calls(&raw), want, "{real}: {raw:?}");
        }
    }

    /// [`TextStream::tool_calls`], what the CLI and the browser build read a reply's calls
    /// with: a call the model writes inside its reasoning is reasoning, one after it is a call.
    /// (Both read them from the whole decoded reply before: the call in the reasoning was run.)
    #[test]
    fn tool_calls_are_read_outside_the_reasoning() {
        use crate::chat::ChatFormat;
        let (special, base) = (crate::qwen::tiny::SPECIAL, crate::qwen::tiny::SPECIAL_BASE);
        let tok = crate::tokenizer::from_value(&crate::inkling::tiny::byte_tokenizer(&special, base)).unwrap();
        let fmt = &crate::chat::QWEN3;
        let tool: crate::tools::ToolSpec = serde_json::from_value(serde_json::json!({
            "name": "get_time",
            "description": "Current time",
            "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]},
        }))
        .unwrap();
        let call = |tz: &str| {
            let mut args = serde_json::Map::new();
            args.insert("tz".into(), tz.into());
            crate::tools::ToolCall::new("get_time", args)
        };
        let (open, close) = fmt.think_tokens();
        let open = if fmt.starts_in_thinking(true) { "" } else { open };
        for real in [false, true] {
            let tail = if real {
                fmt.assistant_text("", &[call("UTC")])
            } else {
                String::new()
            };
            let reply = format!("{open}Maybe {} no{close}Sure.{tail}", fmt.assistant_text("", &[call("Mars")]));
            let ids = tok.encode(reply.as_str(), false).unwrap().get_ids().to_vec();
            let calls = TextStream::new(fmt, true, &tok)
                .tool_calls(fmt, &tok, &ids, std::slice::from_ref(&tool))
                .unwrap();
            let want = if real { vec![call("UTC")] } else { Vec::new() };
            assert_eq!(calls, want, "{reply:?}");
        }
    }

    /// What the CLI (`--tools`, its `Printer`) and the browser build stream of a reply: the
    /// stream with the declared tools (the built-in ones) shows the text before a call and
    /// nothing of the call, streamed a byte a token, for Llama 3 (bare JSON), Qwen and Mistral.
    /// Without the tools declared, Llama 3's call was shown as text.
    #[test]
    fn declared_tools_hide_the_calls_json() {
        use crate::chat::ChatFormat;
        let tools = crate::tools::builtin_specs();
        let mut args = serde_json::Map::new();
        args.insert("expression".into(), "6 * 7".into());
        let call = crate::tools::ToolCall::new("calculate", args);
        let llama = crate::inkling::tiny::byte_tokenizer(&["<|python_tag|>", "<|eot_id|>", "<|eom_id|>"], 256);
        let qwen = crate::inkling::tiny::byte_tokenizer(&crate::qwen::tiny::SPECIAL, crate::qwen::tiny::SPECIAL_BASE);
        let mistral = crate::inkling::tiny::byte_tokenizer(&crate::mistral4::tiny::SPECIAL, crate::mistral4::tiny::SPECIAL_BASE);
        let json = r#"{"name": "calculate", "parameters": {"expression": "6 * 7"}}"#;
        let cases: [(&dyn ChatFormat, serde_json::Value, String); 3] = [
            (&crate::chat::Llama3Chat::TODAY, llama, format!("Let me compute.\n\n{json}")),
            (
                &crate::chat::QWEN3,
                qwen,
                crate::chat::QWEN3.assistant_text("Let me compute.", std::slice::from_ref(&call)),
            ),
            (
                &crate::chat::MistralChat,
                mistral,
                crate::chat::MistralChat.assistant_text("Let me compute.", std::slice::from_ref(&call)),
            ),
        ];
        for (fmt, tok, reply) in cases {
            let tok = crate::tokenizer::from_value(&tok).unwrap();
            let ids = tok.encode(reply.as_str(), false).unwrap().get_ids().to_vec();
            let stream = |tools: &[crate::tools::ToolSpec]| {
                let mut ts = TextStream::new(fmt, false, &tok).with_tools(tools);
                let mut shown = String::new();
                for n in 1..=ids.len() {
                    ts.on_token(ids[n - 1]);
                    shown.push_str(&ts.delta(&tok, &ids[..n], false));
                }
                shown.push_str(&ts.delta(&tok, &ids, true));
                (shown, ts.called())
            };
            let (shown, called) = stream(&tools);
            assert_eq!((shown.trim_end(), called), ("Let me compute.", true), "{reply:?}");
            let calls = TextStream::new(fmt, false, &tok).tool_calls(fmt, &tok, &ids, &tools).unwrap();
            assert_eq!(calls, vec![call.clone()], "{reply:?}");
            if fmt.json_calls() {
                // (Without them, as the CLI and the browser build read it before.)
                assert_eq!(stream(&[]), (reply.clone(), false));
            }
        }
    }

    /// Ripple's marks in plain text: a call the model writes inside its reasoning is
    /// reasoning, and no call is read from it; one after the reasoning is a call.
    #[test]
    fn ripple_calls_in_reasoning_are_reasoning() {
        use crate::chat::ChatFormat;
        // One token per byte.
        let chars = crate::kimi::byte_chars();
        let normal: Vec<(String, u32)> = chars.iter().enumerate().map(|(b, c)| (c.to_string(), b as u32)).collect();
        let tok = crate::tokenizer::from_value(&crate::kimi::bpe_json(&normal, &[])).unwrap();
        let fmt = crate::chat::RippleChat;
        let call = |tz: &str| {
            let mut args = serde_json::Map::new();
            args.insert("tz".into(), tz.into());
            crate::tools::ToolCall::new("get_time", args)
        };
        for real in [false, true] {
            let tail = if real {
                fmt.assistant_text("", &[call("UTC")])
            } else {
                String::new()
            };
            let reply = format!(
                "<think>\nMaybe {} no\n</think>\nSure.{tail}",
                fmt.assistant_text("", &[call("Mars")])
            );
            let ids = tok.encode(reply.as_str(), false).unwrap().get_ids().to_vec();
            let raw = TextStream::new(&fmt, true, &tok).without_reasoning(&tok, &ids).unwrap();
            let want = if real { vec![call("UTC")] } else { Vec::new() };
            assert_eq!(fmt.parse_tool_calls(&raw), want, "{real}: {raw:?}");
        }
    }

    /// The time [`TextStream::delta`] takes along a reply of 1k, 4k and 16k tokens (the text of
    /// `src/engine.rs`) with the `tokenizer.json` at `$OXINFER_TOKENIZER_JSON`:
    /// `cargo test --release --lib text_stream_timing -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn text_stream_timing() {
        let path = std::env::var("OXINFER_TOKENIZER_JSON").expect("OXINFER_TOKENIZER_JSON");
        let tok = Tokenizer::from_file(&path).unwrap();
        let src = include_str!("engine.rs");
        let all = tok.encode(src, false).unwrap().get_ids().to_vec();
        for n in [1024usize, 4096, 16384].into_iter().filter(|&n| n <= all.len()) {
            let ids = &all[..n];
            let t0 = Instant::now();
            let mut ts = TextStream::new(&crate::chat::GemmaChat, false, &tok);
            let mut text = String::new();
            for k in 1..=n {
                ts.on_token(ids[k - 1]);
                text.push_str(&ts.delta(&tok, &ids[..k], false));
            }
            text.push_str(&ts.delta(&tok, ids, true));
            let secs = t0.elapsed().as_secs_f64();
            assert_eq!(text, tok.decode(ids, true).unwrap());
            eprintln!("{n} tokens: {:.1} ms, {:.1} us a token", secs * 1e3, secs * 1e6 / n as f64);
        }
    }
}
