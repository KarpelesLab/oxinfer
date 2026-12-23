//! The MTP layer of GLM-5.3 / GLM-5.4 (`layers.{num_hidden_layers}`), as vLLM runs it
//! (`DeepseekV32MultiTokenPredictorLayer`; GLM-5.4's `GlmLoopMTP`): for position `i`, from the
//! model's final-normed hidden state `h_i` and the embedding of the token at `i + 1` (zero at
//! position 0),
//!
//! ```text
//! x   = eh_proj([enorm(embed(x_{i+1})), hnorm(h_i)])
//! x   = decoder_layer(x, position i)      // MLA with its own indexer and cache, MoE
//! out = shared_head.norm(x)               // the next draft step's hidden state
//! logits = lm_head(out)                   // the model's
//! ```
//!
//! The layer keeps its own latent cache over every position the model ran (each needs the
//! token after it), filled by the model's passes while the layer is loaded. A draft of `k`
//! tokens runs it `k` times from the last position; draft steps after the first reuse the first
//! one's top-k choice (the checkpoints' `index_share_for_mtp_iteration`), plus the drafted
//! positions. transformers does not run the layer; `tools/glm_loop_tiny.py --mtp` writes it
//! from its modules as vLLM does.

use super::*;

/// The MTP layer's weights (the embeddings and the LM head are the model's).
pub(crate) struct MtpLayer<'a> {
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh: Lin<'a>, // [H, 2H]
    pub(super) layer: Layer<'a>,
    norm: Vec<f32>,
}

/// The layer's state in a session at position `pos`: its cache of rows `0..pos - 1` and the
/// model's final-normed hidden state of every position (the input of the row after it).
#[derive(Clone, Default)]
pub(crate) struct MtpState {
    pub(super) st: MlaState,
    pub(super) rows: usize,
    pub(super) hid: Vec<f32>,
    /// The widths of a hidden state, a latent, a rotary key and an indexer key.
    w: [usize; 4],
}

impl MtpState {
    pub(super) fn new(c: &Glm5Config) -> Self {
        Self {
            w: [c.hidden_size, c.kv_lora_rank, c.qk_rope_head_dim, c.index_head_dim],
            ..Default::default()
        }
    }

    /// Back to session position `pos`: rows `0..pos - 1` of the cache and `pos` hidden states.
    pub(super) fn cut_to(&mut self, pos: usize) {
        let [h, lat, dr, d] = self.w;
        let rows = pos.saturating_sub(1);
        if rows < self.rows {
            self.st.lat.truncate(rows * lat);
            self.st.rot.truncate(rows * dr);
            self.st.keys.truncate(rows * d);
            self.rows = rows;
        }
        self.hid.truncate(pos * h);
    }
}

impl<'a> Glm5Model<'a> {
    /// Whether `files` hold an MTP layer for this config.
    pub fn has_mtp_weights(files: &ModelFiles, cfg: &Glm5Config) -> bool {
        cfg.mtp_layers > 0 && prefix_of(files).is_ok_and(|p| files.has(&format!("{p}layers.{}.eh_proj.weight", cfg.num_hidden_layers)))
    }

    /// Loads the MTP layer (the first one, `layers.{num_hidden_layers}`); sessions made after
    /// this keep its cache.
    pub fn load_mtp(&mut self, files: &'a ModelFiles) -> Result<()> {
        if !matches!(self.part, Part::Whole) {
            bail!("MTP: not with a model split across two machines");
        }
        if !Self::has_mtp_weights(files, &self.cfg) {
            bail!("the checkpoint has no MTP layer (layers.{}.eh_proj)", self.cfg.num_hidden_layers);
        }
        let n = self.cfg.num_hidden_layers;
        // The layer as one more of the model's: MLA (with an indexer when it has one), MoE.
        let mut cfg = self.cfg.clone();
        cfg.kda.truncate(n);
        cfg.sparse.truncate(n);
        cfg.indexer_full.truncate(n);
        cfg.kda.push(false);
        cfg.sparse.push(cfg.n_routed_experts > 0);
        cfg.indexer_full.push(true);
        let prefix = prefix_of(files)?;
        let pool = self.lazy.clone().or_else(lazy::LazyPool::new);
        let ld = Loader {
            files,
            cfg: &cfg,
            quant: self.quant,
            prefix,
            lazy: pool.as_ref(),
        };
        let h = cfg.hidden_size;
        let p = format!("{prefix}layers.{n}.");
        let layer = ld.layer(n).context("the MTP layer")?;
        if !matches!(&layer.attn, Attn::Mla(a) if a.indexer.is_some()) {
            bail!("the MTP layer has no indexer of its own");
        }
        self.mtp = Some(MtpLayer {
            enorm: ld.getf(&format!("{p}enorm.weight"), h)?,
            hnorm: ld.getf(&format!("{p}hnorm.weight"), h)?,
            eh: ld.lin(&format!("{p}eh_proj.weight"), h, 2 * h)?,
            norm: ld.getf(&format!("{p}shared_head.norm.weight"), h)?,
            layer,
        });
        if let Some(p) = pool.filter(|p| p.total_bytes() > 0) {
            p.finish();
            self.lazy = Some(p);
        }
        Ok(())
    }

    /// Draft tokens per round the MTP layer offers (0 without it).
    pub fn mtp_depth(&self) -> usize {
        if self.mtp.is_some() { 3 } else { 0 }
    }

    /// Runs `n` rows through the MTP layer from row `ms.rows` (its position): `e` the
    /// embeddings of the next tokens, `hid` the hidden states; returns the normed outputs.
    #[allow(clippy::too_many_arguments)]
    fn mtp_rows(
        &self,
        ms: &mut MtpState,
        spans: &[crate::qwen::VisionSpan],
        e: &[f32],
        hid: &[f32],
        n: usize,
        sel: &mut Selection,
        later: Option<Later>,
    ) -> Vec<f32> {
        let m = self.mtp.as_ref().expect("an MTP layer");
        let c = &self.cfg;
        let h = c.hidden_size;
        let eps = c.rms_norm_eps as f32;
        let start = ms.rows;
        let mut cat = vec![0f32; n * 2 * h];
        for i in 0..n {
            let row = &mut cat[i * 2 * h..(i + 1) * 2 * h];
            // (vLLM zeroes the embedding at position 0.)
            if start + i > 0 {
                rmsnorm_f32w(&e[i * h..(i + 1) * h], &m.enorm, eps, &mut row[..h]);
            }
            rmsnorm_f32w(&hid[i * h..(i + 1) * h], &m.hnorm, eps, &mut row[h..]);
        }
        let mut x = vec![0f32; n * h];
        linear(&m.eh, h, 2 * h, &cat, n, &mut x);
        // (Row `i` at position `i`, MRoPE positions included.)
        let (cos, sin) = self.rope_cs(spans, start, n);
        let mut hn = vec![0f32; n * h];
        rmsnorm_f32w_rows(&x, h, &m.layer.ln_in, eps, &mut hn);
        let mut o = vec![0f32; n * h];
        let Attn::Mla(a) = &m.layer.attn else {
            unreachable!("an MLA layer")
        };
        self.mla_forward(a, &hn, n, start, &mut ms.st, sel, later, (&cos, &sin), &mut o);
        add_inplace(&mut x, &o);
        rmsnorm_f32w_rows(&x, h, &m.layer.ln_post, eps, &mut hn);
        o.fill(0.0);
        match &m.layer.ffn {
            Ffn::Dense(d) => self.mlp_forward(d, &hn, n, &mut o, None),
            Ffn::Moe(d) => self.moe_forward(d, &hn, n, &mut o, None, None),
        }
        add_inplace(&mut x, &o);
        rmsnorm_f32w_rows_inplace(&mut x, h, &m.norm, eps);
        ms.rows += n;
        x
    }

    /// After a pass of `tokens` from `start` with final-normed hidden states `hs`: the MTP
    /// layer's rows the pass completes (the one before it, with its first token, and all but
    /// its last). A session whose layer cache does not reach the pass (a state read back
    /// without it) drops the layer's state: no more drafts.
    pub(super) fn mtp_feed(&self, sess: &mut Glm5Session, tokens: &[u32], hs: &[f32], start: usize) {
        let h = self.cfg.hidden_size;
        let Some(mut ms) = sess.mtp.take() else { return };
        if ms.hid.len() != start * h || ms.rows != start.saturating_sub(1) {
            return;
        }
        let t = tokens.len();
        let first = usize::from(start == 0);
        let n = t - first;
        let mut hid = Vec::with_capacity(n * h);
        if start > 0 {
            hid.extend_from_slice(&ms.hid[(start - 1) * h..]);
        }
        hid.extend_from_slice(&hs[..(t - 1) * h]);
        let mut e = vec![0f32; n * h];
        for (i, &tk) in tokens[first..].iter().enumerate() {
            self.embed_row(tk, &mut e[i * h..(i + 1) * h]);
        }
        if n > 0 {
            self.mtp_rows(&mut ms, &sess.spans, &e, &hid, n, &mut Vec::new(), None);
        }
        ms.hid.extend_from_slice(hs);
        sess.mtp = Some(ms);
    }

    /// Drafts up to `k` tokens after `next` (the token after the session's last position, not
    /// run yet), greedy, each from the layer's output for the one before. Empty without the
    /// layer or at position 0. The session is as before.
    pub fn mtp_draft(&self, sess: &mut Glm5Session, next: u32, k: usize, stop: &[u32]) -> Vec<u32> {
        self.mtp_draft_with(sess, next, k, stop, None)
    }

    /// [`Self::mtp_draft`]'s logits: a row per drafted token.
    pub fn mtp_draft_logits(&self, sess: &mut Glm5Session, next: u32, k: usize) -> Vec<f32> {
        let mut rows = Vec::new();
        self.mtp_draft_with(sess, next, k, &[], Some(&mut rows));
        rows
    }

    fn mtp_draft_with(&self, sess: &mut Glm5Session, next: u32, k: usize, stop: &[u32], mut rows: Option<&mut Vec<f32>>) -> Vec<u32> {
        let h = self.cfg.hidden_size;
        let pos = sess.pos;
        let spans = &sess.spans;
        let Some(ms) = sess.mtp.as_mut() else { return Vec::new() };
        if pos == 0 || self.mtp.is_none() || ms.rows + 1 != pos {
            return Vec::new();
        }
        let keep = ms.rows;
        let mut hid = ms.hid[(pos - 1) * h..pos * h].to_vec();
        let (mut tok, mut e) = (next, vec![0f32; h]);
        let mut first: Selection = Vec::new();
        let mut out = Vec::new();
        for j in 0..k {
            self.embed_row(tok, &mut e);
            hid = if j == 0 {
                let y = self.mtp_rows(ms, spans, &e, &hid, 1, &mut first, None);
                if first.is_empty() {
                    first = vec![None];
                }
                y
            } else {
                // The first step's choice, and the drafted rows after it.
                let p0 = keep as u32;
                let mut sel: Selection = vec![first[0].as_ref().map(|l| l.iter().copied().chain(p0 + 1..=p0 + j as u32).collect())];
                let later = Later { prev: None, window: 0 };
                self.mtp_rows(ms, spans, &e, &hid, 1, &mut sel, Some(later))
            };
            let logits = self.logits(&hid, 1);
            tok = crate::sampler::argmax(&logits);
            if let Some(r) = rows.as_mut() {
                r.extend(logits);
            }
            out.push(tok);
            if stop.contains(&tok) {
                break;
            }
        }
        ms.cut_to(keep + 1);
        out
    }
}

/// Speculative decoding with the MTP layer over a session ([`crate::generate::RoundDecoder`]):
/// each round the layer drafts up to [`Glm5Model::mtp_depth`] tokens after the last committed
/// one, the model verifies them in one pass and the session goes back to the last accepted
/// one; the sampler draws the committed tokens from the model's own logits
/// ([`crate::lookup::accept`]).
pub struct MtpRounds<'a, 'm> {
    model: &'a Glm5Model<'m>,
    pub sess: &'a mut Glm5Session,
    next: Option<u32>,
    stop: Vec<u32>,
    pub stats: crate::qwen_mtp::MtpStats,
}

impl<'a, 'm> MtpRounds<'a, 'm> {
    pub fn new(model: &'a Glm5Model<'m>, sess: &'a mut Glm5Session, stop: &[u32]) -> Self {
        Self {
            model,
            sess,
            next: None,
            stop: stop.to_vec(),
            stats: Default::default(),
        }
    }
}

impl crate::generate::RoundDecoder for MtpRounds<'_, '_> {
    fn push(&mut self, token: u32) {
        assert!(self.next.is_none(), "push follows prefill; step commits its own tokens");
        self.next = Some(token);
    }

    fn step(&mut self, sampler: &mut crate::sampler::Sampler, max_new: usize) -> Vec<u32> {
        let next = self.next.expect("push a first token before step");
        let model = self.model;
        let n = self.sess.pos;
        let t0 = crate::clock::Instant::now();
        let d = model.mtp_draft(self.sess, next, model.mtp_depth().min(max_new.max(1) - 1), &self.stop);
        let draft_secs = t0.elapsed().as_secs_f64();
        let (out, accepted) = if d.is_empty() {
            let _decode = crate::pool::decode_scope();
            let logits = model.forward(self.sess, &[next]);
            (vec![sampler.sample(&logits)], 0)
        } else {
            let mut seq = Vec::with_capacity(d.len() + 1);
            seq.push(next);
            seq.extend_from_slice(&d);
            let hs = model.forward_hidden(self.sess, &seq);
            let logits = model.logits(&hs, seq.len());
            let (out, a) = crate::lookup::accept(sampler, &logits, model.cfg.vocab_size, &d, &self.stop);
            assert!(self.sess.truncate(n + out.len()), "GLM: a session with MTP goes back");
            (out, a)
        };
        self.next = out.last().copied();
        let st = &mut self.stats;
        st.rounds += 1;
        st.drafted += d.len();
        st.accepted += accepted;
        st.emitted += out.len();
        if st.per_round.len() <= accepted {
            st.per_round.resize(accepted + 1, 0);
        }
        st.per_round[accepted] += 1;
        st.draft_secs += draft_secs;
        st.verify_secs += t0.elapsed().as_secs_f64() - draft_secs;
        out
    }

    fn rounds(&self) -> usize {
        self.stats.rounds
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::Flow;

    /// GLM-5.3's own MTP layer (`glm_moe_dsa`, `layers.{n}` with an indexer of its own) on a
    /// tiny random checkpoint (`tools/glm5_tiny.py --mtp` has the reference): greedy decoding
    /// through its rounds of 3 drafts gives the plain greedy tokens, and the session goes back
    /// over rejected drafts as the rounds need.
    #[test]
    fn glm53_mtp_rounds_match_plain_decoding() {
        let dir = crate::testdir::path("glm53-mtp-rounds");
        let cfg = tiny::tiny_checkpoint_with(&dir, false, 4, 48, serde_json::json!({"num_nextn_predict_layers": 1}));
        assert!(cfg.looped.is_none() && cfg.mtp_layers == 1);
        let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
        std::fs::remove_dir_all(&dir).ok();
        assert!(Glm5Model::has_mtp_weights(files, &cfg));
        let mut m = Glm5Model::load(cfg, files, Quant::Bf16).unwrap();
        m.load_mtp(files).unwrap();
        assert_eq!(m.mtp_depth(), 3);
        let v = m.cfg.vocab_size as u32;
        let ids: Vec<u32> = (0..29).map(|i| (i * 7 + 3) % v).collect();
        let h = m.cfg.hidden_size;
        let mut sm = crate::sampler::Sampler::new(0.0, 0, 1.0, 1);
        let mut p = m.new_session();
        let hs = crate::generate::prefill(&m, &mut p, &ids, 8, &[]);
        let lg = m.logits(&hs[hs.len() - h..], 1);
        let plain = crate::generate::decode(&m, &mut p, lg.clone(), &mut sm, &[], 40, &mut |_| Flow::Continue).tokens;
        let mut s = m.new_session();
        let hs = crate::generate::prefill(&m, &mut s, &ids, 8, &[]);
        let lg = m.logits(&hs[hs.len() - h..], 1);
        let mut dec = MtpRounds::new(&m, &mut s, &[]);
        let spec = crate::generate::decode_rounds(&mut dec, &lg, &mut sm, &[], 40, &mut |_| Flow::Continue);
        assert_eq!(spec.tokens, plain);
        let st = dec.stats.clone();
        eprintln!("[{} rounds, {} drafted, {} accepted]", st.rounds, st.drafted, st.accepted);
        assert!(st.drafted > 0);
    }
}
