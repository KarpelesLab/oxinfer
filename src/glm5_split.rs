//! The two sides of a GLM-5.3 model split across two machines ([`crate::split`]): what the front
//! sends after its own layers, and how the worker runs the rest.
//!
//! What layer `k` needs of the layers before it is the residual stream (GLM-5.3-Flash: its
//! `hc_mult` hyper-connection copies of every token, `hc_mult * hidden` floats a row), the
//! position the pass starts at (the indexer's pools and GLM-5.3's rotary tables count from it;
//! each side's session has it, and the pass names it), and, when the first attention layer from
//! `k` on has no indexer of its own (a "shared" layer of GLM-5.3), the choice the last indexer
//! before it made for each query of the pass. Every layer's caches, recurrent states and pools
//! are its own.

use super::{Glm5Config, Glm5Model, Glm5Session, Selection, prefix_of};
use crate::safetensors::ModelFiles;
use crate::split::{Client, Entry, Pass, Reply, Rows};
use anyhow::{Result, bail};
use std::sync::Arc;

/// What of a model a [`Glm5Model`] holds.
pub(crate) enum Part {
    /// All of it.
    Whole,
    /// The embeddings and the first layers: passes end with the residual stream, which the
    /// worker takes from there. `send_sel`: with the indexer's last choice.
    Front { client: Arc<Client>, send_sel: bool },
    /// The last layers, the final norm and the LM head (on the worker): passes start from the
    /// rows the front sends. `take_sel`: and from the indexer's choice it made.
    Tail { take_sel: bool },
}

/// The bytes of a checkpoint's weights, by where they go when the model is cut between two
/// layers.
pub(crate) struct WeightBytes {
    /// The token embeddings (the front's).
    pub embed: u64,
    /// Each layer's tensors.
    pub layers: Vec<u64>,
    /// The LM head (the worker's; the embeddings again when they are tied).
    pub head: u64,
}

/// [`WeightBytes`] of the checkpoint `files` (from its tensor table: nothing is read).
pub(crate) fn weight_bytes(files: &ModelFiles, cfg: &Glm5Config) -> Result<WeightBytes> {
    let prefix = prefix_of(files)?;
    let n = cfg.num_hidden_layers;
    let lp = format!("{prefix}layers.");
    let en = format!("{prefix}embed_tokens.weight");
    let mut b = WeightBytes {
        embed: 0,
        layers: vec![0; n],
        head: 0,
    };
    for name in files.names() {
        let Some(info) = files.info(name) else { continue };
        let bytes = (info.end - info.start) as u64;
        if let Some(rest) = name.strip_prefix(&lp) {
            // (An MTP block stored after the model's layers is not run.)
            if let Some(l) = rest.split_once('.').and_then(|(l, _)| l.parse::<usize>().ok())
                && l < n
            {
                b.layers[l] += bytes;
            }
        } else if *name == en {
            b.embed += bytes;
        } else if name == "lm_head.weight" {
            b.head += bytes;
        }
    }
    if cfg.tie_word_embeddings || !files.has("lm_head.weight") {
        b.head = b.embed;
    }
    Ok(b)
}

/// [`WeightBytes`] in parameters, from the config alone: what each tensor [`weight_bytes`]
/// counts holds (the release's names, as `tiny::tiny_checkpoint_with` writes them). A model
/// that is not on disk (the catalog's, [`crate::advisor::layer_cuts`]) is cut by these, times
/// its bytes per parameter.
// (Read by the cluster's placement alone.)
#[cfg_attr(not(all(feature = "server", not(target_arch = "wasm32"))), allow(dead_code))]
pub(crate) fn weight_params(cfg: &Glm5Config) -> WeightBytes {
    let (h, nh, v, ql, lat) = (
        cfg.hidden_size,
        cfg.num_attention_heads,
        cfg.vocab_size,
        cfg.q_lora_rank,
        cfg.kv_lora_rank,
    );
    let (ne, mi, hc) = (cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.hc_mult);
    let (ni, di, kp) = (cfg.index_n_heads, cfg.index_head_dim, cfg.index_kpool);
    let (dn, dr, vd) = (cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim);
    let mlp = |inter: usize| 3 * inter * h;
    let layer = |l: usize| -> usize {
        let mut p = 2 * h;
        if hc > 1 {
            let mix = (2 + hc) * hc;
            p += 2 * (mix * hc * h + mix + 3);
        }
        if cfg.kda[l] {
            let (kh, kd, kk) = (cfg.kda_heads, cfg.kda_head_dim, cfg.kda_kernel);
            let w = kh * kd;
            p += 3 * (w * h + w * kk) + 2 * (kd * h + w * kd) + w + kh + kh * h + kd + h * w;
        } else {
            p += ql * h + ql + nh * (dn + dr) * ql + (lat + dr) * h + lat + nh * (dn + vd) * lat + h * nh * vd;
            if cfg.indexer_full[l] {
                p += ni * di * ql + di * h + 2 * di + ni * h;
                if kp > 1 {
                    p += kp * di + di * h;
                }
            }
        }
        p + if cfg.sparse[l] {
            ne * mlp(mi) + mlp(mi * cfg.n_shared_experts.max(1)) + ne * h + ne
        } else {
            mlp(cfg.intermediate_size)
        }
    };
    let embed = (v * h) as u64;
    WeightBytes {
        embed,
        layers: (0..cfg.num_hidden_layers).map(|l| layer(l) as u64).collect(),
        // (Tied: the head is the embeddings again, as `weight_bytes` counts it.)
        head: embed,
    }
}

/// The indexer's choice for the `t` queries of a pass, as bytes: per query a `u32` count
/// (`u32::MAX`: every earlier key) and the positions.
fn encode_sel(sel: &Selection, t: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for i in 0..t {
        match sel.get(i).and_then(Option::as_ref) {
            None => out.extend_from_slice(&u32::MAX.to_le_bytes()),
            Some(list) => {
                out.extend_from_slice(&(list.len() as u32).to_le_bytes());
                out.extend(list.iter().flat_map(|p| p.to_le_bytes()));
            }
        }
    }
    out
}

/// [`encode_sel`] back; the positions must be earlier than or at their query's (`pos + i`).
fn decode_sel(bytes: &[u8], t: usize, pos: usize) -> Result<Selection> {
    let mut words = bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c));
    let mut sel = Vec::with_capacity(t);
    for i in 0..t {
        let Some(n) = words.next() else {
            bail!("the indexer's choice ends before query {i} of {t}");
        };
        if n == u32::MAX {
            sel.push(None);
            continue;
        }
        let list: Vec<u32> = words.by_ref().take(n as usize).collect();
        if list.len() != n as usize || list.iter().any(|&p| p as usize > pos + i) {
            bail!("a bad indexer's choice for query {i} of {t}");
        }
        sel.push(Some(list));
    }
    if words.next().is_some() || !bytes.len().is_multiple_of(4) {
        bail!("the indexer's choice is longer than its {t} queries");
    }
    Ok(sel)
}

impl Glm5Model<'_> {
    /// This is the first layers of a split model.
    pub(crate) fn is_front(&self) -> bool {
        matches!(self.part, Part::Front { .. })
    }

    /// The worker that runs the rest of this model, when it is the front of a split one.
    pub fn split_client(&self) -> Option<&Arc<Client>> {
        match &self.part {
            Part::Front { client, .. } => Some(client),
            _ => None,
        }
    }

    /// The layers of the whole model this one holds.
    pub fn layer_range(&self) -> std::ops::Range<usize> {
        self.first..self.first + self.layers.len()
    }

    /// Floats per token of the residual stream between two layers (what crosses a split).
    pub(crate) fn stream_width(&self) -> usize {
        self.cfg.hc_mult * self.cfg.hidden_size
    }

    /// Whether this side's weights are all in memory (a split model reads them behind its
    /// load; true when it does not).
    pub fn warmed(&self) -> bool {
        self.warm.as_ref().is_none_or(|w| w.done())
    }

    /// Reads this side's layers and LM head into memory in the background (the embeddings are
    /// read a row at a time, by the passes): a pass then does not wait for the disk at every
    /// routed expert it meets for the first time. `OXINFER_SPLIT_WARM=0` leaves it to the passes.
    pub(super) fn start_warm(&self) -> Option<crate::stream::Warm> {
        if std::env::var("OXINFER_SPLIT_WARM").is_ok_and(|v| v == "0") {
            return None;
        }
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for l in &self.layers {
            ranges.extend(self.dense_lins(l).iter().flat_map(|w| w.mem_ranges()));
            if let super::Ffn::Moe(m) = &l.ffn {
                ranges.extend(m.experts.ranges().into_iter().flatten());
            }
        }
        if let Some(head) = &self.lm_head {
            ranges.extend(head.mem_ranges());
        }
        let r = self.layer_range();
        let t0 = crate::clock::Instant::now();
        Some(crate::stream::Warm::start(ranges, 4, move |bytes, resident| {
            // (Not for the tiny models of the tests.)
            if bytes >= 1 << 30 {
                eprintln!(
                    "[split: layers {}..{} read, {:.1} GB in {:.0}s{}]",
                    r.start,
                    r.end,
                    bytes as f64 / 1e9,
                    t0.elapsed().as_secs_f64(),
                    resident.map_or(String::new(), |b| format!("; {:.1} GB of them in memory", b as f64 / 1e9))
                );
            }
        }))
    }

    /// A pass of a split model: this side's layers, then the worker's. With neither logits nor
    /// rows wanted, the worker's half is not waited for (its answer is read before the next one
    /// that is).
    pub(crate) fn split_pass(&self, sess: &mut Glm5Session, tokens: &[u32], logits: bool, want: Rows) -> Reply {
        let Part::Front { send_sel, .. } = &self.part else {
            unreachable!("split_pass on a model that is not a front")
        };
        if sess.iv.active() {
            panic!("split: interventions are not supported for a split model");
        }
        let (pos, t) = (sess.pos, tokens.len());
        let mut x = self.embed_rows(tokens);
        let mut sel: Selection = Vec::new();
        self.run_layers(sess, &mut x, t, &mut sel, &[], &mut Vec::new());
        let extra = if *send_sel { encode_sel(&sel, t) } else { Vec::new() };
        // (One entry point; the worker's matmuls round as this side's do by the kernels that go
        // with the pass: a prompt's or not, [`crate::kernels::PassKernels`].)
        let sp = sess.split.as_ref().expect("a front session");
        let r = sp.send_run(pos, t, &x, &[], &extra, Entry::Forward, logits, want).and_then(|()| {
            if !logits && want == Rows::None {
                return Ok(Reply {
                    rows: Vec::new(),
                    logits: Vec::new(),
                });
            }
            sp.recv()
        });
        r.unwrap_or_else(|e| panic!("split: the worker failed at position {pos}: {e:#}"))
    }

    /// The LM head, which the worker holds.
    pub(crate) fn split_logits(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        let Part::Front { client, .. } = &self.part else {
            unreachable!("split_logits on a model that is not a front")
        };
        client
            .logits(&hidden[hidden.len() - t * self.cfg.hidden_size..], t)
            .unwrap_or_else(|e| panic!("split: the worker failed to compute logits: {e:#}"))
    }

    /// The worker's half of a pass: the residual stream the front's layers ended with through
    /// this model's layers, the final collapse and norm. Returns the final hidden states
    /// `pass.want` names and, with `pass.logits`, the logits after the last row. A session
    /// further than the pass's position is cut back to it first.
    pub(crate) fn tail_run(&self, sess: &mut Glm5Session, pass: Pass) -> Result<(Vec<f32>, Vec<f32>)> {
        let Part::Tail { take_sel } = &self.part else {
            bail!("not the last layers of a split model");
        };
        let (h, w) = (self.cfg.hidden_size, self.stream_width());
        let Pass { pos, t, mut rows, .. } = pass;
        if t == 0 || rows.len() != t * w {
            bail!("a pass of {t} tokens with {} floats ({w} per token)", rows.len());
        }
        if sess.pos < pos {
            bail!(
                "a pass from position {pos}: the worker's session is at {} (was the worker restarted?)",
                sess.pos
            );
        }
        if sess.pos > pos {
            sess.cut_to(pos)?;
        }
        let mut sel = if *take_sel { decode_sel(pass.extra, t, pos)? } else { Vec::new() };
        self.run_layers(sess, &mut rows, t, &mut sel, &[], &mut Vec::new());
        let hs = self.collapse(&rows, t);
        let l = if pass.logits {
            self.logits(&hs[(t - 1) * h..], 1)
        } else {
            Vec::new()
        };
        let rows = match pass.want {
            Rows::None => Vec::new(),
            Rows::Last => hs[hs.len() - h..].to_vec(),
            Rows::All => hs,
        };
        Ok((rows, l))
    }
}

impl crate::split::Tail for Glm5Model<'static> {
    type Sess = Glm5Session;
    fn new_session(&self) -> Glm5Session {
        Glm5Model::new_session(self)
    }
    fn position(&self, sess: &Glm5Session) -> usize {
        sess.pos
    }
    fn checkpoint(&self, sess: &mut Glm5Session, max: usize) {
        sess.checkpoint(max)
    }
    fn head(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        self.logits(hidden, t)
    }
    fn run(&self, sess: &mut Glm5Session, pass: Pass) -> Result<(Vec<f32>, Vec<f32>)> {
        self.tail_run(sess, pass)
    }
}
