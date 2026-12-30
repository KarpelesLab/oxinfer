//! Multi-token prediction ("NextN") speculative decoding for Qwen3.5 / Qwen3.8.
//!
//! The checkpoints carry one extra decoder layer under `mtp.*`. For main-model position `i` it
//! takes the main model's final-normed hidden state `h_i` and the embedding of the *next* token
//! `x_{i+1}`, and predicts `x_{i+2}`:
//!
//! ```text
//! x   = fc([rmsnorm_emb(embed(x_{i+1})), rmsnorm_hidden(h_i)])     // fc: [H, 2H]
//! x   = decoder_layer(x, position i)                              // gated full attention + MLP
//! out = rmsnorm(x)                                                // also the next step's "hidden"
//! logits = lm_head(out)                                           // shared with the main model
//! ```
//!
//! (vLLM `qwen3_5_mtp.py` / `qwen3_next_mtp.py` and its EAGLE-style proposer: embedding first in
//! the concat, positions are those of the hidden state, the layer keeps its own KV cache over
//! every position, and further draft steps feed the layer its own output with the draft token.)
//!
//! Verification runs the main model over `[next, d1..dk]`; the Gated DeltaNet states are
//! recorded per token during that forward (`QwenModel::forward_hidden_rec`) so a partial
//! acceptance restores them exactly instead of re-running the accepted tokens. The MTP cache
//! drops the entries computed from draft hidden states, and the accepted rows (now with the main
//! model's hidden states) are run through the layer at the start of the next round, which also
//! yields its first draft.
//!
//! A trimmed draft head (FastMTP-style `[V_draft, H]` with a draft -> target id map) can replace
//! the shared LM head, and the layer weights may come from a separate file.

use crate::config::QwenConfig;
use crate::kernels::*;
use crate::model::{LayerCache, Lin, Quant, Table, linear};
use crate::qwen::{Attn, Ffn, Loader, QwenModel, QwenSession};
use crate::safetensors::ModelFiles;
use crate::sampler::{Dist, Sampler};
use anyhow::{Context, Result, bail};

/// A trimmed output head for drafting: logits over `d2t.len()` tokens, draft index `i` standing
/// for target token `d2t[i]`.
pub struct DraftHead<'a> {
    head: Lin<'a>, // [V_draft, H]
    d2t: Vec<u32>,
}

impl<'a> DraftHead<'a> {
    /// `head` is `[d2t.len(), hidden]`; every `d2t` entry must be a target token id.
    pub fn new(head: Lin<'a>, d2t: Vec<u32>, vocab_size: usize) -> Result<Self> {
        if d2t.is_empty() {
            bail!("empty draft vocabulary");
        }
        if let Some(&bad) = d2t.iter().find(|&&t| t as usize >= vocab_size) {
            bail!("draft token map entry {bad} is outside the target vocabulary ({vocab_size})");
        }
        Ok(Self { head, d2t })
    }

    /// Loads `name` (`[d2t.len(), hidden]`, any precision `load_lin` takes) from `files`.
    pub fn load(files: &'a ModelFiles, name: &str, d2t: Vec<u32>, cfg: &QwenConfig, quant: Quant) -> Result<Self> {
        let quant = Quant::stored(files).unwrap_or(quant);
        let head = crate::model::load_lin(files, name, d2t.len(), cfg.hidden_size, quant)?;
        Self::new(head, d2t, cfg.vocab_size)
    }

    pub fn vocab(&self) -> usize {
        self.d2t.len()
    }
}

/// The MTP layer (weights only; the embeddings and LM head are the main model's).
pub struct QwenMtp<'a> {
    fc: Lin<'a>, // [H, 2H]
    norm_emb: Vec<f32>,
    norm_hidden: Vec<f32>,
    attn: Attn<'a>,
    ffn: Ffn<'a>,
    ln_in: Vec<f32>,
    ln_post: Vec<f32>,
    norm: Vec<f32>,
    head: Option<DraftHead<'a>>,
    /// The sidecar's own token embedding (FastMTP), used instead of the main model's.
    embed: Option<Table<'a>>,
    hidden: usize,
    /// Weight streaming: unit 0 is the layer, unit 1 the trimmed draft head.
    stream: Option<crate::stream::StreamHook>,
    /// Qwen4-Exp (hyper-connections, QSA; see `crate::qwen4exp::MtpExp`).
    exp: Option<crate::qwen4exp::MtpExp<'a>>,
    /// The layer and the shared LM head as a one-token device plan ([`QwenMtp::gpu_row`]),
    /// compiled on first use.
    gpu_plans: crate::gpu::decode::PlanCache,
}

/// The MTP layer's own KV cache: one entry per main-model position whose successor is known.
pub struct MtpSession {
    kv: LayerCache,
    /// Qwen4-Exp: the layer's indexer keys.
    idx: Option<crate::qwen4exp::IdxCache>,
    ratio: usize,
    /// The main session's vision spans (M-RoPE positions), copied after each main prefill.
    pub(crate) spans: Vec<crate::qwen::VisionSpan>,
    /// The device copy of the cache for [`QwenMtp::gpu_row`].
    gpu: crate::gpu::decode::Slot,
}

impl MtpSession {
    pub fn len(&self) -> usize {
        self.kv.len
    }
    pub fn is_empty(&self) -> bool {
        self.kv.len == 0
    }
    pub fn truncate(&mut self, len: usize) {
        self.kv.truncate(len);
        if let Some(c) = &mut self.idx {
            c.truncate_to(len, self.ratio);
        }
        self.spans.retain(|s| s.start < len);
    }
}

/// Where the MTP tensors live in a checkpoint (`mtp.` in Qwen3.5 checkpoints), if anywhere.
pub fn mtp_prefix(files: &ModelFiles) -> Option<&'static str> {
    let has = |n: &str| files.has(n) || files.has(&format!("{n}.q8")) || files.has(&format!("{n}.q4"));
    ["mtp.", "model.mtp."]
        .into_iter()
        .find(|p| has(&format!("{p}fc.weight")) || has(&format!("{p}fc_embedding.weight")))
}

impl<'a> QwenMtp<'a> {
    /// Loads the MTP layer for `cfg` from `files` (the main checkpoint, or a sidecar presenting
    /// the same HF tensor names). `quant` applies to bf16 weights; pre-quantized ones load as is.
    pub fn load(cfg: &QwenConfig, files: &'a ModelFiles, quant: Quant) -> Result<Self> {
        if cfg.mtp_num_hidden_layers > 1 {
            bail!("{} MTP layers: only one is supported", cfg.mtp_num_hidden_layers);
        }
        let Some(p) = mtp_prefix(files) else {
            bail!("no MTP weights (mtp.fc.weight) in this checkpoint");
        };
        let quant = Quant::stored(files).unwrap_or(quant);
        let ld = Loader { files, cfg, quant };
        let h = cfg.hidden_size;
        let lp = format!("{p}layers.0.");
        if cfg.is_exp() {
            // Qwen4-Exp: hyper-connections in place of the norms, a QSA indexer, its own mixer.
            let split = !ld.has(&format!("{p}fc.weight"));
            return Ok(Self {
                fc: if split {
                    ld.lin(&format!("{p}fc_embedding.weight"), h, h)?
                } else {
                    ld.lin(&format!("{p}fc.weight"), h, 2 * h)?
                },
                norm_emb: ld.norm(&format!("{p}pre_fc_norm_embedding.weight"), h)?,
                norm_hidden: ld.norm(&format!("{p}pre_fc_norm_hidden.weight"), cfg.hc_count * h)?,
                attn: ld.attn(&format!("{lp}self_attn."))?,
                ffn: ld.ffn(&format!("{lp}mlp."))?,
                ln_in: Vec::new(),
                ln_post: Vec::new(),
                norm: Vec::new(),
                head: None,
                embed: None,
                hidden: h,
                stream: None,
                exp: Some(crate::qwen4exp::MtpExp::load(&ld, p, split)?),
                gpu_plans: Default::default(),
            });
        }
        Ok(Self {
            fc: ld.lin(&format!("{p}fc.weight"), h, 2 * h)?,
            norm_emb: ld.norm(&format!("{p}pre_fc_norm_embedding.weight"), h)?,
            norm_hidden: ld.norm(&format!("{p}pre_fc_norm_hidden.weight"), h)?,
            attn: ld.attn(&format!("{lp}self_attn."))?,
            ffn: ld.ffn(&format!("{lp}mlp."))?,
            ln_in: ld.norm(&format!("{lp}input_layernorm.weight"), h)?,
            ln_post: ld.norm(&format!("{lp}post_attention_layernorm.weight"), h)?,
            norm: ld.norm(&format!("{p}norm.weight"), h)?,
            head: None,
            embed: None,
            hidden: h,
            stream: None,
            exp: None,
            gpu_plans: Default::default(),
        })
    }

    /// Attaches the MTP layer's modules of a LoRA adapter (`mtp.fc`, `mtp.layers.0.*`: GGUF
    /// adapters' `blk.N.nextn.eh_proj` and the layer's tensors past the main layers; PEFT keys
    /// `mtp.*`). Errors when one matches nothing (Qwen4-Exp's MTP layer takes none).
    pub fn attach_lora(&mut self, cfg: &QwenConfig, ad: &mut crate::lora::LoraAdapter) -> Result<usize> {
        if self.exp.is_some() {
            ad.finish()?;
            return Ok(0);
        }
        let h = self.hidden;
        let (nh, nkv, hd) = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let qw = if cfg.attn_output_gate { 2 * nh * hd } else { nh * hd };
        ad.attach(&mut self.fc, "mtp.fc", h, 2 * h, None, None)?;
        crate::qwen::lora_attn(
            ad,
            &mut self.attn,
            "mtp.layers.0.self_attn.",
            [qw, nh * hd, nkv * hd, h],
            [&None, &None],
        )?;
        crate::qwen::lora_ffn(ad, &mut self.ffn, "mtp.layers.0.mlp.", h)?;
        ad.finish()
    }

    /// The weights of each streaming unit: the layer (with `fc`), then the trimmed draft head.
    fn unit_lins(&self) -> Vec<(&'static str, Vec<&Lin<'a>>)> {
        let mut lins = vec![&self.fc];
        lins.extend(self.attn.lins());
        lins.extend(self.ffn.lins());
        if let Some(e) = &self.exp {
            lins.extend(e.lins());
        }
        let mut v = vec![("mtp", lins)];
        if let Some(d) = &self.head {
            v.push(("draft_head", vec![&d.head]));
        }
        v
    }

    /// The streaming units in execution order (see `crate::stream`): the layer (with `fc`), then
    /// the trimmed draft head if there is one (drafts otherwise use the main model's LM head).
    /// `draft_tokens` is how many times a round runs them (their residency priority).
    pub fn stream_units(&self, draft_tokens: usize) -> Vec<crate::stream::UnitSpec> {
        let uses = draft_tokens.max(1) as f64 + 0.5;
        let mut lins = vec![&self.fc];
        lins.extend(self.attn.lins());
        lins.extend(self.ffn.dense_lins());
        if let Some(e) = &self.exp {
            lins.extend(e.lins());
        }
        // The routed experts of a MoE MTP layer are read on demand.
        let mut v = vec![crate::stream::UnitSpec {
            name: "mtp".into(),
            ranges: lins.iter().flat_map(|l| l.mem_ranges()).collect(),
            uses,
            parts: self.ffn.expert_ranges(),
        }];
        if let Some(d) = &self.head {
            v.push(crate::stream::UnitSpec {
                name: "draft_head".into(),
                ranges: d.head.mem_ranges(),
                uses,
                parts: Vec::new(),
            });
        }
        v
    }

    /// See `QwenModel::mark_streamed`.
    pub fn mark_streamed(&self, streamed: &[bool]) {
        for ((_, lins), &s) in self.unit_lins().iter().zip(streamed) {
            for l in lins {
                l.set_transient_device(s);
            }
        }
        for l in self.ffn.expert_lins().into_iter().flatten() {
            l.set_transient_device(true);
        }
    }

    /// Brackets the layer and the draft head with `hook`'s units (None stops streaming).
    pub fn set_stream(&mut self, hook: Option<crate::stream::StreamHook>) {
        self.stream = hook;
    }

    /// Takes what a draft sidecar adds besides the MTP layer (a FastMTP GGUF): its own token
    /// embedding, and a trimmed output head `lm_head.weight` `[n, H]` with `mtp.d2t` mapping its
    /// rows to target token ids. Returns whether a trimmed head was found.
    pub fn attach_sidecar(&mut self, cfg: &QwenConfig, files: &'a ModelFiles, quant: Quant) -> Result<bool> {
        if files.has("model.embed_tokens.weight") {
            self.embed = Some(Table::load(
                files,
                "model.embed_tokens.weight",
                cfg.vocab_size,
                cfg.hidden_size,
                quant,
            )?);
        }
        if !files.has("mtp.d2t") {
            return Ok(false);
        }
        let d2t: Vec<u32> = files
            .bytes("mtp.d2t")?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c) as u32)
            .collect();
        self.head = Some(DraftHead::load(files, "lm_head.weight", d2t, cfg, quant)?);
        Ok(true)
    }

    /// Drafts over a trimmed head instead of the main model's LM head (`None` restores it).
    pub fn set_draft_head(&mut self, head: Option<DraftHead<'a>>) {
        self.head = head;
    }

    pub fn draft_head(&self) -> Option<&DraftHead<'a>> {
        self.head.as_ref()
    }

    pub fn new_session(&self, cfg: &QwenConfig) -> MtpSession {
        MtpSession {
            kv: LayerCache::new(cfg.num_key_value_heads, cfg.head_dim),
            idx: self.exp.as_ref().map(|_| crate::qwen4exp::new_idx_cache(cfg)),
            ratio: cfg.indexer_compress_ratio,
            spans: Vec::new(),
            gpu: Default::default(),
        }
    }

    /// The layer and the shared LM head as one token's device graph: the input row is the
    /// token's embedding then the hidden state (`2H`), the output the normed state and its
    /// logits (Qwen4-Exp: `crate::qwen4exp`'s graph, over the residual streams). None where the
    /// plan cannot run what [`Self::forward`] and [`Self::draft_distribution`] do (a trimmed
    /// head, streamed or folded weights, MoE MTP layers but Qwen4-Exp's, attention biases).
    /// Runtime LoRA updates (of the layer's modules or the shared head) run as side paths of
    /// their matvecs.
    fn gpu_graph<'s>(&'s self, model: &'s QwenModel) -> Option<crate::gpu::decode::Graph<'s>> {
        use crate::gpu::decode::{Graph, LinMode, Op, pairable};
        if self.head.is_some() || self.stream.is_some() || model.stream.is_some() {
            return None;
        }
        if let Some(e) = &self.exp {
            return model.exp_mtp_gpu_graph(e, &self.fc, &self.norm_emb, &self.norm_hidden, &self.attn, &self.ffn);
        }
        let cfg = &model.cfg;
        cfg.granite_scales().is_none().then_some(())?;
        let at = &self.attn;
        if at.bias.is_some() || at.indexer.is_some() || at.head_gate.is_some() || at.window.is_some() || cfg.qk_norm_full() {
            return None;
        }
        let Ffn::Dense(m) = &self.ffn else { return None };
        if m.act != crate::moe::Act::Silu {
            return None;
        }
        let h = self.hidden;
        let eps = cfg.rms_norm_eps as f32;
        let (nh, nkv, hd) = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let gated = cfg.attn_output_gate;
        let qw = if gated { 2 * nh * hd } else { nh * hd };
        let vocab = cfg.vocab_size;
        let dev = |l: &'s Lin, n_out: usize, n_in: usize| -> Option<&'s crate::gpu::DeviceWeight> {
            if l.is_transient() || l.fold.is_some() {
                return None;
            }
            l.device_weight(n_out, n_in)
        };
        // The linear op, then its runtime LoRA updates (`Graph::lora_ops`) if it has any.
        let put = |g: &mut Graph<'s>, l: &'s Lin, n_out: usize, n_in: usize, x, y, mode| -> Option<()> {
            g.ops.push(Op::Linear {
                w: l.as_ref(),
                dev: dev(l, n_out, n_in)?,
                w2: None,
                n_out,
                n_in,
                x,
                y,
                mode,
            });
            if let Some((down, up)) = g.lora_ops(l, x, y, None)? {
                g.ops.push(down);
                g.ops.push(up);
            }
            Some(())
        };
        let mut g = Graph::new();
        let inp = g.buf(2 * h);
        let cat = g.buf(2 * h);
        let x = g.buf(h);
        let hn = g.buf(h);
        let qkv = g.buf(qw + 2 * nkv * hd);
        let qo = g.buf(nh * hd);
        let att = g.buf(nh * hd);
        let act = g.buf(m.inter);
        let act2 = g.buf(m.inter);
        let hidden = g.buf(h);
        let logits = g.buf(vocab);
        g.input = inp;
        g.n_input = 2 * h;
        g.hidden = hidden;
        g.n_hidden = h;
        g.rope_halves = vec![model.inv_freq.len()];
        g.kv.push((nkv, hd));
        g.ops.push(Op::norm(inp, cat, &self.norm_emb, h, eps));
        g.ops.push(Op::norm(inp.at(h), cat.at(h), &self.norm_hidden, h, eps));
        put(&mut g, &self.fc, h, 2 * h, cat, x, LinMode::Store)?;
        g.ops.push(Op::norm(x, hn, &self.ln_in, h, eps));
        put(&mut g, &at.q, qw, h, hn, qkv, LinMode::Store)?;
        put(&mut g, &at.k, nkv * hd, h, hn, qkv.at(qw), LinMode::Store)?;
        put(&mut g, &at.v, nkv * hd, h, hn, qkv.at(qw + nkv * hd), LinMode::Store)?;
        g.ops.push(Op::QkRope {
            qkv,
            q_out: qo,
            kv: 0,
            nh,
            nkv,
            hd,
            half_rot: model.inv_freq.len(),
            q_stride: if gated { 2 * hd } else { hd },
            k_off: qw,
            v_off: qw + nkv * hd,
            interleaved: cfg.rope_interleaved,
            q_norm: at.q_norm.as_deref(),
            k_norm: at.k_norm.as_deref(),
            eps,
            rope: 0,
            v_norm: false,
            v_from_k: false,
        });
        g.ops.push(Op::Attend {
            q: qo,
            out: att,
            kv: 0,
            nh,
            nkv,
            hd,
            scale: cfg.attn_scale(),
            window: None,
            gate: gated.then_some((qkv.at(hd), 2 * hd)),
            block: None,
        });
        put(&mut g, &at.o, h, nh * hd, att, x, LinMode::Add)?;
        g.ops.push(Op::norm(x, hn, &self.ln_post, h, eps));
        if pairable(&m.gate.as_ref(), &m.up.as_ref()) && !m.gate.has_lora() && !m.up.has_lora() {
            g.ops.push(Op::Linear {
                w: m.gate.as_ref(),
                dev: dev(&m.gate, m.inter, h)?,
                w2: Some((m.up.as_ref(), dev(&m.up, m.inter, h)?)),
                n_out: m.inter,
                n_in: h,
                x: hn,
                y: act,
                mode: LinMode::SiluPair,
            });
        } else {
            put(&mut g, &m.gate, m.inter, h, hn, act2, LinMode::Store)?;
            put(&mut g, &m.up, m.inter, h, hn, act, LinMode::Store)?;
            g.ops.push(Op::Glu {
                g: act2,
                u: act,
                out: act,
                n: m.inter,
                gelu: false,
            });
        }
        put(&mut g, &m.down, h, m.inter, act, x, LinMode::Add)?;
        g.ops.push(Op::norm(x, hidden, &self.norm, h, eps));
        g.head_from = g.ops.len();
        put(&mut g, &model.lm_head, vocab, h, hidden, logits, LinMode::Store)?;
        g.logits = Some((logits, vocab));
        Some(g)
    }

    /// Whether the model's decode plans have room on the device ([`crate::gpu::decode::PlanRoom`]).
    pub(crate) fn plan_room(&self) -> std::sync::Arc<crate::gpu::decode::PlanRoom> {
        self.gpu_plans.room()
    }

    /// The device plan of [`Self::gpu_graph`] where drafts run on the device
    /// ([`crate::gpu::mtp_on_device`]; None: the layer runs on the host path).
    fn gpu_plan(&self, model: &QwenModel) -> Option<std::sync::Arc<dyn crate::gpu::decode::DecodePlan>> {
        if !crate::gpu::mtp_on_device() {
            return None;
        }
        // The draft runs where the main model's decode steps run.
        model.gpu_plan()?;
        self.gpu_plans.get(0, || {
            let be = crate::gpu::active()?;
            let p = self.gpu_graph(model).and_then(|g| be.decode_plan(&g));
            if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                eprintln!("[MTP device plan: {}]", if p.is_some() { "built" } else { "none" });
            }
            p
        })
    }

    /// The layer as a multi-token device plan of [`MTP_PLAN_ROWS`] rows (Qwen4-Exp only), for
    /// [`Self::gpu_rows`].
    fn gpu_multi_plan(&self, model: &QwenModel) -> Option<std::sync::Arc<dyn crate::gpu::decode::DecodePlan>> {
        if self.exp.is_none() || std::env::var("OXINFER_MTP_MULTI_ROWS").is_ok_and(|v| v == "0") {
            return None;
        }
        self.gpu_plan(model)?;
        self.gpu_plans.get(1, || {
            let be = crate::gpu::active()?;
            self.gpu_graph(model).and_then(|g| be.decode_plan_multi(&g, MTP_PLAN_ROWS))
        })
    }

    /// Rows through the layer in one device step (at most [`MTP_PLAN_ROWS`]; Qwen4-Exp's layer):
    /// as many [`Self::gpu_row`]s without logits, the outputs `[n, W]`. None (nothing changed)
    /// without a plan.
    pub(crate) fn gpu_rows(&self, model: &QwenModel, sess: &mut MtpSession, hids: &[f32], toks: &[u32]) -> Option<Vec<f32>> {
        let (n, pos) = (toks.len(), sess.kv.len);
        let e = self.exp.as_ref()?;
        if !(2..=MTP_PLAN_ROWS).contains(&n) || pos + n > crate::qwen4exp::QSA_GPU_MAX_POS {
            return None;
        }
        let plan = self.gpu_multi_plan(model)?;
        let (h, w) = (self.hidden, hids.len() / n);
        let mut x = vec![0f32; n * (h + w)];
        for (j, (&tok, hid)) in toks.iter().zip(hids.chunks_exact(w)).enumerate() {
            let row = &mut x[j * (h + w)..(j + 1) * (h + w)];
            self.embed.as_ref().unwrap_or(&model.embed).row(tok as usize, &mut row[..h]);
            row[h..].copy_from_slice(hid);
        }
        let cs = {
            let MtpSession { idx, spans, .. } = sess;
            model.exp_mtp_pool(e, idx.as_mut()?, spans, pos, false);
            model.exp_mtp_rope_rows(spans, pos, n)
        };
        // The CPU path's rows from the same cache ([`set_device_check`]).
        let reference = DEVICE_CHECK.load(std::sync::atomic::Ordering::Relaxed).then(|| {
            crate::gpu::on_cpu(|| {
                let mut s = MtpSession {
                    kv: sess.kv.clone(),
                    idx: sess.idx.clone(),
                    ratio: sess.ratio,
                    spans: sess.spans.clone(),
                    gpu: Default::default(),
                };
                self.forward(model, &mut s, hids, toks)
            })
        });
        let mut hidden = vec![0f32; n * w];
        let ok = {
            let MtpSession { kv, idx, gpu, .. } = sess;
            let mut caches: Vec<&mut LayerCache> = vec![kv];
            caches.extend(idx.as_mut().map(|c| c.kv_mut()));
            plan.step(
                gpu,
                crate::gpu::decode::Step {
                    pos,
                    t: n,
                    rope_cs: &cs,
                    x: &x,
                    x2: &[],
                    kv: &mut caches,
                    states: &mut [],
                    hidden: &mut hidden,
                    logits: None,
                    params: None,
                    capture: None,
                    scratch: false,
                    states_kept: false,
                },
            )
        };
        if !ok {
            return None;
        }
        let MtpSession { idx, spans, .. } = sess;
        model.exp_mtp_repool(e, idx.as_mut()?, spans, pos, n);
        if let Some(out) = reference {
            let scale = out
                .iter()
                .filter(|v| v.is_finite())
                .fold(0f32, |m, v| m.max(v.abs()))
                .max(f32::MIN_POSITIVE);
            let d = out
                .iter()
                .zip(&hidden)
                .filter(|(x, y)| x.is_finite() && y.is_finite())
                .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            let mut wst = DEVICE_WORST.lock().unwrap_or_else(|p| p.into_inner());
            *wst = (wst.0 + n, wst.1.max(d / scale));
        }
        Some(hidden)
    }

    /// One row through the layer on the device plan: hidden state `hid` (`H`; Qwen4-Exp: the
    /// residual streams, `hc * H`) with the token after it, at the MTP cache's next position
    /// (appended to it, as [`Self::forward`] does). The output (normed; Qwen4-Exp: the layer's
    /// streams) and, with `want_logits`, the shared head's logits of it (as
    /// [`Self::draft_distribution`] reads them). None (nothing changed) without a plan.
    pub(crate) fn gpu_row(
        &self,
        model: &QwenModel,
        sess: &mut MtpSession,
        hid: &[f32],
        tok: u32,
        want_logits: bool,
    ) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
        let pos = sess.kv.len;
        if self.exp.is_some() && pos + 1 > crate::qwen4exp::QSA_GPU_MAX_POS {
            return None;
        }
        let plan = self.gpu_plan(model)?;
        let h = self.hidden;
        let mut x = vec![0f32; h + hid.len()];
        self.embed.as_ref().unwrap_or(&model.embed).row(tok as usize, &mut x[..h]);
        x[h..].copy_from_slice(hid);
        let cs = match &self.exp {
            Some(e) => {
                let MtpSession { idx, spans, .. } = sess;
                model.exp_mtp_pool(e, idx.as_mut()?, spans, pos, false);
                model.exp_mtp_rope(spans, pos)
            }
            None => {
                let (mut cs, sin) = model.rope_cs(&sess.spans, pos, 1);
                cs.extend_from_slice(&sin);
                cs
            }
        };
        // The CPU path's row from the same cache ([`set_device_check`]).
        let reference = DEVICE_CHECK.load(std::sync::atomic::Ordering::Relaxed).then(|| {
            crate::gpu::on_cpu(|| {
                let mut s = MtpSession {
                    kv: sess.kv.clone(),
                    idx: sess.idx.clone(),
                    ratio: sess.ratio,
                    spans: sess.spans.clone(),
                    gpu: Default::default(),
                };
                let out = self.forward(model, &mut s, hid, &[tok]);
                let lg = match &self.exp {
                    Some(e) => model.logits(&e.mix_out(&model.cfg, &out, 1), 1),
                    None => model.logits(&out, 1),
                };
                (out, lg)
            })
        });
        let mut hidden = vec![0f32; hid.len()];
        let mut logits = want_logits.then(|| crate::kernels::zeros(model.cfg.vocab_size));
        let ok = {
            let MtpSession { kv, idx, gpu, .. } = sess;
            let mut caches: Vec<&mut LayerCache> = vec![kv];
            caches.extend(idx.as_mut().map(|c| c.kv_mut()));
            plan.step(
                gpu,
                crate::gpu::decode::Step {
                    pos,
                    t: 1,
                    rope_cs: &cs,
                    x: &x,
                    x2: &[],
                    kv: &mut caches,
                    states: &mut [],
                    hidden: &mut hidden,
                    logits: logits.as_deref_mut(),
                    params: None,
                    capture: None,
                    scratch: false,
                    states_kept: false,
                },
            )
        };
        if !ok {
            return None;
        }
        if let Some(e) = &self.exp {
            let MtpSession { idx, spans, .. } = sess;
            model.exp_mtp_pool(e, idx.as_mut()?, spans, pos, true);
        }
        if let Some(l) = &mut logits {
            model.suppress(l);
        }
        if let Some((out, lg)) = reference {
            // The largest difference relative to the reference's largest magnitude (finite values).
            let rel = |a: &[f32], b: &[f32]| {
                let fin = |v: &&f32| v.is_finite();
                let scale = a.iter().filter(fin).fold(0f32, |m, v| m.max(v.abs())).max(f32::MIN_POSITIVE);
                a.iter()
                    .zip(b)
                    .filter(|(x, y)| x.is_finite() && y.is_finite())
                    .fold(0f32, |m, (x, y)| m.max((x - y).abs()))
                    / scale
            };
            let mut e = rel(&out, &hidden);
            if let Some(l) = &logits {
                e = e.max(rel(&lg, l));
            }
            let mut w = DEVICE_WORST.lock().unwrap_or_else(|p| p.into_inner());
            *w = (w.0 + 1, w.1.max(e));
        }
        Some((hidden, logits))
    }

    /// Weight bytes one draft step reads (layer plus head; the head is the shared LM head unless
    /// a trimmed one is set).
    pub fn step_bytes(&self, model: &QwenModel) -> usize {
        self.fc.bytes()
            + self.exp.as_ref().map_or(0, |e| e.lins().iter().map(|l| l.bytes()).sum())
            + self.attn.bytes()
            + self.ffn.streamed_bytes()
            + self.head.as_ref().map_or(model.lm_head.bytes(), |d| d.head.bytes())
    }

    /// Runs `t` rows through the layer: row `i` pairs a hidden state (`hidden[i]`, `[t, H]`: the
    /// main model's final-normed state, or a previous MTP output) with the token after it, at
    /// position `sess.len() + i`. Appends to the MTP cache; returns the normed outputs `[t, H]`.
    pub fn forward(&self, model: &QwenModel, sess: &mut MtpSession, hidden: &[f32], tokens: &[u32]) -> Vec<f32> {
        if let Some(e) = &self.exp {
            return self.exp_forward(e, model, sess, hidden, tokens);
        }
        let t = tokens.len();
        let h = self.hidden;
        assert!(t > 0 && hidden.len() == t * h);
        let cfg = &model.cfg;
        let eps = cfg.rms_norm_eps as f32;
        let mut cat = vec![0f32; t * 2 * h];
        let table = self.embed.as_ref().unwrap_or(&model.embed);
        if let Some(s) = self.stream.as_ref().or(model.stream.as_ref()) {
            let rows: Vec<(usize, usize)> = tokens.iter().flat_map(|&tk| table.row_ranges(tk as usize, h)).collect();
            s.need_ranges(&rows);
        }
        let mut e = vec![0f32; h];
        for (i, row) in cat.chunks_mut(2 * h).enumerate() {
            self.embed.as_ref().unwrap_or(&model.embed).row(tokens[i] as usize, &mut e);
            let (re, rh) = row.split_at_mut(h);
            rmsnorm_f32w(&e, &self.norm_emb, eps, re);
            rmsnorm_f32w(&hidden[i * h..(i + 1) * h], &self.norm_hidden, eps, rh);
        }
        let mut x = vec![0f32; t * h];
        let _unit = crate::stream::enter(&self.stream, 0);
        linear(&self.fc, h, 2 * h, &cat, t, &mut x);

        let start = sess.kv.len;
        let (cos, sin) = model.rope_cs(&sess.spans, start, t);
        let mut hn = vec![0f32; t * h];
        let mut y = vec![0f32; t * h];
        rmsnorm_f32w_rows(&x, h, &self.ln_in, eps, &mut hn);
        model.attn_forward_draft(&self.attn, &mut sess.kv, &hn, t, start, &cos, &sin, &mut y);
        add_inplace(&mut x, &y);
        rmsnorm_f32w_rows(&x, h, &self.ln_post, eps, &mut hn);
        let need = |ids: &[usize]| {
            if let Some(s) = &self.stream {
                s.need_parts(0, ids)
            }
        };
        self.ffn
            .forward(&hn, t, h, &mut y, self.stream.as_ref().map(|_| &need as &dyn Fn(&[usize])), None);
        add_inplace(&mut x, &y);
        rmsnorm_f32w_rows(&x, h, &self.norm, eps, &mut hn);
        hn
    }

    /// The Qwen4-Exp layer (see `crate::qwen4exp::MtpExp`): `hidden` holds residual streams
    /// (`[t, hc * H]`: the trunk's before its final mixer, or a previous step's output); returns
    /// the layer's output streams.
    fn exp_forward(
        &self,
        e: &crate::qwen4exp::MtpExp,
        model: &QwenModel,
        sess: &mut MtpSession,
        hidden: &[f32],
        tokens: &[u32],
    ) -> Vec<f32> {
        use crate::qwen4exp::{combine, grouped_norm};
        let cfg = &model.cfg;
        let t = tokens.len();
        let (h, hc) = (self.hidden, cfg.hc_count);
        let w = hc * h;
        assert!(t > 0 && hidden.len() == t * w);
        let eps = cfg.rms_norm_eps as f32;
        let table = self.embed.as_ref().unwrap_or(&model.embed);
        if let Some(s) = self.stream.as_ref().or(model.stream.as_ref()) {
            let rows: Vec<(usize, usize)> = tokens.iter().flat_map(|&tk| table.row_ranges(tk as usize, h)).collect();
            s.need_ranges(&rows);
        }
        let _unit = crate::stream::enter(&self.stream, 0);
        let mut en = vec![0f32; t * h];
        let mut ev = vec![0f32; h];
        for (i, row) in en.chunks_mut(h).enumerate() {
            table.row(tokens[i] as usize, &mut ev);
            rmsnorm_f32w(&ev, &self.norm_emb, eps, row);
        }
        let mut hn = vec![0f32; t * w];
        grouped_norm(hidden, &self.norm_hidden, h, eps, &mut hn);
        // Per stream: fc([enorm(e) ; hnorm_s(h_s)]), rows [t * hc, H] = [t, hc * H].
        let mut x = vec![0f32; t * w];
        match &e.fc_hidden {
            None => {
                let mut cat = vec![0f32; t * hc * 2 * h];
                for (r, row) in cat.chunks_mut(2 * h).enumerate() {
                    let (i, s) = (r / hc, r % hc);
                    row[..h].copy_from_slice(&en[i * h..(i + 1) * h]);
                    row[h..].copy_from_slice(&hn[i * w + s * h..i * w + (s + 1) * h]);
                }
                linear(&self.fc, h, 2 * h, &cat, t * hc, &mut x);
            }
            Some(fh) => {
                let mut ye = vec![0f32; t * h];
                linear(&self.fc, h, h, &en, t, &mut ye);
                linear(fh, h, h, &hn, t * hc, &mut x);
                for (r, row) in x.chunks_mut(h).enumerate() {
                    add_inplace(row, &ye[(r / hc) * h..(r / hc + 1) * h]);
                }
            }
        }
        drop(hn);

        let start = sess.kv.len;
        let (cos, sin) = model.rope_cs(&sess.spans, start, t);
        let mut m = vec![0f32; t * h];
        let mut y = vec![0f32; t * h];
        let mut inj = vec![0f32; t * hc];
        e.attn_hc.mix(cfg, &x, t, &mut m, &mut inj);
        let sel = {
            let spans = &sess.spans;
            let rope_at = |p: usize, n: usize| model.rope_cs(spans, p, n);
            let ic = sess.idx.as_mut().expect("MTP indexer cache");
            model.qsa_select(&e.indexer, ic, &rope_at, &m, t, start, usize::MAX)
        };
        model.attn_forward_sel(&self.attn, &mut sess.kv, &m, t, start, &cos, &sin, sel.as_deref(), &mut y);
        combine(&mut x, &y, &inj, t, h, hc);
        e.mlp_hc.mix(cfg, &x, t, &mut m, &mut inj);
        let need = |ids: &[usize]| {
            if let Some(s) = &self.stream {
                s.need_parts(0, ids)
            }
        };
        self.ffn
            .forward(&m, t, h, &mut y, self.stream.as_ref().map(|_| &need as &dyn Fn(&[usize])), None);
        combine(&mut x, &y, &inj, t, h, hc);
        x
    }

    /// The draft distribution over target token ids for one MTP output row, with the sampler's
    /// temperature / top-k / top-p (a single token with probability 1 when greedy).
    pub fn draft_distribution(&self, model: &QwenModel, out: &[f32], sampler: &Sampler) -> Vec<(u32, f32)> {
        let h = self.hidden;
        let mixed;
        let out = match &self.exp {
            Some(e) => {
                mixed = e.mix_out(&model.cfg, out, 1);
                &mixed[..]
            }
            None => out,
        };
        match &self.head {
            None => sampler.draft_distribution(&model.logits_device(out, 1)),
            Some(d) => {
                let mut logits = vec![0f32; d.d2t.len()];
                let unit = crate::stream::enter(&self.stream, 1);
                linear(&d.head, d.d2t.len(), h, out, 1, &mut logits);
                drop(unit);
                // The head's own vocabulary: no filter applies here (verification filters).
                sampler
                    .unguided_distribution(&logits)
                    .into_iter()
                    .map(|(i, p)| (d.d2t[i as usize], p))
                    .collect()
            }
        }
    }
}

impl<'a> QwenModel<'a> {
    /// Loads this model's MTP layer from `files` (usually the checkpoint the model came from; a
    /// sidecar with the same tensor names works too) at the model's precision, with the `mtp.*`
    /// modules of the LoRA adapters attached to the model.
    pub fn load_mtp<'b>(&self, files: &'b ModelFiles) -> Result<QwenMtp<'b>> {
        let mut m = QwenMtp::load(&self.cfg, files, self.quant)?;
        for mut ad in self.mtp_loras() {
            m.attach_lora(&self.cfg, &mut ad)
                .with_context(|| format!("attach LoRA {} to the MTP layer", ad.dir.display()))?;
        }
        Ok(m)
    }
}

static DEVICE_CHECK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static DEVICE_WORST: std::sync::Mutex<(usize, f32)> = std::sync::Mutex::new((0, 0.0));

/// Tests: every row the MTP layer runs on its device plan is also run on the CPU path from the
/// same cache, and the largest difference kept ([`device_check_worst`]).
#[doc(hidden)]
pub fn set_device_check(on: bool) {
    DEVICE_CHECK.store(on, std::sync::atomic::Ordering::Relaxed);
    *DEVICE_WORST.lock().unwrap_or_else(|p| p.into_inner()) = (0, 0.0);
}

/// Since [`set_device_check`]: the rows compared, and the largest difference of a row's outputs
/// (and logits) from the CPU path's, relative to the CPU's largest magnitude.
#[doc(hidden)]
pub fn device_check_worst() -> (usize, f32) {
    *DEVICE_WORST.lock().unwrap_or_else(|p| p.into_inner())
}

/// Models (Hugging Face names, without the organization) that decode with their MTP layer by
/// default, where it measured faster than plain decoding on average over code, prose, chat and
/// math prompts (Metal, M5 Max): Qwen3.5-4B (bf16) 57 -> 76 tok/s, Qwen3.5-9B (q8) 57 -> 73.
/// Qwen3.8-27B (q4: 30.6 -> 30.5, code +16% but prose -17%) and Qwen3.5-35B-A3B (q4: 127 -> 94)
/// decode plainly unless asked (see the README).
pub const BY_DEFAULT: &[&str] = &["Qwen3.5-4B", "Qwen3.5-9B"];

/// Whether the model at `model` (a folder or GGUF file, named as [`BY_DEFAULT`] lists them; a
/// converted copy or the download cache's `org--name` folder) decodes with its MTP layer unless
/// told otherwise (if it has one).
pub fn by_default(model: &std::path::Path) -> bool {
    (!crate::gpu::plain_decode_preferred() || crate::gpu::mtp_on_device())
        && crate::dspark::model_names(model)
            .iter()
            .any(|n| BY_DEFAULT.iter().any(|d| d.eq_ignore_ascii_case(n)))
}

/// The longest draft whose verification (`draft + 1` tokens) still runs the decode matmul
/// kernels, which give bit-identical rows whatever the token count; longer verifications use the
/// prefill GEMM, whose rounding differs, so greedy output can then drift from plain decoding at
/// near-ties (the distribution is unaffected beyond that rounding).
pub const MAX_EXACT_DRAFT: usize = 6;

/// The longest draft verified with the batch-invariant decode kernels under the current kernel
/// setting (`MAX_EXACT_DRAFT` unless `MtpOptions::exact` or `kernels::set_decode_max_tokens`
/// raised it).
pub fn max_exact_draft() -> usize {
    crate::kernels::decode_max_tokens() - 1
}

/// Most pending rows run on the MTP layer's device plans (more, a prompt's, take the host path's
/// multi-row matmuls): one by one, or (Qwen4-Exp) [`MTP_PLAN_ROWS`] at a time but the last.
const MULTI_ROWS_ON_PLAN: usize = 8;
const MULTI_ROWS_ON_MULTI_PLAN: usize = 64;

/// Rows of the MTP layer's multi-token device plan ([`QwenMtp::gpu_rows`]: the rows of the
/// plain rounds before a round with drafts, which it catches up on).
const MTP_PLAN_ROWS: usize = 8;

/// Longest draft the cost-aware policy considers.
pub const MAX_DRAFT: usize = 14;

/// Speculative decoding settings.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct MtpOptions {
    /// Maximum draft tokens per round (the MTP layer is applied recursively); at most
    /// `MAX_EXACT_DRAFT` for output identical to plain decoding.
    pub draft_tokens: usize,
    /// Grow the draft length after a fully accepted round and shrink it after a fully rejected
    /// one, between 1 and `draft_tokens`; otherwise always draft `draft_tokens`.
    pub adaptive: bool,
    /// Tokens that end generation: nothing after one is committed within a round.
    pub stop: Vec<u32>,
    /// Choose each round's draft length (1 to `draft_tokens`) to maximize expected tokens per
    /// second, from the measured time of a round at each length and the measured acceptance rate
    /// at each draft position (overrides `adaptive`). Pays off when a verification pass costs
    /// about the same for 1 or 9 tokens, as when the weights stream from storage.
    pub cost_aware: bool,
    /// Keep verification bit-exact for drafts longer than `MAX_EXACT_DRAFT` by running up to
    /// `draft_tokens + 1` tokens through the decode kernels (raises the process-wide
    /// `kernels::set_decode_max_tokens`, which never lowers it).
    pub exact: bool,
    /// Verify on the GPU with the fast batched kernels (see
    /// [`crate::dspark::DsparkOptions::fast_verify`]): faster, but the logits differ from plain
    /// decoding's in rounding. Default true.
    pub fast_verify: bool,
}

impl Default for MtpOptions {
    fn default() -> Self {
        Self {
            draft_tokens: 3,
            adaptive: false,
            stop: Vec::new(),
            cost_aware: false,
            exact: false,
            fast_verify: true,
        }
    }
}

/// Measurements behind the cost-aware draft length.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct DraftCosts {
    /// The shape of verification costs by length where they are not measured.
    pub prior: crate::spec_cost::CostPrior,
    /// Plain rounds (no draft) in a row.
    pub plain_run: usize,
    /// The plain step's cost, `round_secs[0]`: a median, and measured again now and then
    /// while every round drafts.
    plain: crate::spec_cost::PlainCost,
    /// `round_secs[k]`: moving average of a round's wall time (drafting, verification, rewind)
    /// with `k` drafts, and how many rounds it saw.
    pub round_secs: Vec<(f64, usize)>,
    /// Moving average of one recursive draft step (MTP layer + head over one row).
    pub step_secs: f64,
    /// `tried[j]` / `ok[j]`: rounds whose draft reached position `j`, and those that accepted it.
    pub tried: Vec<usize>,
    pub ok: Vec<usize>,
    /// Moving average of the MTP layer's catching up on one row of the plain rounds before a
    /// round with drafts (not part of that round's time: it is the plain rounds' cost, which a
    /// probe after them pays).
    pub catch_row_secs: f64,
}

impl DraftCosts {
    /// Records a catch-up on the rows of plain rounds: `secs` a row.
    pub(crate) fn record_catch_up(&mut self, secs: f64) {
        self.catch_row_secs = if self.catch_row_secs > 0.0 {
            0.7 * self.catch_row_secs + 0.3 * secs
        } else {
            secs
        };
    }

    pub(crate) fn record(&mut self, k: usize, secs: f64, accepted: usize, step_secs: Option<f64>) {
        // The second sample replaces the first, which may include building a GPU plan (a plain
        // round of Qwen3.5-9B on an RTX 5080: 22.6 ms, then 7.4; kept at 70%, it priced plain
        // steps at 18 ms for the rest of a reply, and drafting went on where it lost). The second
        // keeps the faster of the two: on CUDA a step's graph is recorded at its second use
        // (4-5 ms more for a verification of Qwen4-35B-A3B on an RTX PRO 6000), and taken as
        // the round's time it made the policy draft half as often on a code reply.
        let ema = |old: f64, n: usize, v: f64| match n {
            0 => v,
            1 => old.min(v),
            _ => 0.7 * old + 0.3 * v,
        };
        if self.round_secs.len() <= k {
            self.round_secs.resize(k + 1, (0.0, 0));
        }
        let (t, n) = self.round_secs[k];
        if k == 0 {
            // (A median: one step that something held up does not price plain decoding out,
            // see [`crate::spec_cost::PlainCost`].)
            self.round_secs[0] = (self.plain.push(secs), n + 1);
            self.plain_run += 1;
            return;
        }
        self.round_secs[k] = (ema(t, n, secs), n + 1);
        self.plain.drafted();
        self.plain_run = 0;
        if let Some(s) = step_secs {
            self.step_secs = if self.step_secs > 0.0 { 0.7 * self.step_secs + 0.3 * s } else { s };
        }
        if self.tried.len() < k {
            self.tried.resize(k, 0);
            self.ok.resize(k, 0);
        }
        for j in 0..k.min(accepted + 1) {
            self.tried[j] += 1;
            self.ok[j] += (j < accepted) as usize;
        }
    }

    /// Estimated round time with `k` drafts: measured, else `k` draft steps plus the
    /// verification of `k` drafts, estimated from the measured rounds' (their time less their
    /// draft steps) through the prior's shape ([`crate::spec_cost::CostPrior::verify_time`]).
    pub(crate) fn round_time(&self, k: usize) -> Option<f64> {
        if let Some(&(t, n)) = self.round_secs.get(k)
            && n > 0
        {
            return Some(t);
        }
        let verify: Vec<(f64, usize)> = self
            .round_secs
            .iter()
            .enumerate()
            .map(|(j, &(t, n))| ((t - j as f64 * self.step_secs).max(1e-6), n))
            .collect();
        let v = self.prior.verify_time(&verify, k)?;
        Some((v + k as f64 * self.step_secs).max(1e-6))
    }

    /// Expected committed tokens per round with `k` drafts: 1 + sum over i of the probability
    /// that the first i drafts are all accepted (Laplace-smoothed per-position rates).
    pub(crate) fn expected_tokens(&self, k: usize) -> f64 {
        let mut e = 1.0;
        let mut p = 1.0;
        for j in 0..k {
            let (t, o) = (self.tried.get(j).copied().unwrap_or(0), self.ok.get(j).copied().unwrap_or(0));
            p *= (o as f64 + 1.0) / (t as f64 + 2.0);
            e += p;
        }
        e
    }

    /// The next round's draft length, 0 (a plain step) to `k_max`: the one with the most expected
    /// tokens per second; while plain steps win, the length that loses least now and then
    /// ([`crate::spec_cost::probe_due`]), to follow the text. None until a round with drafts was
    /// measured.
    pub fn choose(&self, k_max: usize) -> Option<usize> {
        let best = self.best(k_max)?;
        let Some(plain) = self.round_secs.first().filter(|e| e.1 >= 2).map(|e| e.0) else {
            // Measure a plain step once drafting is measured (twice: the first may compile).
            return Some(if self.round_secs.iter().skip(1).map(|e| e.1).sum::<usize>() >= 2 {
                0
            } else {
                best
            });
        };
        // The plain step measured again: every so many rounds with drafts in a row, and at
        // once when such a step was not near what the policy holds.
        if self.plain.due() || self.plain.recheck() {
            return Some(0);
        }
        let rate = |k: usize| self.round_time(k).map_or(0.0, |t| self.expected_tokens(k) / t);
        if rate(best) * plain >= 1.0 {
            // One round in 8 drafts one more, so that the next length stays measured; one in 32
            // once it is measured and loses by more than a tenth (on prose, Qwen4-35B-A3B on an
            // RTX PRO 6000: 2 drafts 7.5 ms a token against 6.2 for 1).
            let rounds: usize = self.round_secs.iter().skip(1).map(|e| e.1).sum();
            let next = (best + 1).min(k_max.max(1));
            let known = self.round_secs.get(next).is_some_and(|e| e.1 >= 4);
            let every = if next > best && known && rate(next) < 0.9 * rate(best) {
                32
            } else {
                8
            };
            return Some(if rounds % every == every - 1 { next } else { best });
        }
        let (mut k_probe, mut loss) = (best, f64::INFINITY);
        for k in 1..=k_max.max(1) {
            let l = self.round_time(k).unwrap_or(f64::INFINITY) - self.expected_tokens(k) * plain;
            if l < loss {
                (k_probe, loss) = (k, l);
            }
        }
        // A probe also pays the MTP layer's catching up on the plain rounds' rows.
        loss += self.catch_row_secs * self.plain_run as f64;
        let samples = self.round_secs.iter().skip(1).map(|e| e.1).sum();
        Some(if crate::spec_cost::probe_due(self.plain_run, loss, plain, samples) {
            k_probe
        } else {
            0
        })
    }

    /// The draft length in `1..=k_max` with the most expected tokens per second.
    pub fn best(&self, k_max: usize) -> Option<usize> {
        let mut best: Option<(usize, f64)> = None;
        for k in 1..=k_max.max(1) {
            let rate = self.expected_tokens(k) / self.round_time(k)?;
            if best.is_none_or(|b| rate > b.1) {
                best = Some((k, rate));
            }
        }
        best.map(|b| b.0)
    }
}

#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct MtpStats {
    /// Verification forwards of the main model.
    pub rounds: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// Tokens committed by `step` (accepted drafts plus one per round).
    pub emitted: usize,
    /// `per_round[n]`: rounds that accepted `n` drafts.
    pub per_round: Vec<usize>,
    /// Time spent drafting (MTP layer and head) and verifying (main model), in seconds.
    pub draft_secs: f64,
    pub verify_secs: f64,
    /// Inputs of the cost-aware draft policy.
    pub costs: DraftCosts,
}

impl MtpStats {
    pub fn acceptance(&self) -> f64 {
        self.accepted as f64 / self.drafted.max(1) as f64
    }
    pub fn tokens_per_round(&self) -> f64 {
        self.emitted as f64 / self.rounds.max(1) as f64
    }
}

/// Speculative generation with the MTP layer. Exactly the tokens of plain decoding: greedy
/// produces the plain greedy tokens (bit for bit: the verification forward computes the same
/// logits as one-token forwards), and sampling draws every token as `Sampler::sample` does in
/// plain decoding, from the target's logits with the generator's next uniform, a draft being
/// accepted when it is that token ([`crate::lookup::accept`]). So a seed gives the token
/// sequence of plain sampling, whatever the rounds drafted (their lengths follow measured
/// times). The drafts are drawn from the MTP logits under the same sampler settings with the
/// uniforms the target's draws will take ([`Sampler::peek_uniform`]), which makes a draft the
/// target's token wherever the two distributions agree.
///
/// Usage: `prefill` the prompt, choose the first token from the returned logits and `push` it,
/// then call `step` until a stop token or the length limit; `prefill` again for a later turn.
pub struct MtpDecoder<'m> {
    model: &'m QwenModel<'m>,
    mtp: &'m QwenMtp<'m>,
    pub sess: QwenSession,
    msess: MtpSession,
    pub opts: MtpOptions,
    /// Rows not yet in the MTP cache: main hidden states `[r, H]` and the tokens after them
    /// (`r` or `r - 1` of them: the last row waits for its token).
    pend_h: Vec<f32>,
    pend_t: Vec<u32>,
    /// The first pending rows as the passes of a prompt read beside other requests would have
    /// run them through the layer ([`Self::prefill_plain`]: each a count of rows, in order):
    /// they run so, the rest after them together.
    pend_groups: Vec<usize>,
    /// The committed token the main model has not processed yet.
    next: Option<u32>,
    k_cur: usize,
    pub stats: MtpStats,
    /// Prompt lookup ([`crate::lookup`]): a long context match supplies a round's drafts instead
    /// of the MTP layer when it promises more tokens per second (as for
    /// [`crate::dspark::DsparkDecoder::lookup`]).
    pub lookup: Option<crate::lookup::Lookup>,
    /// The MTP layer's side of the main session's checkpoints ([`MtpDecoder::checkpoint`]).
    marks: Vec<MtpMark>,
    /// Positions the main model ran without the layer's rows (a reply decoded with plain steps,
    /// [`MtpDecoder::plain_turn`]; a prompt's last token read as a row of a batched step,
    /// [`MtpDecoder::prompt_row_plain`]): the next prefill that computes them runs these tokens
    /// again, from where they start, a prompt's passes as they were read.
    stale: Option<crate::dspark::Stale>,
    /// A plain turn on a session that cannot go back to its start: the layer has no rows of
    /// it, and this cache is decoded with plain steps from then on.
    off: bool,
}

/// What the MTP layer had at a checkpoint of the main session: its cache's length (the cache
/// keeps every position, so it is cut back) and its pending rows.
struct MtpMark {
    pos: usize,
    len: usize,
    pend_h: Vec<f32>,
    pend_t: Vec<u32>,
    pend_groups: Vec<usize>,
}

impl<'m> MtpDecoder<'m> {
    pub fn new(model: &'m QwenModel<'m>, mtp: &'m QwenMtp<'m>, opts: MtpOptions) -> Self {
        let opts = MtpOptions {
            draft_tokens: if opts.cost_aware {
                opts.draft_tokens.min(MAX_DRAFT)
            } else {
                opts.draft_tokens
            },
            ..opts
        };
        if opts.exact && opts.draft_tokens + 1 > crate::kernels::decode_max_tokens() {
            crate::kernels::set_decode_max_tokens(opts.draft_tokens + 1);
        }
        Self {
            model,
            mtp,
            sess: model.new_session(),
            msess: mtp.new_session(&model.cfg),
            k_cur: Self::first_k(&opts),
            stats: Self::first_stats(&opts),
            opts,
            pend_h: Vec::new(),
            pend_t: Vec::new(),
            pend_groups: Vec::new(),
            next: None,
            lookup: None,
            marks: Vec::new(),
            stale: None,
            off: false,
        }
    }

    /// Starts over as [`Self::new`] with the decoder's own options does, the main session
    /// renewed in its buffers ([`QwenModel::renew_session`]) instead of made anew: a new
    /// conversation of the same engine. The lookup drafter is left to the caller.
    pub fn start_over(&mut self) {
        // (Every field named: one added later has to be given its new decoder's value here.)
        let Self {
            model,
            mtp,
            sess,
            msess,
            opts,
            pend_h,
            pend_t,
            pend_groups,
            next,
            k_cur,
            stats,
            lookup: _,
            marks,
            stale,
            off,
        } = self;
        model.renew_session(sess);
        *msess = mtp.new_session(&model.cfg);
        pend_h.clear();
        pend_t.clear();
        pend_groups.clear();
        *next = None;
        *k_cur = Self::first_k(opts);
        *stats = Self::first_stats(opts);
        marks.clear();
        *stale = None;
        *off = false;
    }

    /// The draft length a decoder starts with.
    fn first_k(opts: &MtpOptions) -> usize {
        if opts.adaptive || opts.cost_aware {
            opts.draft_tokens.clamp(1, 3)
        } else {
            opts.draft_tokens
        }
    }

    /// The statistics a decoder starts with: nothing measured, the device's prior.
    fn first_stats(opts: &MtpOptions) -> MtpStats {
        MtpStats {
            costs: DraftCosts {
                prior: crate::spec_cost::CostPrior::detect(opts.fast_verify),
                ..DraftCosts::default()
            },
            ..MtpStats::default()
        }
    }

    /// Whether the decoder still drafts: false after a [plain turn](Self::plain_turn) it could
    /// not go back over, when the replies of this cache are decoded with plain steps.
    pub fn drafting(&self) -> bool {
        !self.off
    }

    /// Starts a reply decoded without the layer, right after a prefill or between two rounds
    /// (plain steps on [`Self::sess`] by the caller: what the server's concurrent requests run,
    /// batched, see [`crate::batch`]); [`Self::end_plain_turn`] gives the tokens it ran. The
    /// position it starts at.
    ///
    /// The layer needs the main model's hidden state of every position, which plain steps do
    /// not give: the next prefill goes back to this position and runs the reply's tokens
    /// again (a session that can be cut back; one with recurrent layers or Qwen4-Exp's state
    /// through a checkpoint taken here, at most `max_cps` kept). A session that can do neither
    /// (explicit positions; `max_cps` 0) keeps its cache and stops drafting
    /// ([`Self::drafting`]).
    pub fn plain_turn(&mut self, max_cps: usize) -> usize {
        use crate::snapshot::SessionState;
        let at = self.sess.pos;
        if self.off {
            return at;
        }
        // (After a prompt's last token read as a row, the turn's tokens follow it.)
        let back = self.stale.is_some() || self.sess.truncatable() || {
            if max_cps > 0 {
                self.checkpoint(max_cps);
            }
            self.has_checkpoint(at)
        };
        if self.next.take().is_some() {
            self.pend_t.pop();
        }
        if !back {
            self.off = true;
            self.pend_h = Vec::new();
            self.pend_t = Vec::new();
            self.pend_groups = Vec::new();
            self.marks.clear();
            self.lookup = None;
        }
        if let Some(e) = self.sess.exp.as_mut() {
            e.want_wide = false;
        }
        at
    }

    /// Ends a plain turn started at `at` that ran `fed` on the main model.
    pub fn end_plain_turn(&mut self, at: usize, fed: &[u32]) {
        if self.off {
            return;
        }
        if self.stale.as_ref().is_some_and(|st| st.at + st.tokens.len() != at) {
            self.stale = None;
        }
        crate::dspark::Stale::push(&mut self.stale, at, fed, false);
    }

    /// Whether the layer has the rows of every position the main model ran, so that a round
    /// can draft: false after a plain turn or a prompt's last token read as a row
    /// ([`Self::prompt_row_plain`]), until a prefill computes them.
    pub fn sees_all(&self) -> bool {
        self.stale.is_none()
    }

    /// [`Self::prefill`] for a prompt that will not draft (one read while other requests
    /// decode, whose reply decodes plainly with theirs, see [`crate::batch`]): the main model
    /// runs the passes it runs in [`Self::prefill`], so its state is the same, and their hidden
    /// states join the pending rows, but the layer does not run them: they wait for the next
    /// round that drafts or prompt that computes the rows, which runs them through the layer
    /// as these passes would have (`pend_groups`) without running the main model again (past
    /// `dspark::DEFER_BYTES` of them, they run now). The session's position is the
    /// main model's, so prompt checkpoints and snapshots are taken over them as over any
    /// prompt. None (nothing run) when the layer is off or drafts nothing: the caller reads
    /// the tokens with [`Self::prefill`].
    pub fn prefill_plain(&mut self, tokens: &[u32], chunk: usize) -> Option<Vec<f32>> {
        if self.off || self.opts.draft_tokens == 0 {
            return None;
        }
        Some(crate::kernels::lm_prefill(|| self.prefill_mm_inner(tokens, chunk, &[], true)))
    }

    /// A prompt's last token as a row of the other requests' next step
    /// ([`crate::generate::prompt_row`]) on the main model alone, without the layer's rows (a
    /// batched step gives no hidden state): the token joins those the next prefill that
    /// computes the rows runs again, from where it is, which it goes back to by cutting the
    /// session back, or (recurrent layers, Qwen4-Exp's state) through a checkpoint there, one
    /// taken now when `max_cps` is above 0, keeping at most that many. None (nothing run) where
    /// it is not one, or the session could not go back there.
    pub fn prompt_row_plain(&mut self, ids: &[u32], max_cps: usize) -> Option<(Vec<f32>, Option<crate::batch::Decoding>)> {
        if ids.len() != 1 || crate::batch::member_id().is_none() || !self.plain_way_back(max_cps) {
            return None;
        }
        let at = self.sess.pos;
        // (Before the row: what a prefill would do too, when it is not one.)
        self.plain_start(ids);
        let r = self.beside_draft(|d| crate::generate::prompt_row(d.model, &mut d.sess, ids, &[]))?;
        crate::dspark::Stale::push(&mut self.stale, at, ids, true);
        crate::dspark::count_plain_pass();
        Some(r)
    }

    /// What a prompt's last token read as a row does before it (as [`Self::prefill`]): the
    /// committed token never run dropped, the lookup's context in step.
    fn plain_start(&mut self, tokens: &[u32]) {
        if self.next.take().is_some() {
            self.pend_t.pop();
        }
        if let Some(lk) = &mut self.lookup {
            lk.truncate(self.sess.pos);
            lk.extend(tokens);
        }
    }

    /// Whether a prefill can go back to the current position for the layer's rows (see
    /// [`Self::prompt_row_plain`]), after a checkpoint of it.
    fn plain_way_back(&mut self, max_cps: usize) -> bool {
        use crate::snapshot::SessionState;
        if self.off || self.opts.draft_tokens == 0 {
            return false;
        }
        if self.stale.is_some() || self.sess.truncatable() {
            return true;
        }
        let at = self.sess.pos;
        if max_cps > 0 {
            self.checkpoint(max_cps);
        }
        at > 0 && self.has_checkpoint(at)
    }

    pub fn model(&self) -> &'m QwenModel<'m> {
        self.model
    }

    pub fn mtp(&self) -> &'m QwenMtp<'m> {
        self.mtp
    }

    /// Current draft length.
    pub fn draft_len(&self) -> usize {
        self.k_cur
    }

    /// Runs every pending row whose token is known through the MTP layer; returns the last
    /// output row (`None` if there was nothing to run).
    fn flush(&mut self) -> Option<Vec<f32>> {
        self.flush_logits(false).map(|r| r.0)
    }

    /// Frees the copies of KV caches the decoder's sessions hold in a device's own memory: the
    /// main model's and the layer's (the host holds the caches; the next pass of each copies
    /// them up again). True when it held any. ([`crate::engine::Engine::release_kv_copy`].)
    pub fn release_kv_copies(&mut self) -> bool {
        self.sess.gpu.release_kv() + self.msess.gpu.release_kv() > 0
    }

    /// Runs `pass`, passes on the main model's session alone (a verification, a prompt's
    /// chunk, a plain turn's steps), [`crate::gpu::decode::beside`] the layer's slot: a pass
    /// that waits for room in the device's memory then holds none of the request's copies.
    pub fn beside_draft<R>(&mut self, pass: impl FnOnce(&mut Self) -> R) -> R {
        let mut slot = std::mem::take(&mut self.msess.gpu);
        let r = crate::gpu::decode::beside(&mut [&mut slot], || pass(self));
        self.msess.gpu = slot;
        r
    }

    /// [`Self::beside_draft`] for the layer's passes, beside the main session's slot.
    fn beside_target<R>(&mut self, pass: impl FnOnce(&mut Self) -> R) -> R {
        let mut slot = std::mem::take(&mut self.sess.gpu);
        let r = crate::gpu::decode::beside(&mut [&mut slot], || pass(self));
        self.sess.gpu = slot;
        r
    }

    /// [`Self::flush`]; a few rows (the accepted tokens of a round) run one after the other on
    /// the layer's device plan when there is one ([`QwenMtp::gpu_row`]), the last with the head's
    /// logits when `want_logits` (None otherwise: the caller computes them).
    fn flush_logits(&mut self, want_logits: bool) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
        if self.pend_t.is_empty() {
            return None;
        }
        self.beside_target(|d| {
            // (A prompt's passes read beside other requests first, each as its flush would have
            // run.)
            let w = d.model.mtp_width();
            let mut last = None;
            for g in std::mem::take(&mut d.pend_groups) {
                let (mut h, mut t) = (d.pend_h.split_off(g * w), d.pend_t.split_off(g));
                last = d.flush_rows(false);
                d.pend_h.append(&mut h);
                d.pend_t.append(&mut t);
            }
            if !d.pend_t.is_empty() {
                last = d.flush_rows(want_logits);
            }
            last
        })
    }

    /// [`Self::flush_logits`]'s passes.
    fn flush_rows(&mut self, want_logits: bool) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
        let n = self.pend_t.len();
        if n == 0 {
            return None;
        }
        let h = self.model.mtp_width();
        // (Qwen4-Exp: the rows but the last in steps of up to `MTP_PLAN_ROWS` on the multi-token
        // plan; on an RTX PRO 6000 a row of Qwen4-35B-A3B's layer alone took 0.25 ms, then the
        // CPU path took over past 8 rows at 1-2 ms a row.)
        let multi = n > 2 && n <= MULTI_ROWS_ON_MULTI_PLAN && self.mtp.gpu_multi_plan(self.model).is_some();
        if n <= MULTI_ROWS_ON_PLAN || multi {
            let mut last = None;
            let mut i = 0;
            while i < n {
                let m = if multi { (n - 1 - i).min(MTP_PLAN_ROWS) } else { 0 };
                if m >= 2
                    && let Some(out) = self.mtp.gpu_rows(
                        self.model,
                        &mut self.msess,
                        &self.pend_h[i * h..(i + m) * h],
                        &self.pend_t[i..i + m],
                    )
                {
                    last = Some((out[(m - 1) * h..].to_vec(), None));
                    i += m;
                    continue;
                }
                let row = &self.pend_h[i * h..(i + 1) * h];
                match self
                    .mtp
                    .gpu_row(self.model, &mut self.msess, row, self.pend_t[i], want_logits && i + 1 == n)
                {
                    Some(r) => {
                        last = Some(r);
                        i += 1;
                    }
                    None => {
                        // (A failure past the first row: the rest on the host path, below.)
                        self.pend_h.drain(..i * h);
                        self.pend_t.drain(..i);
                        last = None;
                        break;
                    }
                }
            }
            if let Some(r) = last {
                self.pend_h.drain(..n * h);
                self.pend_t.clear();
                return Some(r);
            }
        }
        let n = self.pend_t.len();
        let out = self.mtp.forward(self.model, &mut self.msess, &self.pend_h[..n * h], &self.pend_t);
        self.pend_h.drain(..n * h);
        self.pend_t.clear();
        Some((out[(n - 1) * h..].to_vec(), None))
    }

    /// Appends `tokens` (a prompt, or the next turn of a conversation) in chunks of `chunk` and
    /// returns the logits after the last one. A committed token that was never processed (the
    /// stop token ending the previous reply) is dropped, as plain decoding drops it.
    pub fn prefill(&mut self, tokens: &[u32], chunk: usize) -> Vec<f32> {
        self.prefill_mm(tokens, chunk, &[])
    }

    /// `prefill` with multimodal soft tokens replacing the embeddings at some positions of
    /// `tokens` (`(index in tokens, embedding)`); declare their vision spans on `self.sess`
    /// first (`QwenSession::add_vision_span`). The MTP layer sees the placeholder tokens.
    pub fn prefill_mm(&mut self, tokens: &[u32], chunk: usize, overrides: &[(usize, Vec<f32>)]) -> Vec<f32> {
        crate::kernels::lm_prefill(|| self.prefill_mm_inner(tokens, chunk, overrides, false))
    }

    /// [`Self::prefill_mm`]; `defer`: the rows left pending ([`Self::prefill_plain`]).
    fn prefill_mm_inner(&mut self, tokens: &[u32], chunk: usize, overrides: &[(usize, Vec<f32>)], defer: bool) -> Vec<f32> {
        assert!(!tokens.is_empty());
        if self.off {
            return self.prefill_chunks(tokens, chunk, overrides, false);
        }
        // After a plain turn or a prompt's last token read as a row: those tokens again, from
        // where they start, for the rows (a prompt's passes as they were read).
        if let Some(st) = self.stale.take() {
            use crate::snapshot::SessionState;
            if self.sess.truncatable() {
                crate::dspark::Target::truncate(self.model, &mut self.sess, st.at);
            } else {
                self.cut_to(st.at).expect("the checkpoint a plain turn starts with");
            }
            let (mut again, mut off) = (Vec::new(), 0);
            for (n, whole) in st.parts {
                let part = &st.tokens[off..off + n];
                off += n;
                if !whole {
                    again.extend_from_slice(part);
                    continue;
                }
                if !again.is_empty() {
                    drop(self.prefill_mm_inner(&std::mem::take(&mut again), chunk, &[], defer));
                }
                crate::batch::yield_now();
                if self.next.take().is_some() {
                    self.pend_t.pop();
                }
                if let Some(lk) = &mut self.lookup {
                    lk.truncate(self.sess.pos);
                    lk.extend(part);
                }
                self.msess.spans = self.sess.spans.clone();
                drop(self.prefill_pass(part, &[], defer));
            }
            let shift = again.len();
            again.extend_from_slice(tokens);
            let over: Vec<(usize, Vec<f32>)> = overrides.iter().map(|(p, e)| (p + shift, e.clone())).collect();
            return self.prefill_mm_inner(&again, chunk, &over, defer);
        }
        if self.next.take().is_some() {
            self.pend_t.pop();
        }
        if let Some(lk) = &mut self.lookup {
            lk.truncate(self.sess.pos);
            lk.extend(tokens);
        }
        self.msess.spans = self.sess.spans.clone();
        if defer {
            // (No rounds soon: the plans they run wait too.)
            return self.prefill_chunks(tokens, chunk, overrides, true);
        }
        let (model, mtp) = (self.model, self.mtp);
        let (verify_t, fast) = (self.opts.draft_tokens.max(1) + 1, self.opts.fast_verify);
        std::thread::scope(|s| {
            if self.opts.draft_tokens > 0 {
                // The plans the rounds run (the verification's, the layer's), built now rather
                // than in the first rounds, and beside the prompt's own (its prefill plan, the
                // decode plan and the experts' upload): one after the other before the prompt,
                // they held its first token back by 0.4-0.7 s (Qwen4-35B-A3B on an RTX PRO 6000).
                // The prompt's flushes into the layer wait for the layer's plans.
                s.spawn(move || {
                    model.gpu_multi_plan_pub(verify_t, fast);
                    mtp.gpu_plan(model);
                    mtp.gpu_multi_plan(model);
                });
            }
            self.prefill_chunks(tokens, chunk, overrides, false)
        })
    }

    /// [`Self::prefill_mm_inner`]'s pass over the prompt's chunks.
    fn prefill_chunks(&mut self, tokens: &[u32], chunk: usize, overrides: &[(usize, Vec<f32>)], defer: bool) -> Vec<f32> {
        let (h, w) = (self.model.cfg.hidden_size, self.model.mtp_width());
        let mut last = Vec::new();
        let mut start = 0;
        // (Chunks under the group's cap as every loop's: `generate::pass_end`.)
        for c in tokens.chunks(crate::batch::chunk_for(self.model.prefill_chunk(chunk)).max(1)) {
            // Other requests on the model ([`crate::batch`]) go between the chunks.
            if start > 0 {
                crate::batch::set_remaining(tokens.len() - start);
                crate::batch::yield_now();
            }
            if !self.off && self.pend_h.len() > self.pend_t.len() * w {
                self.pend_t.push(c[0]);
            }
            let end = start + c.len();
            let local: Vec<(usize, &[f32])> = overrides
                .iter()
                .filter(|(p, _)| *p >= start && *p < end)
                .map(|(p, e)| (p - start, e.as_slice()))
                .collect();
            start = end;
            let hs = self.prefill_pass(c, &local, defer);
            last = hs[hs.len() - h..].to_vec();
        }
        self.model.logits_device(&last, 1)
    }

    /// One pass of [`Self::prefill_chunks`] over the tokens `c`, its rows then through the
    /// layer (`defer`: left pending, see [`Self::prefill_plain`]); the hidden states.
    fn prefill_pass(&mut self, c: &[u32], local: &[(usize, &[f32])], defer: bool) -> Vec<f32> {
        let w = self.model.mtp_width();
        if !self.off && self.pend_h.len() > self.pend_t.len() * w {
            self.pend_t.push(c[0]);
        }
        // (Qwen4-Exp: the residual streams of every position, which the layer reads.)
        if let Some(e) = self.sess.exp.as_mut() {
            e.want_wide = !self.off;
        }
        // (The prompt's own kernels, as plain decoding reads a chunk: the cache then has
        // its bits, and a chunk under 32 tokens runs on the device.)
        let hs = self.beside_draft(|d| d.model.prefill_hidden_rows(&mut d.sess, c, local));
        if !self.off {
            self.pend_h.extend_from_slice(self.model.mtp_hidden(&self.sess, &hs));
            self.pend_t.extend_from_slice(&c[1..]);
            if !defer {
                self.flush();
            } else {
                // (The rows this pass's flush would run.)
                let g = self.pend_t.len() - self.pend_groups.iter().sum::<usize>();
                if g > 0 {
                    self.pend_groups.push(g);
                }
                crate::dspark::count_plain_pass();
                if self.pend_h.len() * std::mem::size_of::<f32>() > crate::dspark::DEFER_BYTES {
                    self.flush();
                }
            }
        }
        hs
    }

    /// Commits the token chosen from `prefill`'s logits (the first token of a reply).
    pub fn push(&mut self, token: u32) {
        assert!(self.next.is_none(), "push follows prefill; step commits its own tokens");
        assert_eq!(self.pend_h.len(), (self.pend_t.len() + 1) * self.model.mtp_width());
        self.pend_t.push(token);
        self.next = Some(token);
        if let Some(lk) = &mut self.lookup {
            lk.extend(&[token]);
        }
    }

    /// One speculative round: drafts up to the current draft length (and at most
    /// `max_new - 1`), verifies them with one main-model forward and returns the committed
    /// tokens (1 to `draft + 1` of them, ending at the first stop token if any).
    pub fn step(&mut self, sampler: &mut Sampler, max_new: usize) -> Vec<u32> {
        let next = self.next.expect("push a first token before step");
        let (model, mtp) = (self.model, self.mtp);
        let v = model.cfg.vocab_size;
        let n = self.sess.pos; // position of `next`
        let k = self.k_cur.min(max_new.max(1) - 1);

        // Draft: the pending rows end with (h_{n-1}, next), whose output gives the first draft.
        let t_round = crate::clock::Instant::now();
        let mut step_secs = None;
        // Rows of the plain rounds before this one the MTP layer catches up on, and their time.
        let mut catch_up = 0.0;
        let mut drafts = Vec::with_capacity(k);
        // A long prompt-lookup match that promises more than this round's MTP drafts (or plain
        // step) replaces them; the MTP layer's pending rows then wait, as in a round without
        // drafts.
        let costs = &self.stats.costs;
        let looked = self.lookup.as_mut().and_then(|lk| {
            let other = (costs.expected_tokens(k), costs.round_time(k).unwrap_or(0.0));
            lk.draft_over(max_new.max(1) - 1, other.0, other.1)
        });
        let lookup_class = looked.as_ref().map(|l| l.1.clone()).unwrap_or_default();
        if let Some((tokens, _)) = looked {
            drafts = tokens;
        } else if k > 0 {
            // On the layer's device plan when it has one, each step with its head's logits.
            let (rows, t_flush) = (self.pend_t.len(), crate::clock::Instant::now());
            let (mut g, mut lg) = self.flush_logits(true).expect("pending MTP row");
            if rows > 1 {
                catch_up = t_flush.elapsed().as_secs_f64() * (rows - 1) as f64 / rows as f64;
                // (After plain rounds: their rows.)
                if self.stats.costs.plain_run > 0 {
                    self.stats.costs.record_catch_up(catch_up / (rows - 1) as f64);
                }
            }
            debug_assert_eq!(self.msess.len(), n);
            for j in 0..k {
                let q = match lg.take() {
                    Some(l) => sampler.draft_distribution(&l),
                    None => mtp.draft_distribution(model, &g, sampler),
                };
                // Above temperature 0 a draft is drawn with the uniform the generator will give
                // the target's draw at its position (not taken here): where the layer's
                // distribution is the target's, the draft is the token that draw gives.
                let d = if sampler.greedy() {
                    q[0].0
                } else {
                    Sampler::draw_from(&q, sampler.peek_uniform(j))
                };
                sampler.draft_commit(d);
                drafts.push(d);
                if j + 1 < k {
                    let t = crate::clock::Instant::now();
                    match self.beside_target(|s| mtp.gpu_row(model, &mut s.msess, &g, d, true)) {
                        Some((g2, l2)) => (g, lg) = (g2, l2),
                        None => g = mtp.forward(model, &mut self.msess, &g, &[d]),
                    }
                    if j == 0 {
                        step_secs = Some(t.elapsed().as_secs_f64());
                    }
                }
            }
        }
        let draft_secs = t_round.elapsed().as_secs_f64();
        let mtp_k = if lookup_class.is_empty() { k } else { 0 };
        let k = drafts.len();

        // Verify [next, drafts..] in one forward, recording the recurrent states for rewinding.
        let mut seq = Vec::with_capacity(k + 1);
        seq.push(next);
        seq.extend_from_slice(&drafts);
        let check = if std::env::var_os("OXINFER_CHECK_SPEC").is_some() {
            Some(self.sess.clone())
        } else {
            None
        };
        // On the GPU when plain decoding runs there (the same arithmetic: greedy output is plain
        // GPU decoding's), else on the CPU.
        let fast = self.opts.fast_verify;
        // (A round without a draft is a one-token step, on the threads of one:
        // `pool::decode_scope`, as in `lookup::LookupRounds`.)
        let one = (k == 0).then(crate::pool::decode_scope);
        let (hs, logits) = match self.beside_draft(|d| model.gpu_verify_hidden(&mut d.sess, &seq, fast)) {
            Some(r) => r,
            None => {
                let hs = if k > 0 {
                    model.forward_hidden_rec(&mut self.sess, &seq)
                } else {
                    model.forward_hidden_mm(&mut self.sess, &seq, &[])
                };
                let logits = model.logits(&hs, seq.len());
                (hs, logits)
            }
        };
        drop(one);
        let verify_secs = t_round.elapsed().as_secs_f64() - draft_secs;
        if let Some(mut s1) = check {
            // Debug: the batched verification must match one-token forwards exactly.
            for (i, &tk) in seq.iter().enumerate() {
                let l1 = model.forward(&mut s1, &[tk]);
                let lk = &logits[i * v..(i + 1) * v];
                let diff = l1.iter().zip(lk).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                if diff > 0.0 {
                    let (a1, ak) = (crate::sampler::argmax(&l1), crate::sampler::argmax(lk));
                    eprintln!(
                        "[check: pos {} of {}: max logit diff {diff:e}, argmax t=1 {a1} vs t={} {ak}]",
                        n + i,
                        seq.len(),
                        seq.len()
                    );
                }
            }
        }

        // Each position's token is the one plain decoding draws there, and a draft is accepted
        // when it is that token ([`crate::lookup::accept`]): one draw of the generator per
        // token, whatever was drafted.
        let (out, accepted) = crate::lookup::accept(sampler, &logits, v, &drafts, &self.opts.stop);

        // Commit: the main model keeps [next, out[..c-1]]; out[c-1] is the new `next`.
        let t_acc = t_round.elapsed().as_secs_f64();
        let c = out.len();
        self.sess.rewind(n + c).expect("rewind inside the recorded span");
        // Drop the entries computed from draft hidden states. The pending rows are empty after
        // drafting (or, with no drafts, still hold rows that end with `next`): append the new ones.
        self.msess.truncate(n);
        let w = model.mtp_width();
        self.pend_h.extend_from_slice(&model.mtp_hidden(&self.sess, &hs)[..c * w]);
        self.pend_t.extend_from_slice(&out);
        self.next = out.last().copied();
        if let Some(lk) = &mut self.lookup {
            // A verification costs the same whoever drafted.
            lk.policy.record_time(k, t_round.elapsed().as_secs_f64() - draft_secs);
            lk.commit(&drafts, &lookup_class, &out, accepted);
        }

        // (The rewind after a rejected draft included: 1.6-2.3 ms on CUDA. Not the rows of the plain
        // rounds before, which a round after many of them catches up on: priced as part of the
        // round, they made the probes of a reply decoding plainly look like losses, where the
        // drafts were accepted.)
        let round_secs = t_round.elapsed().as_secs_f64() - catch_up;
        self.stats.rounds += 1;
        self.stats.drafted += k;
        self.stats.accepted += accepted;
        self.stats.emitted += c;
        if self.stats.per_round.len() <= accepted {
            self.stats.per_round.resize(accepted + 1, 0);
        }
        self.stats.per_round[accepted] += 1;
        self.stats.draft_secs += draft_secs;
        self.stats.verify_secs += verify_secs;
        if mtp_k == self.k_cur && mtp_k > 0 {
            // A draft step's own cost (the head's share included) when the first step was
            // not timed: the drafting time spread over the steps.
            let step = step_secs.or(Some((draft_secs - catch_up) / k as f64));
            self.stats.costs.record(k, round_secs, accepted, step);
        } else if self.k_cur == 0 && k == 0 {
            self.stats.costs.record(0, round_secs, 0, None);
        }
        if self.opts.cost_aware {
            if let Some(b) = self.stats.costs.choose(self.opts.draft_tokens.max(1)) {
                self.k_cur = b;
            }
        } else if self.opts.adaptive && mtp_k == self.k_cur && mtp_k > 0 {
            if accepted == k {
                self.k_cur = (self.k_cur + 1).min(self.opts.draft_tokens.max(1));
            } else if accepted == 0 {
                self.k_cur = self.k_cur.saturating_sub(1).max(1);
            }
        }
        if std::env::var_os("OXINFER_MTP_TRACE").is_some() {
            eprintln!(
                "[mtp round k {k} acc {accepted}: draft {:.2} verify {:.2} accept {:.2} commit {:.2} ms]",
                draft_secs * 1e3,
                verify_secs * 1e3,
                (t_acc - draft_secs - verify_secs) * 1e3,
                (t_round.elapsed().as_secs_f64() - t_acc) * 1e3
            );
        }
        out
    }
}

/// In-memory prompt checkpoints: the main session's ([`QwenSession::checkpoint`]) with the MTP
/// layer's cache length and pending rows (without the committed token not yet run: a decoder
/// gone back to one continues with a prefill).
impl MtpDecoder<'_> {
    /// Takes a checkpoint of the current position, keeping at most `max`.
    pub fn checkpoint(&mut self, max: usize) {
        // (Not over a plain turn's tokens, which the layer has not seen, nor once it is off: no
        // mark, so no way back to here but a new cache.)
        if self.stale.is_some() || self.off {
            return;
        }
        let pos = self.sess.pos;
        self.sess.checkpoint(max);
        if self.sess.has_checkpoint(pos) && !self.marks.iter().any(|m| m.pos == pos) {
            let pend_t = if self.next.is_some() {
                &self.pend_t[..self.pend_t.len().saturating_sub(1)]
            } else {
                &self.pend_t[..]
            };
            self.marks.push(MtpMark {
                pos,
                len: self.msess.len(),
                pend_h: self.pend_h.clone(),
                pend_t: pend_t.to_vec(),
                pend_groups: self.pend_groups.clone(),
            });
        }
        let sess = &self.sess;
        self.marks.retain(|m| sess.has_checkpoint(m.pos));
    }

    /// Whether there is a checkpoint of position `pos`.
    pub fn has_checkpoint(&self, pos: usize) -> bool {
        self.sess.has_checkpoint(pos) && self.marks.iter().any(|m| m.pos == pos)
    }

    /// The latest position up to `len` the decoder can go back to ([`Self::cut_to`]): the
    /// current one when `len` is not below it, else its latest checkpoint up to `len`, else 0.
    pub fn reachable(&self, len: usize) -> usize {
        if len >= self.sess.pos {
            return self.sess.pos;
        }
        self.marks
            .iter()
            .map(|m| m.pos)
            .filter(|&p| p <= len && self.sess.has_checkpoint(p))
            .max()
            .unwrap_or(0)
    }

    /// Goes back to the checkpoint of position `len` (main session and MTP layer).
    pub fn cut_to(&mut self, len: usize) -> Result<()> {
        if len >= self.sess.pos {
            return Ok(());
        }
        let Some(i) = self.marks.iter().position(|m| m.pos == len) else {
            bail!("Qwen MTP: no checkpoint of position {len} to go back to (at {})", self.sess.pos);
        };
        if self.marks[i].len > self.msess.len() {
            bail!("Qwen MTP: the layer's cache is shorter than its checkpoint");
        }
        self.sess.cut_to(len)?;
        let m = &self.marks[i];
        self.msess.truncate(m.len);
        self.msess.spans = self.sess.spans.clone();
        self.pend_h.clone_from(&m.pend_h);
        self.pend_t.clone_from(&m.pend_t);
        self.pend_groups.clone_from(&m.pend_groups);
        self.next = None;
        self.marks.retain(|m| m.pos <= len);
        // (A plain turn starts at a mark or after the last one: its tokens are gone.)
        self.stale = None;
        Ok(())
    }
}

/// Snapshots ([`crate::snapshot`]): the main session, the MTP layer's cache and its pending rows
/// (without the committed token not yet run: a restored decoder starts with a prefill).
impl MtpDecoder<'_> {
    pub fn write_state<W: std::io::Write>(&self, w: &mut crate::snapshot::SnapWriter<W>) -> Result<()> {
        use crate::snapshot::SessionState;
        if self.stale.is_some() || self.off {
            bail!("Qwen MTP: no snapshot right after a plain turn or a prompt row (the layer has not seen their tokens)");
        }
        self.sess.write_state(w)?;
        w.u64s("mtp.len", &[self.msess.len() as u64])?;
        crate::snapshot::write_kv(w, "mtp.kv", &self.msess.kv)?;
        if let Some(idx) = &self.msess.idx {
            idx.write_state(w, "mtp.idx")?;
        }
        let pt = if self.next.is_some() {
            &self.pend_t[..self.pend_t.len().saturating_sub(1)]
        } else {
            &self.pend_t[..]
        };
        w.u32s("mtp.pend_t", pt)?;
        w.f32s("mtp.pend_h", &self.pend_h)?;
        // (The passes of a prompt read beside other requests among them.)
        if !self.pend_groups.is_empty() {
            let g: Vec<u64> = self.pend_groups.iter().map(|&g| g as u64).collect();
            w.u64s("mtp.pend_groups", &g)?;
        }
        Ok(())
    }

    /// Reads a state written by [`MtpDecoder::write_state`] into a fresh decoder.
    pub fn read_state(&mut self, r: &mut crate::snapshot::SnapReader) -> Result<()> {
        use crate::snapshot::SessionState;
        self.sess.read_state(r)?;
        let n = self.sess.pos;
        let ml = usize::try_from(r.u64s_exact("mtp.len", 1)?[0])?;
        if ml > n {
            bail!("snapshot: the MTP cache is longer than the session");
        }
        crate::snapshot::read_kv(r, "mtp.kv", &mut self.msess.kv, ml)?;
        if let Some(idx) = &mut self.msess.idx {
            idx.read_state(r, "mtp.idx", ml, self.msess.ratio)?;
        }
        let rows = n - ml;
        let pt = r.u32s("mtp.pend_t", rows)?;
        if pt.len() + 1 != rows.max(1) || (rows == 0 && !pt.is_empty()) {
            bail!("snapshot: bad MTP pending rows");
        }
        let values = rows
            .checked_mul(self.model.mtp_width())
            .context("snapshot: MTP hidden state size")?;
        self.pend_h = r.f32s("mtp.pend_h", values)?;
        self.pend_groups.clear();
        if r.next_is("mtp.pend_groups") {
            let g = r.u64s("mtp.pend_groups", pt.len())?;
            if g.contains(&0)
                || g.iter()
                    .try_fold(0u64, |a, &b| a.checked_add(b))
                    .is_none_or(|n| n > pt.len() as u64)
            {
                bail!("snapshot: bad MTP pending passes");
            }
            self.pend_groups = g.into_iter().map(|g| g as usize).collect();
        }
        self.pend_t = pt;
        self.msess.spans = self.sess.spans.clone();
        self.next = None;
        self.marks.clear();
        Ok(())
    }
}

/// (Not what the decoders of this crate run: they accept a draft when it is the token plain
/// decoding draws, [`crate::lookup::accept`], which keeps a seed's tokens.)
/// The speculative sampling test for a draft `d` drawn from `q`, against the target `p` (both as
/// `Sampler::distribution` returns them): `None` accepts `d` (probability `min(1, p(d) / q(d))`),
/// `Some(t)` rejects it in favour of `t` drawn from the normalized `max(0, p - q)`. Either way the
/// resulting token is distributed exactly as `p`. With greedy distributions this accepts `d` iff
/// it is the target argmax, and otherwise returns the argmax.
pub fn speculative_accept(sampler: &mut Sampler, p: &[(u32, f32)], q: &[(u32, f32)], d: u32) -> Option<u32> {
    let pd = p.iter().find(|e| e.0 == d).map_or(0.0, |e| e.1);
    let qd = q.iter().find(|e| e.0 == d).map_or(0.0, |e| e.1);
    if pd >= qd || sampler.uniform() < pd / qd {
        return None;
    }
    // (q densely by token: a whole vocabulary's distribution made a hash map a draft.)
    let n = q.iter().map(|e| e.0 as usize + 1).max().unwrap_or(0);
    let mut qd = vec![0f32; n];
    for &(t, qt) in q {
        qd[t as usize] += qt;
    }
    let r: Vec<(u32, f32)> = p
        .iter()
        .map(|&(t, pt)| (t, (pt - qd.get(t as usize).copied().unwrap_or(0.0)).max(0.0)))
        .filter(|e| e.1 > 0.0)
        .collect();
    Some(sampler.sample_from(if r.is_empty() { p } else { &r }))
}

/// [`speculative_accept`] over [`Dist`]s (dense distributions over the whole vocabulary need no
/// pairs): the same test and the same draws from the sampler's generator.
pub fn speculative_accept_dist(sampler: &mut Sampler, p: &Dist, q: &Dist, d: u32) -> Option<u32> {
    let (pd, qd) = (p.prob(d), q.prob(d));
    if pd >= qd || sampler.uniform() < pd / qd {
        return None;
    }
    // The residual max(0, p - q), q densely by token where it is many pairs.
    let dense_q = |n: usize| -> Vec<f32> {
        match q {
            Dist::Dense(v) => v.clone(),
            Dist::Pairs(v) => {
                let mut o = vec![0f32; n.max(v.iter().map(|e| e.0 as usize + 1).max().unwrap_or(0))];
                for &(t, qt) in v {
                    o[t as usize] += qt;
                }
                o
            }
        }
    };
    let r = match p {
        Dist::Dense(pv) => {
            let mut r = pv.clone();
            match q {
                Dist::Pairs(v) if v.len() <= 16 => {
                    for &(t, qt) in v {
                        if let Some(x) = r.get_mut(t as usize) {
                            *x = (*x - qt).max(0.0);
                        }
                    }
                }
                _ => {
                    for (x, &qt) in r.iter_mut().zip(&dense_q(pv.len())) {
                        *x = (*x - qt).max(0.0);
                    }
                }
            }
            Dist::Dense(r)
        }
        Dist::Pairs(pp) => {
            let r: Vec<(u32, f32)> = match q {
                Dist::Pairs(v) if v.len() <= 16 => pp.iter().map(|&(t, pt)| (t, (pt - q.prob(t)).max(0.0))).collect(),
                _ => {
                    let qv = dense_q(0);
                    pp.iter()
                        .map(|&(t, pt)| (t, (pt - qv.get(t as usize).copied().unwrap_or(0.0)).max(0.0)))
                        .collect()
                }
            };
            Dist::Pairs(r.into_iter().filter(|e| e.1 > 0.0).collect())
        }
    };
    let empty = match &r {
        Dist::Pairs(v) => v.is_empty(),
        Dist::Dense(v) => v.iter().all(|&x| x <= 0.0),
    };
    Some(sampler.sample_dist(if empty { p } else { &r }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speculative_repetition_penalty_matches_plain_decoding() {
        use crate::engine::{Engine, EngineOptions, Flow};
        let dir = crate::testdir::path("draft-penalty");
        let draft = dir.join("dspark");
        crate::qwen::tiny::write(&dir, false, true).unwrap();
        crate::qwen::tiny::write_draft(&draft, 2).unwrap();
        let run = |mtp: bool, dspark: bool, penalty: f32| {
            let mut opts = EngineOptions::default();
            opts.set("device", "cpu").unwrap();
            opts.lookup = Some(false);
            opts.fast_verify = false;
            opts.mtp_fixed = true;
            opts.draft_tokens = Some(2);
            opts.mtp = mtp;
            opts.draft = dspark.then(|| draft.display().to_string());
            let mut e = Engine::load(dir.to_str().unwrap(), &opts).unwrap();
            let mut sampling = e.sampling();
            sampling.repetition_penalty = penalty;
            sampling.temperature = 0.0;
            e.set_sampling(sampling);
            e.config_mut().max_tokens = 32;
            let reply = e.complete("abc", &mut |_| Flow::Continue).unwrap();
            assert_eq!(reply.stats.drafted > 0, mtp || dspark);
            reply.tokens
        };
        let plain = run(false, false, 2.0);
        assert_ne!(plain, run(false, false, 1.0), "the fixture must exercise the penalty");
        assert_eq!(plain, run(true, false, 2.0), "MTP");
        assert_eq!(plain, run(false, true, 2.0), "DSpark");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// [`speculative_accept_dist`] with dense distributions (the whole vocabulary) keeps the
    /// target's: a dense draft, a point draft and a draft of pairs.
    #[test]
    fn dense_speculative_sampling_preserves_target() {
        let p = Dist::Dense(vec![0.5, 0.3, 0.0, 0.2]);
        let qs = [
            Dist::Dense(vec![0.1, 0.5, 0.3, 0.1]),
            Dist::point(1),
            Dist::Pairs(vec![(3, 0.6), (2, 0.4)]),
        ];
        for q in &qs {
            let mut s = Sampler::new(1.0, 0, 1.0, 11);
            let n = 300_000;
            let mut hist = [0usize; 4];
            for _ in 0..n {
                let d = s.sample_dist(q);
                let t = speculative_accept_dist(&mut s, &p, q, d).unwrap_or(d);
                hist[t as usize] += 1;
            }
            for t in 0..4u32 {
                let f = hist[t as usize] as f32 / n as f32;
                assert!((f - p.prob(t)).abs() < 0.005, "{q:?}: token {t}: {f} vs {}", p.prob(t));
            }
        }
    }

    #[test]
    fn speculative_sampling_preserves_target() {
        // Target p and a deliberately different draft q (with a token p never produces).
        let p = [(0u32, 0.5f32), (1, 0.3), (2, 0.2)];
        let q = [(1u32, 0.5f32), (3, 0.3), (0, 0.2)];
        let mut s = Sampler::new(1.0, 0, 1.0, 7);
        let n = 400_000;
        let mut hist = [0usize; 4];
        for _ in 0..n {
            let d = s.sample_from(&q);
            let t = speculative_accept(&mut s, &p, &q, d).unwrap_or(d);
            hist[t as usize] += 1;
        }
        for &(t, pt) in &p {
            let f = hist[t as usize] as f32 / n as f32;
            assert!((f - pt).abs() < 0.005, "token {t}: {f} vs {pt}");
        }
        assert_eq!(hist[3], 0);
    }

    /// Verification reproduces plain decoding only if a matmul row does not depend on how many
    /// tokens share the pass (up to the 7 rows of a 6-token draft).
    #[test]
    fn small_batch_matmuls_are_batch_invariant() {
        use crate::quant::{quantize_bf16, quantize_q4};
        let (n_out, n_in) = (70, 512);
        let mut seed = 1u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let w: Vec<u16> = (0..n_out * n_in).map(|_| (rnd().to_bits() >> 16) as u16).collect();
        let x: Vec<f32> = (0..7 * n_in).map(|_| rnd()).collect();
        let lins = [
            ("bf16", Lin::bf16(&w)),
            ("q8", Lin::q8(quantize_bf16(&w, n_out, n_in))),
            ("q4", Lin::q4(quantize_q4(&w, n_out, n_in))),
        ];
        for (name, l) in &lins {
            let mut y1 = vec![0f32; 7 * n_out];
            for (xr, yr) in x.chunks(n_in).zip(y1.chunks_mut(n_out)) {
                linear(l, n_out, n_in, xr, 1, yr);
            }
            for t in 2..=7 {
                let mut yt = vec![0f32; t * n_out];
                linear(l, n_out, n_in, &x[..t * n_in], t, &mut yt);
                let same = yt.iter().zip(&y1).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "{name}: t={t} differs from one-token matmuls");
            }
        }
    }

    /// The decode kernels stay batch-invariant past 7 tokens (for exact long drafts), GGUF
    /// k-quants included.
    #[test]
    fn long_verification_is_batch_invariant() {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        use crate::kernels::matmul_quant_multi_at;
        let (n_out, n_in) = (21, 512);
        let mut seed = 5u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let x: Vec<f32> = (0..15 * n_in).map(|_| rnd()).collect();
        let mut s2 = 9u64;
        for kind in [GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::Q2_K, GgmlType::IQ4_XS] {
            let raw = random_blocks(kind, n_out * n_in / kind.block_size(), &mut s2);
            let m = GgufMatrix::from_bytes(kind, &raw, n_out, n_in).unwrap();
            let mut y1 = vec![0f32; 15 * n_out];
            for (xr, yr) in x.chunks(n_in).zip(y1.chunks_mut(n_out)) {
                matmul_quant_multi_at(&mut [(&m, yr)], xr, 1, 15);
            }
            for t in 8..=15 {
                let mut yt = vec![0f32; t * n_out];
                matmul_quant_multi_at(&mut [(&m, &mut yt[..])], &x[..t * n_in], t, 15);
                let same = yt.iter().zip(&y1).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "{kind}: t={t} differs from one-token matmuls");
            }
        }
    }

    #[test]
    fn cost_aware_policy_prefers_long_drafts_when_verification_is_flat() {
        // Each draft accepted with probability 0.7.
        let mut seed = 3u64;
        let mut accept = |k: usize| {
            (0..k)
                .take_while(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (seed >> 33) % 10 < 7
                })
                .count()
        };
        let mut c = DraftCosts::default();
        // Verification costs 1 s whatever the length, a draft step 10 ms.
        for round in 0..400 {
            let k = 1 + round % 8;
            c.record(k, 1.0 + 0.01 * k as f64, accept(k), Some(0.01));
        }
        assert!(c.best(8).unwrap() >= 6, "{:?}", c.best(8));
        // Verification time proportional to the tokens: one draft is best.
        let mut c = DraftCosts::default();
        for round in 0..400 {
            let k = 1 + round % 8;
            c.record(k, (k + 1) as f64, accept(k), Some(0.01));
        }
        assert_eq!(c.best(8), Some(1));
    }

    #[test]
    fn greedy_accepts_only_argmax() {
        let mut s = Sampler::new(0.0, 0, 1.0, 1);
        let p = [(5u32, 1.0f32)];
        assert_eq!(speculative_accept(&mut s, &p, &[(5, 1.0)], 5), None);
        assert_eq!(speculative_accept(&mut s, &p, &[(4, 1.0)], 4), Some(5));
    }
}
