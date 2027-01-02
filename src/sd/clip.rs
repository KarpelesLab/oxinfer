//! CLIP text side of Stable Diffusion: the byte-level BPE tokenizer (`tokenizer/vocab.json` +
//! `merges.txt`, as `transformers.CLIPTokenizer`) and the text transformer (`text_encoder/`,
//! `CLIPTextModel`: pre-LN blocks, causal self-attention, final layer norm). SD 1.x uses OpenAI
//! CLIP ViT-L/14 (768 wide, quick_gelu); SD 2.x and SD-Turbo use OpenCLIP ViT-H (1024, gelu); SDXL
//! uses both ViT-L and OpenCLIP bigG (1280, gelu, with its text projection: see `xl.rs`).

mod memo;

use super::ops::{LayerNorm, Linear, Tensors, attention, attention_key_bias, gelu_slice, quick_gelu};
use crate::kernels::{add_inplace, for_chunks};
use anyhow::{Context, Result, bail};
use regex::Regex;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

pub struct ClipTokenizer {
    vocab: HashMap<String, u32>,
    /// Token strings by id (`convert_ids_to_tokens`), for compel's chunk boundaries.
    rev: Vec<String>,
    ranks: HashMap<(String, String), usize>,
    byte_enc: [char; 256],
    pat: Regex,
    pub bos: u32,
    pub eos: u32,
    pub pad: u32,
    pub max_len: usize,
}

/// GPT-2's reversible byte -> printable-character map.
fn bytes_to_unicode() -> [char; 256] {
    let mut printable: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut chars: Vec<u32> = printable.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !printable.contains(&b) {
            printable.push(b);
            chars.push(256 + n);
            n += 1;
        }
    }
    let mut map = ['\0'; 256];
    for (b, c) in printable.iter().zip(chars) {
        map[*b as usize] = char::from_u32(c).unwrap();
    }
    map
}

impl ClipTokenizer {
    pub fn load(dir: &Path) -> Result<Self> {
        let read = |n: &str| crate::fsx::read(&dir.join(n)).with_context(|| format!("tokenizer/{n}"));
        let mut ranks = HashMap::new();
        let mut merge = |a: &str, b: &str| {
            let r = ranks.len();
            ranks.entry((a.to_string(), b.to_string())).or_insert(r);
        };
        let vocab: HashMap<String, u32> = if crate::fsx::exists(&dir.join("vocab.json")) || !crate::fsx::exists(&dir.join("tokenizer.json"))
        {
            let merges = String::from_utf8(read("merges.txt")?).context("merges.txt")?;
            for line in merges.lines().filter(|l| !l.starts_with("#version") && !l.trim().is_empty()) {
                let mut it = line.split_whitespace();
                if let (Some(a), Some(b)) = (it.next(), it.next()) {
                    merge(a, b);
                }
            }
            serde_json::from_slice(&read("vocab.json")?).context("vocab.json")?
        } else {
            // A folder saved by transformers 5 has the `tokenizers` file alone: the same
            // vocabulary and merges in its BPE model (the merges as pairs, or as "a b").
            let t: serde_json::Value = serde_json::from_slice(&read("tokenizer.json")?).context("tokenizer.json")?;
            let model = &t["model"];
            if model["type"] != "BPE" {
                bail!("tokenizer.json: a {} model, not CLIP's BPE", model["type"]);
            }
            for m in model["merges"].as_array().context("tokenizer.json: no merges")? {
                let pair = match m {
                    serde_json::Value::String(s) => s.split_once(' '),
                    m => m[0].as_str().zip(m[1].as_str()),
                };
                let (a, b) = pair.context("tokenizer.json: a merge that is not a pair")?;
                merge(a, b);
            }
            serde_json::from_value(model["vocab"].clone()).context("tokenizer.json: vocab")?
        };
        let cfg: serde_json::Value = read("tokenizer_config.json")
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        let tok_str = |v: &serde_json::Value| v.as_str().map(str::to_string).or_else(|| v["content"].as_str().map(str::to_string));
        let id = |s: &str| vocab.get(s).copied().with_context(|| format!("token {s:?} not in vocab"));
        let bos = id(&tok_str(&cfg["bos_token"]).unwrap_or_else(|| "<|startoftext|>".into()))?;
        let eos = id(&tok_str(&cfg["eos_token"]).unwrap_or_else(|| "<|endoftext|>".into()))?;
        // SD 1.x pads with <|endoftext|>, SD 2.x with "!".
        let pad = match tok_str(&cfg["pad_token"]) {
            Some(p) => id(&p)?,
            None => eos,
        };
        // (Room for the start and end markers.)
        let max_len = cfg["model_max_length"].as_u64().filter(|&n| (2..=1024).contains(&n)).unwrap_or(77) as usize;
        // The ids index a table of names here and the encoder's embedding rows: no more than
        // there are tokens.
        if let Some(&m) = vocab.values().max()
            && m as usize >= vocab.len()
        {
            bail!("vocab.json: token id {m} for a vocabulary of {}", vocab.len());
        }
        let mut rev = vec![String::new(); vocab.len()];
        for (t, &i) in &vocab {
            rev[i as usize] = t.clone();
        }
        let pat = Regex::new(r"(?i)<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+")?;
        Ok(Self {
            vocab,
            rev,
            ranks,
            byte_enc: bytes_to_unicode(),
            pat,
            bos,
            eos,
            pad,
            max_len,
        })
    }

    fn bpe(&self, token: &str) -> Vec<String> {
        let mut word: Vec<String> = token.chars().map(|c| c.to_string()).collect();
        if let Some(last) = word.last_mut() {
            last.push_str("</w>");
        }
        loop {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..word.len().saturating_sub(1) {
                if let Some(&r) = self.ranks.get(&(word[i].clone(), word[i + 1].clone()))
                    && best.is_none_or(|(br, _)| r < br)
                {
                    best = Some((r, i));
                }
            }
            let Some((_, i0)) = best else { break };
            let (a, b) = (word[i0].clone(), word[i0 + 1].clone());
            let mut merged = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == a && word[i + 1] == b {
                    merged.push(format!("{a}{b}"));
                    i += 2;
                } else {
                    merged.push(word[i].clone());
                    i += 1;
                }
            }
            word = merged;
        }
        word
    }

    /// Refuses this tokenizer for an encoder of `rows` token embeddings and `positions`
    /// position embeddings when its ids or its length go past them.
    pub fn check_tables(&self, rows: usize, positions: usize) -> Result<()> {
        if self.rev.len() > rows {
            bail!("the CLIP tokenizer has {} tokens, its text encoder embeds {rows}", self.rev.len());
        }
        if self.max_len > positions {
            bail!(
                "the CLIP tokenizer's model_max_length {} is past the text encoder's {positions} positions",
                self.max_len
            );
        }
        Ok(())
    }

    /// Token ids for `text` without the start / end markers, truncation or padding (what
    /// `CLIPTokenizer` gives between `<bos>` and `<eos>`).
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        let clean = text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
        let mut ids = Vec::new();
        for m in self.pat.find_iter(&clean) {
            let mapped: String = m.as_str().bytes().map(|b| self.byte_enc[b as usize]).collect();
            for piece in self.bpe(&mapped) {
                if let Some(&id) = self.vocab.get(&piece) {
                    ids.push(id);
                }
            }
        }
        ids
    }

    /// Token ids for `text`, framed as `<bos> ... <eos>` and padded to `max_len`.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = vec![self.bos];
        ids.extend(self.tokenize(text));
        ids.truncate(self.max_len - 1);
        ids.push(self.eos);
        ids.resize(self.max_len, self.pad);
        ids
    }

    /// The vocabulary string of token `id` (`"cat</w>"`; empty for an unknown id).
    pub fn token_str(&self, id: u32) -> &str {
        self.rev.get(id as usize).map_or("", String::as_str)
    }
}

enum Act {
    Gelu,
    QuickGelu,
}

impl Act {
    /// OpenCLIP ViT-H applies GELU to 77 x 4096 values in every block.
    /// Distribute long activations over the pool.
    fn apply(&self, x: &mut [f32]) {
        for_chunks(x, 1024, x.len() >= 4096, |_, chunk| match self {
            Self::Gelu => gelu_slice(chunk),
            Self::QuickGelu => chunk.iter_mut().for_each(|v| *v = quick_gelu(*v)),
        });
    }
}

struct Layer {
    ln1: LayerNorm,
    q: Arc<Linear>,
    k: Arc<Linear>,
    v: Arc<Linear>,
    o: Arc<Linear>,
    ln2: LayerNorm,
    fc1: Arc<Linear>,
    fc2: Arc<Linear>,
}

/// Token embedding rows, kept in their stored precision (fp16 bits or f32).
pub(super) enum Table {
    F16(Vec<u16>),
    F32(Vec<f32>),
}

pub struct ClipText {
    memo: memo::Memo,
    tok: Arc<Table>,
    pos: Vec<f32>,
    layers: Vec<Layer>,
    final_ln: LayerNorm,
    act: Act,
    heads: usize,
    pub hidden: usize,
    /// `text_projection` of a `CLIPTextModelWithProjection` (SDXL's second encoder).
    proj: Option<Arc<Linear>>,
    /// Whole encoder passes on the device (see [`ClipText::set_device_passes`]).
    device_passes: std::sync::atomic::AtomicBool,
    pub(super) gpu: std::sync::Mutex<Option<Box<dyn crate::gpu::dit::ClipSession>>>,
}

/// Whether CLIP text encoders run whole device passes unless told otherwise
/// (`OXINFER_CLIP_DEVICE_PASS=0` turns them off).
pub(crate) fn device_passes_default() -> bool {
    std::env::var("OXINFER_CLIP_DEVICE_PASS").map_or(true, |v| v != "0")
}

impl ClipText {
    /// `dir` holds `config.json`; `t` is the opened weight file (with any LoRA updates attached).
    pub fn load(dir: &Path, t: Tensors) -> Result<Self> {
        let cfg: serde_json::Value = crate::config::read_config(&dir.join("config.json"))?;
        Self::from_config(&cfg, t)
    }

    /// A CLIP encoder embedded in a composite checkpoint, e.g. CLIPSeg.
    pub(crate) fn from_config(cfg: &serde_json::Value, t: Tensors) -> Result<Self> {
        let hidden = cfg["hidden_size"].as_u64().context("hidden_size")? as usize;
        let heads = cfg["num_attention_heads"].as_u64().context("num_attention_heads")? as usize;
        let n_layers = cfg["num_hidden_layers"].as_u64().context("num_hidden_layers")? as usize;
        let eps = cfg["layer_norm_eps"].as_f64().unwrap_or(1e-5) as f32;
        let act = match cfg["hidden_act"].as_str().unwrap_or("quick_gelu") {
            "quick_gelu" => Act::QuickGelu,
            "gelu" => Act::Gelu,
            other => bail!("text encoder activation {other} is not supported"),
        };
        // transformers 5 saves a `CLIPTextModel` without the `text_model.` level its files had
        // before (recent diffusers conversions: `text_encoder/` of alwyabdl/WAI_Illustrious_v170).
        let p = if !t.has("text_model.embeddings.token_embedding.weight") && t.has("embeddings.token_embedding.weight") {
            ""
        } else {
            "text_model."
        };
        let te = format!("{p}embeddings.token_embedding.weight");
        let tok = t.shared_table(&te, || {
            Ok(match t.f16_bits(&te)? {
                Some(bits) => Table::F16(bits),
                None => Table::F32(t.f32(&te)?),
            })
        })?;
        let pos = t.f32(&format!("{p}embeddings.position_embedding.weight"))?;
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let lp = format!("{p}encoder.layers.{l}.");
            layers.push(Layer {
                ln1: LayerNorm::load(&t, &format!("{lp}layer_norm1"), eps)?,
                q: t.shared_linear(&format!("{lp}self_attn.q_proj"))?,
                k: t.shared_linear(&format!("{lp}self_attn.k_proj"))?,
                v: t.shared_linear(&format!("{lp}self_attn.v_proj"))?,
                o: t.shared_linear(&format!("{lp}self_attn.out_proj"))?,
                ln2: LayerNorm::load(&t, &format!("{lp}layer_norm2"), eps)?,
                fc1: t.shared_linear(&format!("{lp}mlp.fc1"))?,
                fc2: t.shared_linear(&format!("{lp}mlp.fc2"))?,
            });
        }
        let final_ln = LayerNorm::load(&t, &format!("{p}final_layer_norm"), eps)?;
        let proj = if t.has("text_projection.weight") {
            Some(t.shared_linear("text_projection")?)
        } else {
            None
        };
        // The config's widths against the weights' (the passes slice rows of `hidden`).
        if heads == 0 || !hidden.is_multiple_of(heads) {
            bail!("CLIP config: {heads} heads for a width of {hidden}");
        }
        let rows = |v: usize| v > 0 && v.is_multiple_of(hidden);
        let tok_len = match &*tok {
            Table::F16(b) => b.len(),
            Table::F32(f) => f.len(),
        };
        if !rows(tok_len) || !rows(pos.len()) || final_ln.width() != hidden {
            bail!("CLIP config: hidden_size {hidden} is not the embeddings' width");
        }
        for (i, l) in layers.iter().enumerate() {
            for (n, d) in [("q", &l.q), ("k", &l.k), ("v", &l.v), ("o", &l.o)] {
                d.expect(&format!("layer {i} {n}"), hidden, hidden)?;
            }
            l.fc1.expect(&format!("layer {i} fc1"), hidden, l.fc1.n_out)?;
            l.fc2.expect(&format!("layer {i} fc2"), l.fc1.n_out, hidden)?;
            if l.ln1.width() != hidden || l.ln2.width() != hidden {
                bail!("CLIP layer {i}: norms of another width than {hidden}");
            }
        }
        if let Some(p) = &proj {
            p.expect("text_projection", hidden, p.n_out)?;
        }
        Ok(Self {
            memo: Default::default(),
            tok,
            pos,
            layers,
            final_ln,
            act,
            heads,
            hidden,
            proj,
            device_passes: std::sync::atomic::AtomicBool::new(device_passes_default()),
            gpu: std::sync::Mutex::new(None),
        })
    }

    /// Refuses a tokenizer whose ids or length this encoder has no embedding for (the token
    /// table's rows, the position table's).
    pub fn check_tokenizer(&self, tok: &ClipTokenizer) -> Result<()> {
        let rows = match &*self.tok {
            Table::F16(b) => b.len(),
            Table::F32(f) => f.len(),
        };
        tok.check_tables(rows / self.hidden, self.pos.len() / self.hidden)
    }

    /// Last hidden state (after the final layer norm) for `ids`: `[ids.len(), hidden]`.
    pub fn forward(&self, ids: &[u32]) -> Vec<f32> {
        self.forward_prompt(ids, false, 1)
    }

    pub(super) fn depth(&self) -> usize {
        self.layers.len()
    }

    pub(super) fn forward_prompt(&self, ids: &[u32], empty: bool, clip_skip: usize) -> Vec<f32> {
        self.memo
            .encode(ids, empty, false, clip_skip, self.device_passes(), || {
                let t = ids.len();
                let mut x = self.embed(ids);
                let depth = self.depth() - (clip_skip - 1);
                if let Some(states) = self.forward_device(&x, t, false, depth) {
                    return (states, true);
                }
                for l in &self.layers[..depth] {
                    self.layer(l, &mut x, t);
                }
                ((self.final_ln.forward(&x, t), Vec::new()), false)
            })
            .0
    }

    pub(super) fn set_cache(&mut self, capacity: Option<usize>) {
        self.memo.configure(capacity);
    }

    pub(super) fn cache_capacity(&self) -> Option<usize> {
        self.memo.capacity()
    }

    /// What SDXL conditions on: the penultimate hidden state (`hidden_states[-2]`, before the
    /// last layer and the final layer norm; `[ids.len(), hidden]`) and the pooled embedding (the
    /// final hidden state at the end-of-text token, through `text_projection` when the model
    /// has one, as `CLIPTextModelWithProjection.text_embeds`).
    pub fn forward_penultimate(&self, ids: &[u32]) -> (Vec<f32>, Vec<f32>) {
        self.penultimate_prompt(ids, false)
    }

    pub(super) fn penultimate_prompt(&self, ids: &[u32], empty: bool) -> (Vec<f32>, Vec<f32>) {
        self.memo
            .encode(ids, empty, true, 1, self.device_passes(), || self.penultimate(ids))
    }

    fn penultimate(&self, ids: &[u32]) -> ((Vec<f32>, Vec<f32>), bool) {
        let (t, h) = (ids.len(), self.hidden);
        let mut x = self.embed(ids);
        // The end-of-text token has the highest id: its first position (transformers' argmax).
        let eos = (0..t).rev().max_by_key(|&i| ids[i]).unwrap_or(0);
        let (penultimate, pooled, device) = match self.forward_device(&x, t, true, self.depth()) {
            Some((y, pen)) => (pen, y[eos * h..(eos + 1) * h].to_vec(), true),
            None => {
                let n = self.layers.len();
                for l in &self.layers[..n.saturating_sub(1)] {
                    self.layer(l, &mut x, t);
                }
                let penultimate = x.clone();
                if let Some(l) = self.layers.last() {
                    self.layer(l, &mut x, t);
                }
                (penultimate, self.final_ln.forward(&x[eos * h..(eos + 1) * h], 1), false)
            }
        };
        let pooled = match &self.proj {
            Some(p) => p.forward(&pooled, 1),
            None => pooled,
        };
        ((penultimate, pooled), device)
    }

    /// The last hidden state (after the final layer norm) or, with `penultimate`, the
    /// penultimate one (`hidden_states[-2]`) for `ids`, with the keys whose `mask` entry is false
    /// hidden from every query (transformers' `attention_mask`, on top of the causal mask):
    /// `[ids.len(), hidden]`. Without a mask, or with an all-true one, this is
    /// [`ClipText::forward`] / [`ClipText::forward_penultimate`].
    pub fn hidden_states(&self, ids: &[u32], mask: Option<&[bool]>, penultimate: bool) -> Vec<f32> {
        self.hidden_states_skip(ids, mask, penultimate, 1)
    }

    pub(super) fn hidden_states_skip(&self, ids: &[u32], mask: Option<&[bool]>, penultimate: bool, clip_skip: usize) -> Vec<f32> {
        let Some(mask) = mask.filter(|m| m.iter().any(|&k| !k)) else {
            return if penultimate {
                self.forward_penultimate(ids).0
            } else {
                self.forward_prompt(ids, false, clip_skip)
            };
        };
        assert_eq!(mask.len(), ids.len(), "one mask entry per token");
        let t = ids.len();
        // An additive score bias per key: 0 where attended, far below any score where masked.
        let kb: Vec<f32> = mask.iter().map(|&k| if k { 0.0 } else { -1e30 }).collect();
        let mut x = self.embed(ids);
        let n = self.layers.len() - (clip_skip - 1) - usize::from(penultimate && !self.layers.is_empty());
        for l in &self.layers[..n] {
            self.layer_masked(l, &mut x, t, Some(&kb));
        }
        if penultimate { x } else { self.final_ln.forward(&x, t) }
    }

    /// Width of the pooled embedding of [`ClipText::forward_penultimate`].
    pub fn pooled_dim(&self) -> usize {
        self.proj.as_ref().map_or(self.hidden, |p| p.n_out)
    }

    /// Run the encoder as a single pass on CUDA or Metal when supported.
    /// The default is on unless `OXINFER_CLIP_DEVICE_PASS=0`. Other cases run layer by layer.
    pub fn set_device_passes(&self, on: bool) {
        self.device_passes.store(on, std::sync::atomic::Ordering::Relaxed);
        if !on {
            *self.gpu.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }

    pub(super) fn device_passes(&self) -> bool {
        self.device_passes.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The selected layers and the final norm as one device pass over the embeddings `x`: the final
    /// hidden state (`[t, hidden]`) and with `pen` the penultimate one; None when the device has
    /// no CLIP plan or declines.
    fn forward_device(&self, x: &[f32], t: usize, pen: bool, depth: usize) -> Option<(Vec<f32>, Vec<f32>)> {
        use crate::gpu::dit::{ClipBlock, ClipModel};
        if !self.device_passes() || self.layers.is_empty() {
            return None;
        }
        let be = crate::gpu::active()?;
        // The session before the weights: a backend without CLIP passes is not sent them here.
        let mut sess = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        if sess.is_none() {
            *sess = Some(be.clip_session()?);
        }
        fn lin(l: &Linear) -> Option<crate::gpu::dit::Lin<'_>> {
            let u = l.plan_lin()?;
            Some(crate::gpu::dit::Lin {
                w: u.w,
                dev: u.dev,
                n_out: u.n_out,
                n_in: u.n_in,
                bias: u.bias,
                side: None,
                side_gains: Vec::new(),
                rot: None,
            })
        }
        let mut blocks = Vec::with_capacity(depth);
        for l in &self.layers[..depth] {
            let (n1, n2) = (l.ln1.params(), l.ln2.params());
            blocks.push(ClipBlock {
                ln1: [n1.0, n1.1],
                q: lin(&l.q)?,
                k: lin(&l.k)?,
                v: lin(&l.v)?,
                o: lin(&l.o)?,
                ln2: [n2.0, n2.1],
                fc1: lin(&l.fc1)?,
                fc2: lin(&l.fc2)?,
            });
        }
        let fln = self.final_ln.params();
        let m = ClipModel {
            dim: self.hidden,
            heads: self.heads,
            eps: fln.2,
            gelu: matches!(self.act, Act::Gelu),
            blocks,
            final_ln: [fln.0, fln.1],
        };
        if self.layers.iter().any(|l| l.ln1.params().2 != m.eps || l.ln2.params().2 != m.eps) {
            return None;
        }
        let (mut out, mut p) = (Vec::new(), Vec::new());
        sess.as_mut()?
            .forward(&m, x, t, pen.then_some(&mut p), &mut out)
            .then_some((out, p))
    }

    /// Token plus position embeddings: `[ids.len(), hidden]`.
    fn embed(&self, ids: &[u32]) -> Vec<f32> {
        let (t, h) = (ids.len(), self.hidden);
        let mut x = vec![0f32; t * h];
        for_chunks(&mut x, h, false, |i, r| {
            let id = ids[i] as usize;
            match &*self.tok {
                Table::F16(b) => {
                    for (o, &v) in r.iter_mut().zip(&b[id * h..(id + 1) * h]) {
                        *o = half::f16::from_bits(v).to_f32();
                    }
                }
                Table::F32(f) => r.copy_from_slice(&f[id * h..(id + 1) * h]),
            }
            for (o, &p) in r.iter_mut().zip(&self.pos[i * h..(i + 1) * h]) {
                *o += p;
            }
        });
        x
    }

    /// One pre-LN block, in place.
    fn layer(&self, l: &Layer, x: &mut [f32], t: usize) {
        self.layer_masked(l, x, t, None);
    }

    /// [`ClipText::layer`] with an additive bias on each key's scores (`key_bias`, one per token).
    fn layer_masked(&self, l: &Layer, x: &mut [f32], t: usize, key_bias: Option<&[f32]>) {
        let h = self.hidden;
        let y = l.ln1.forward(x, t);
        let [q, k, v] = Linear::projections([&l.q, &l.k, &l.v], &y, t);
        let a = match key_bias {
            Some(kb) => attention_key_bias(&q, &k, &v, t, self.heads, h / self.heads, kb),
            None => attention(&q, &k, &v, t, t, self.heads, h / self.heads, true),
        };
        add_inplace(x, &l.o.forward(&a, t));
        let y = l.ln2.forward(x, t);
        let mut m = l.fc1.forward(&y, t);
        self.act.apply(&mut m);
        add_inplace(x, &l.fc2.forward(&m, t));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sd::ops::gelu_erf;

    #[test]
    fn activations_match_scalar_for_short_and_partial_chunks() {
        let x = crate::sd::ops::Rng::new(478).normals(8197);
        for (act, f) in [(Act::Gelu, gelu_erf as fn(f32) -> f32), (Act::QuickGelu, quick_gelu)] {
            for n in [17, 1025, 4096, x.len()] {
                let mut y = x[..n].to_vec();
                act.apply(&mut y);
                for (got, &v) in y.iter().zip(&x) {
                    assert_eq!(got.to_bits(), f(v).to_bits());
                }
            }
        }
    }
}

#[test]
fn clip_skip_normalizes_the_selected_layer_and_keys_the_cache() -> anyhow::Result<()> {
    crate::gpu::on_cpu(|| {
        let dir = crate::testdir::TestDir::new("clip-skip");
        super::tiny::write_pipeline(&dir)?;
        super::tiny::write_deep_clip(&dir)?;
        let mut pipe = super::Pipeline::load(&dir)?;
        pipe.set_clip_cache(8);
        let text = &pipe.text;
        let ids = pipe.tokenizer.encode("a cat");
        let normal = text.forward(&ids);
        let pen = text.forward_penultimate(&ids).0;
        let expected = text.final_ln.forward(&pen, ids.len());
        let skip = text.forward_prompt(&ids, false, 2);
        assert_eq!(skip, expected);
        assert!(skip != normal);
        assert!(text.forward_prompt(&ids, false, 3) != skip);
        assert_eq!(normal, text.forward(&ids));
        let mut mask = vec![true; ids.len()];
        mask[1] = false;
        let masked_pen = text.hidden_states(&ids, Some(&mask), true);
        let masked = text.hidden_states_skip(&ids, Some(&mask), false, 2);
        assert!(masked != skip);
        assert_eq!(masked, text.final_ln.forward(&masked_pen, ids.len()));
        Ok(())
    })
}
