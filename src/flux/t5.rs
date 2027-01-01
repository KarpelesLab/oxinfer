//! The T5 v1.1 encoder (transformers `T5EncoderModel`), FLUX's main text encoder (T5-XXL:
//! 24 blocks, width 4096, 64 heads of 64, gated-GELU feed-forward of 10240): RMS norms, no
//! attention scaling, and a learned relative-position bias (32 buckets, max distance 128)
//! computed once from the first block and shared by all; umT5 (`UMT5EncoderModel`: Wan's and
//! LongCat-Video's text encoder) is the same encoder with a bias table per block. The tokenizer
//! is the SentencePiece
//! `tokenizer.json` through `crate::tokenizer` (or one built from `spiece.model`, see
//! [`super::spiece`]); prompts are padded to a fixed length with `<pad>`, attended like any token
//! as diffusers runs FLUX ([`T5Encoder::encode`]), or masked out of every attention as it runs
//! Chroma ([`T5Encoder::encode_masked`]).

use super::weights::{Dense, Loader, forward_many};
use crate::kernels::{add_inplace, for_chunks, gelu_tanh};
use crate::model::Quant;
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};
use std::path::Path;

struct Block<'a> {
    ln1: Vec<f32>,
    qkv: Vec<Dense<'a>>,
    o: Dense<'a>,
    ln2: Vec<f32>,
    /// wi_0 (GELU gate), wi_1.
    wi: Vec<Dense<'a>>,
    wo: Dense<'a>,
}

pub struct T5Encoder {
    pub d_model: usize,
    pub heads: usize,
    pub d_kv: usize,
    eps: f32,
    num_buckets: usize,
    max_distance: usize,
    /// `[num_buckets, heads]`: one table shared by the blocks (T5), or one per block (umT5).
    rel_bias: Vec<Vec<f32>>,
    final_ln: Vec<f32>,
    blocks: Vec<Block<'static>>,
    tokenizer: crate::tokenizer::Tokenizer,
    pub pad_id: u32,
    pub eos_id: u32,
    embed: &'static str,
    embed_dtype: String,
    /// Rows of the token embedding.
    vocab: usize,
    pub weight_bytes: usize,
    /// Whole encoder passes on the device (see [`Self::set_device_passes`]).
    device_passes: std::sync::atomic::AtomicBool,
    gpu: std::sync::Mutex<Option<Box<dyn crate::gpu::dit::T5Session>>>,
    // Declared last: dropped after every layer borrowing it.
    files: Box<ModelFiles>,
}

impl T5Encoder {
    /// `dir` is the `text_encoder_2/` folder (config + weights) or a llama.cpp `t5encoder` GGUF
    /// file (e.g. city96/t5-v1_1-xxl-encoder-gguf), `tok_dir` the tokenizer folder (`tokenizer.json`).
    pub fn load(dir: &Path, tok_dir: &Path, quant: Quant) -> Result<Self> {
        let cfg: serde_json::Value = if crate::gguf::is_gguf(dir) {
            gguf_config(dir)?
        } else {
            crate::config::read_config(&dir.join("config.json"))?
        };
        let u = |k: &str| cfg[k].as_u64().map(|v| v as usize).with_context(|| format!("T5 config: {k}"));
        let (d_model, heads, d_kv, n_layers) = (u("d_model")?, u("num_heads")?, u("d_kv")?, u("num_layers")?);
        if cfg["feed_forward_proj"].as_str() != Some("gated-gelu") {
            bail!("T5 feed_forward_proj {} is not supported (gated-gelu is)", cfg["feed_forward_proj"]);
        }
        let files = Box::new(ModelFiles::open(dir, cfg!(target_arch = "wasm32"))?);
        // SAFETY: as in FluxTransformer::load (field order drops the layers first).
        let fs: &'static ModelFiles = unsafe { &*(files.as_ref() as *const ModelFiles) };
        let ld = Loader { files: fs, quant };
        let mut blocks = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("encoder.block.{i}.layer");
            blocks.push(Block {
                ln1: ld.f32(&format!("{p}.0.layer_norm.weight"))?,
                qkv: ["q", "k", "v"]
                    .iter()
                    .map(|x| ld.dense(&format!("{p}.0.SelfAttention.{x}"), true))
                    .collect::<Result<_>>()?,
                o: ld.dense(&format!("{p}.0.SelfAttention.o"), true)?,
                ln2: ld.f32(&format!("{p}.1.layer_norm.weight"))?,
                wi: ["wi_0", "wi_1"]
                    .iter()
                    .map(|x| ld.dense(&format!("{p}.1.DenseReluDense.{x}"), true))
                    .collect::<Result<_>>()?,
                wo: ld.dense(&format!("{p}.1.DenseReluDense.wo"), true)?,
            });
        }
        let embed = ["shared.weight", "encoder.embed_tokens.weight"]
            .into_iter()
            .find(|n| fs.has(n))
            .context("T5: no token embedding (shared.weight)")?;
        let embed_dtype = fs.info(embed).unwrap().dtype.clone();
        let tokenizer = super::spiece::load_t5_tokenizer(tok_dir).context("T5 tokenizer")?;
        let pad_id = cfg["pad_token_id"].as_u64().unwrap_or(0) as u32;
        let eos_id = cfg["eos_token_id"].as_u64().unwrap_or(1) as u32;
        let bias_name = |i: usize| format!("encoder.block.{i}.layer.0.SelfAttention.relative_attention_bias.weight");
        let rel_bias = if n_layers > 1 && fs.has(&bias_name(1)) {
            (0..n_layers).map(|i| ld.f32(&bias_name(i))).collect::<Result<Vec<_>>>()?
        } else {
            vec![ld.f32(&bias_name(0))?]
        };
        // The config's widths against the weights' (the passes slice rows of them).
        let inner = heads.checked_mul(d_kv).filter(|&n| n > 0 && d_model > 0);
        let Some(inner) = inner else {
            bail!("T5 config: {heads} heads of {d_kv} for a width of {d_model}");
        };
        let num_buckets = cfg["relative_attention_num_buckets"].as_u64().unwrap_or(32) as usize;
        if !(4..=1 << 16).contains(&num_buckets) || rel_bias.iter().any(|b| b.len() != num_buckets * heads) {
            bail!("T5 config: {num_buckets} position buckets for {heads} heads, against the weights");
        }
        let final_ln = ld.f32("encoder.final_layer_norm.weight")?;
        let vocab = fs.info(embed).map_or(0, |i| i.shape.iter().product::<usize>() / d_model);
        if final_ln.len() != d_model || fs.info(embed).is_none_or(|i| i.shape.iter().product::<usize>() % d_model != 0) {
            bail!("T5 config: d_model {d_model} is not the weights' width");
        }
        if pad_id as usize >= vocab || eos_id as usize >= vocab {
            bail!("T5 config: pad / end token {pad_id} / {eos_id} past the {vocab} embeddings");
        }
        for (i, b) in blocks.iter().enumerate() {
            for (n, l) in ["q", "k", "v"].iter().zip(&b.qkv) {
                l.expect(&format!("T5 block {i} {n}"), d_model, inner)?;
            }
            b.o.expect(&format!("T5 block {i} o"), inner, d_model)?;
            let ff = b.wi[0].n_out;
            for l in &b.wi {
                l.expect(&format!("T5 block {i} wi"), d_model, ff)?;
            }
            b.wo.expect(&format!("T5 block {i} wo"), ff, d_model)?;
            if b.ln1.len() != d_model || b.ln2.len() != d_model {
                bail!("T5 block {i}: norms of another width than {d_model}");
            }
        }
        let weight_bytes = blocks
            .iter()
            .flat_map(|b| b.qkv.iter().chain(&b.wi).chain([&b.o, &b.wo]))
            .map(|l| l.bytes())
            .sum();
        Ok(Self {
            d_model,
            heads,
            d_kv,
            eps: cfg["layer_norm_epsilon"].as_f64().unwrap_or(1e-6) as f32,
            num_buckets,
            max_distance: cfg["relative_attention_max_distance"].as_u64().unwrap_or(128) as usize,
            rel_bias,
            final_ln,
            blocks,
            tokenizer,
            pad_id,
            eos_id,
            embed,
            embed_dtype,
            vocab,
            weight_bytes,
            device_passes: std::sync::atomic::AtomicBool::new(device_passes_default()),
            gpu: std::sync::Mutex::new(None),
            files,
        })
    }

    /// Token ids of `text`: `</s>`-terminated, truncated and padded with `<pad>` to `len`
    /// (diffusers `padding="max_length", truncation=True`).
    pub fn tokenize(&self, text: &str, len: usize) -> Result<Vec<u32>> {
        Ok(self.tokenize_counted(text, len)?.0)
    }

    /// [`Self::tokenize`], and how many of the ids are the prompt's (`</s>` included; the rest
    /// is padding): the tokenizer's attention mask is 1 for those.
    pub fn tokenize_counted(&self, text: &str, len: usize) -> Result<(Vec<u32>, usize)> {
        let enc = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!("T5 tokenizer: {e}"))?;
        if len == 0 {
            bail!("T5: a sequence length of 0");
        }
        let mut ids = enc.get_ids().to_vec();
        if ids.len() > len {
            ids.truncate(len - 1);
            ids.push(self.eos_id);
        }
        let n = ids.len();
        ids.resize(len, self.pad_id);
        Ok((ids, n))
    }

    fn embed_row(&self, id: u32, out: &mut [f32]) -> Result<()> {
        let d = self.d_model;
        let b = self.files.bytes(self.embed)?;
        let id = id as usize;
        // (The tokenizer's ids are its file's: no more than the embedding's rows.)
        if id >= self.vocab {
            bail!("T5: token {id} past the {} embeddings", self.vocab);
        }
        if let Some(g) = self.files.ggml(self.embed) {
            let (kind, b) = g?;
            let rb = kind.row_bytes(d);
            crate::ggml::dequantize_row(kind, &b[id * rb..(id + 1) * rb], out);
            return Ok(());
        }
        match self.embed_dtype.as_str() {
            "BF16" => {
                for (o, c) in out.iter_mut().zip(b[id * d * 2..(id + 1) * d * 2].as_chunks::<2>().0) {
                    *o = f32::from_bits((u16::from_le_bytes(*c) as u32) << 16);
                }
            }
            "F16" => {
                for (o, c) in out.iter_mut().zip(b[id * d * 2..(id + 1) * d * 2].as_chunks::<2>().0) {
                    *o = half::f16::from_le_bytes(*c).to_f32();
                }
            }
            "F32" => {
                for (o, c) in out.iter_mut().zip(b[id * d * 4..(id + 1) * d * 4].as_chunks::<4>().0) {
                    *o = f32::from_le_bytes(*c);
                }
            }
            t => bail!("T5 embedding dtype {t} is not supported"),
        }
        Ok(())
    }

    fn bucket(&self, rel: i64) -> usize {
        relative_bucket(rel, self.num_buckets, self.max_distance)
    }

    /// Whether encodes run as one device pass where the device has a T5 plan (Metal with
    /// matrix units or SIMD-group matrices, unless `OXINFER_T5_DEVICE_PASS=0`), else block by block with
    /// the matmuls on the device and the rest on the CPU.
    pub fn set_device_passes(&self, on: bool) {
        self.device_passes.store(on, std::sync::atomic::Ordering::Relaxed);
        if !on {
            self.release_device();
        }
    }

    /// Drops the device session's buffers (made again on the next device pass).
    pub fn release_device(&self) {
        *self.gpu.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// With `on`, the weights go to the device for each matmul and leave it right after instead
    /// of staying there between encodes: for a device whose memory the model run after the
    /// encoder needs (see `Lin::set_transient_device`).
    pub fn set_transient_device(&self, on: bool) {
        for b in &self.blocks {
            for l in b.qkv.iter().chain(&b.wi).chain([&b.o, &b.wo]) {
                l.w.set_transient_device(on);
            }
        }
    }

    /// [`Self::forward`] as one device pass over the embeddings `h`; None when the device has no
    /// T5 plan or declines (an unsupported shape or weight format).
    fn forward_device(&self, h: &[f32], t: usize) -> Option<Vec<f32>> {
        use crate::gpu::dit::{T5Block, T5Model};
        if !self.device_passes.load(std::sync::atomic::Ordering::Relaxed) || self.d_kv != 64 || self.rel_bias.len() != 1 {
            return None;
        }
        let be = crate::gpu::active()?;
        // Weights that only visit the device (`set_transient_device`) are not pinned there by a
        // plan, and the session comes before the weights: a backend without T5 passes would
        // otherwise receive T5-XXL's 9.3 GB for nothing and keep them, which on a 16 GB card
        // leaves the transformer run after the encoder without its device copies.
        if self.blocks.iter().any(|b| b.o.w.is_transient()) {
            return None;
        }
        let mut sess = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        if sess.is_none() {
            *sess = Some(be.t5_session()?);
        }
        let lin = crate::flux::transformer::dit_lin;
        let mut blocks = Vec::with_capacity(self.blocks.len());
        for b in &self.blocks {
            blocks.push(T5Block {
                ln1: &b.ln1,
                q: lin(&b.qkv[0])?,
                k: lin(&b.qkv[1])?,
                v: lin(&b.qkv[2])?,
                o: lin(&b.o)?,
                ln2: &b.ln2,
                wi: [lin(&b.wi[0])?, lin(&b.wi[1])?],
                wo: lin(&b.wo)?,
            });
        }
        let m = T5Model {
            dim: self.d_model,
            heads: self.heads,
            d_kv: self.d_kv,
            eps: self.eps,
            blocks,
            final_ln: &self.final_ln,
        };
        // The bias per head over key - query in -(t-1)..t.
        let nh = self.heads;
        let tb = 2 * t - 1;
        let mut bias = vec![0f32; nh * tb];
        for r in 0..tb {
            let bk = self.bucket(r as i64 - (t as i64 - 1));
            for hh in 0..nh {
                bias[hh * tb + r] = self.rel_bias[0][bk * nh + hh];
            }
        }
        let _t = crate::prof::start(crate::prof::Cat::Matmul);
        let mut out = Vec::new();
        sess.as_mut()?.forward(&m, h, t, &bias, &mut out).then_some(out)
    }

    /// The last hidden state (after the final norm) for `ids`: `[ids.len(), d_model]`.
    pub fn forward(&self, ids: &[u32]) -> Result<Vec<f32>> {
        self.forward_masked(ids, ids.len())
    }

    /// [`Self::forward`] with an attention mask that is 1 for the first `valid` tokens and 0 for
    /// the rest (transformers' `attention_mask`): no token attends to the masked ones, in any
    /// block. The states of the masked positions are still computed (from the unmasked tokens)
    /// and returned. Runs block by block (the device's whole-encoder plan has no mask).
    pub fn forward_masked(&self, ids: &[u32], valid: usize) -> Result<Vec<f32>> {
        Ok(self.forward_masked_many(&[(ids, valid)])?.pop().unwrap_or_default())
    }

    /// [`Self::forward_masked`] of several sequences of one length (a prompt and its negative
    /// prompt), each `(ids, valid)`: the same states as one at a time. Block by block, every
    /// matmul covers all the sequences (one pass over a layer's weights, and one visit to a
    /// device that does not keep them, see [`Self::set_transient_device`]: most of an encode's
    /// time there) and the attention runs per sequence.
    pub fn forward_masked_many(&self, seqs: &[(&[u32], usize)]) -> Result<Vec<Vec<f32>>> {
        let Some(&(first, _)) = seqs.first() else {
            return Ok(Vec::new());
        };
        let (t, d, n) = (first.len(), self.d_model, seqs.len());
        if t == 0 || seqs.iter().any(|s| s.0.len() != t) {
            bail!("T5: sequences of different lengths in one batch");
        }
        let valid: Vec<usize> = seqs.iter().map(|s| s.1.min(t)).collect();
        if valid.contains(&0) {
            bail!("T5: an attention mask without any token");
        }
        let mut h = vec![0f32; n * t * d];
        for (s, (ids, _)) in seqs.iter().enumerate() {
            for (i, &id) in ids.iter().enumerate() {
                self.embed_row(id, &mut h[(s * t + i) * d..(s * t + i + 1) * d])?;
            }
        }
        // The device's whole-encoder plan, a sequence at a time.
        if valid.iter().all(|&v| v == t)
            && let Some(ys) = h.chunks(t * d).map(|x| self.forward_device(x, t)).collect::<Option<Vec<_>>>()
        {
            return Ok(ys);
        }
        // bias[head][q][k], per sequence (its mask).
        let (nh, dk) = (self.heads, self.d_kv);
        let buckets: Vec<usize> = (0..t * t).map(|p| self.bucket((p % t) as i64 - (p / t) as i64)).collect();
        let fill = |bias: &mut [f32], table: &[f32], valid: usize| {
            for_chunks(bias, t * t, true, |hh, b| {
                for (p, (o, &bk)) in b.iter_mut().zip(&buckets).enumerate() {
                    // A masked key: transformers adds the most negative float to its scores.
                    *o = if p % t < valid { table[bk * nh + hh] } else { f32::NEG_INFINITY };
                }
            });
        };
        let mut bias: Vec<Vec<f32>> = valid.iter().map(|_| vec![0f32; nh * t * t]).collect();
        let fill_all = |bias: &mut [Vec<f32>], table: &[f32]| {
            for (b, &v) in bias.iter_mut().zip(&valid) {
                fill(b, table, v);
            }
        };
        fill_all(&mut bias, &self.rel_bias[0]);
        let rows = n * t;
        for (i, blk) in self.blocks.iter().enumerate() {
            if i > 0 && self.rel_bias.len() > 1 {
                fill_all(&mut bias, &self.rel_bias[i]);
            }
            let x = rms(&h, &blk.ln1, d, self.eps);
            let qkv = forward_many(&blk.qkv.iter().collect::<Vec<_>>(), &x, rows);
            let w = t * nh * dk;
            let mut a = Vec::with_capacity(n * w);
            for (s, b) in bias.iter().enumerate() {
                let r = s * w..(s + 1) * w;
                a.extend(attention_bias(&qkv[0][r.clone()], &qkv[1][r.clone()], &qkv[2][r], t, nh, dk, b));
            }
            add_inplace(&mut h, &blk.o.forward(&a, rows));
            let x = rms(&h, &blk.ln2, d, self.eps);
            let mut g = forward_many(&blk.wi.iter().collect::<Vec<_>>(), &x, rows);
            let up = g.pop().unwrap();
            let mut gate = g.pop().unwrap();
            for_chunks(&mut gate, 1 << 16, true, |i, c| {
                for (v, &u) in c.iter_mut().zip(&up[i << 16..]) {
                    *v = gelu_tanh(*v) * u;
                }
            });
            add_inplace(&mut h, &blk.wo.forward(&gate, rows));
        }
        let y = rms(&h, &self.final_ln, d, self.eps);
        Ok(y.chunks(t * d).map(<[f32]>::to_vec).collect())
    }

    /// Tokenizes and encodes `text` padded to `len` tokens: `[len, d_model]`.
    pub fn encode(&self, text: &str, len: usize) -> Result<Vec<f32>> {
        let ids = self.tokenize(text, len)?;
        self.forward(&ids)
    }

    /// [`Self::encode`] of several texts in one batch ([`Self::forward_masked_many`]).
    pub fn encode_many(&self, texts: &[&str], len: usize) -> Result<Vec<Vec<f32>>> {
        let ids = texts.iter().map(|t| self.tokenize(t, len)).collect::<Result<Vec<_>>>()?;
        self.forward_masked_many(&ids.iter().map(|i| (&i[..], i.len())).collect::<Vec<_>>())
    }

    /// [`Self::encode`] with the padding masked out of the attention (the tokenizer's attention
    /// mask, as diffusers' `ChromaPipeline` encodes): the states `[len, d_model]` and the number
    /// of prompt tokens (`</s>` included).
    pub fn encode_masked(&self, text: &str, len: usize) -> Result<(Vec<f32>, usize)> {
        let (ids, n) = self.tokenize_counted(text, len)?;
        Ok((self.forward_masked(&ids, n)?, n))
    }

    /// [`Self::encode_masked`] of several texts in one batch ([`Self::forward_masked_many`]).
    pub fn encode_masked_many(&self, texts: &[&str], len: usize) -> Result<Vec<(Vec<f32>, usize)>> {
        let ids = texts.iter().map(|t| self.tokenize_counted(t, len)).collect::<Result<Vec<_>>>()?;
        let ys = self.forward_masked_many(&ids.iter().map(|(i, n)| (&i[..], *n)).collect::<Vec<_>>())?;
        Ok(ys.into_iter().zip(ids).map(|(y, (_, n))| (y, n)).collect())
    }
}

/// Whether T5 encoders run whole device passes unless told otherwise
/// (`OXINFER_T5_DEVICE_PASS=0` turns them off).
pub(crate) fn device_passes_default() -> bool {
    std::env::var("OXINFER_T5_DEVICE_PASS").map_or(true, |v| v != "0")
}

/// The `config.json` equivalent of a llama.cpp `t5encoder` GGUF file's metadata.
fn gguf_config(path: &Path) -> Result<serde_json::Value> {
    let h = crate::gguf::header(path)?;
    if h.arch() != "t5encoder" {
        bail!("{}: GGUF architecture {} is not a T5 encoder", path.display(), h.arch());
    }
    let u = |k: &str| {
        h.get(&format!("t5encoder.{k}"))
            .and_then(|v| v.as_u64())
            .with_context(|| format!("GGUF t5encoder.{k}"))
    };
    let eps = h
        .get("t5encoder.attention.layer_norm_rms_epsilon")
        .or_else(|| h.get("t5encoder.attention.layer_norm_epsilon"))
        .and_then(|v| v.as_f64())
        .unwrap_or(1e-6);
    Ok(serde_json::json!({
        "d_model": u("embedding_length")?,
        "num_heads": u("attention.head_count")?,
        "d_kv": u("attention.key_length")?,
        "num_layers": u("block_count")?,
        "feed_forward_proj": "gated-gelu",
        // Stored as f32: round to the f32 value transformers configs carry (1e-6).
        "layer_norm_epsilon": (eps as f32) as f64,
        "relative_attention_num_buckets": u("attention.relative_buckets_count").unwrap_or(32),
        "relative_attention_max_distance": 128,
        "pad_token_id": h.get("tokenizer.ggml.padding_token_id").and_then(|v| v.as_u64()).unwrap_or(0),
        "eos_token_id": h.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).unwrap_or(1),
    }))
}

/// transformers' `T5Attention._relative_position_bucket(bidirectional=True)` for
/// `rel = key - query`.
pub fn relative_bucket(rel: i64, num_buckets: usize, max_distance: usize) -> usize {
    let nb = num_buckets / 2;
    let mut ret = if rel > 0 { nb } else { 0 };
    let n = rel.unsigned_abs() as usize;
    let max_exact = nb / 2;
    if n < max_exact {
        ret += n;
    } else {
        let v = (n as f32 / max_exact as f32).ln() / (max_distance as f32 / max_exact as f32).ln() * (nb - max_exact) as f32;
        ret += (max_exact + v as usize).min(nb - 1);
    }
    ret
}

/// T5 RMS norm: `x / sqrt(mean(x^2) + eps) * w` per row.
fn rms(x: &[f32], w: &[f32], d: usize, eps: f32) -> Vec<f32> {
    let mut y = x.to_vec();
    for_chunks(&mut y, d, x.len() > d * 8, |_, r| {
        let ms = r.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / d as f64;
        let inv = (1.0 / (ms + eps as f64).sqrt()) as f32;
        for (v, &g) in r.iter_mut().zip(w) {
            *v = *v * inv * g;
        }
    });
    y
}

/// Unscaled multi-head attention with an additive bias `[heads, t, t]` (T5).
fn attention_bias(q: &[f32], k: &[f32], v: &[f32], t: usize, heads: usize, dh: usize, bias: &[f32]) -> Vec<f32> {
    use crate::sd::ops::matmul_f32;
    let d = heads * dh;
    let dhp = dh.next_multiple_of(32);
    let tkp = t.next_multiple_of(32);
    let mut out = vec![0f32; t * d];
    let mut qh = vec![0f32; t * dhp];
    let mut kh = vec![0f32; t * dhp];
    let mut vt = vec![0f32; dh * tkp];
    for h in 0..heads {
        for_chunks(&mut qh, dhp, true, |i, r| {
            r[..dh].copy_from_slice(&q[i * d + h * dh..i * d + (h + 1) * dh])
        });
        for_chunks(&mut kh, dhp, true, |j, r| {
            r[..dh].copy_from_slice(&k[j * d + h * dh..j * d + (h + 1) * dh])
        });
        for_chunks(&mut vt, tkp, true, |c, r| {
            for j in 0..t {
                r[j] = v[j * d + h * dh + c];
            }
        });
        let s = matmul_f32(&kh, t, dhp, &qh, t);
        let bh = &bias[h * t * t..(h + 1) * t * t];
        let mut p = vec![0f32; t * tkp];
        for_chunks(&mut p, tkp, true, |i, r| {
            let row = &s[i * t..(i + 1) * t];
            let br = &bh[i * t..(i + 1) * t];
            let mut mx = f32::NEG_INFINITY;
            for j in 0..t {
                mx = mx.max(row[j] + br[j]);
            }
            let mut sum = 0f32;
            for j in 0..t {
                let e = (row[j] + br[j] - mx).exp();
                r[j] = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for x in &mut r[..t] {
                *x *= inv;
            }
        });
        let o = matmul_f32(&vt, dh, tkp, &p, t);
        for_chunks(&mut out, d, true, |i, r| {
            r[h * dh..(h + 1) * dh].copy_from_slice(&o[i * dh..(i + 1) * dh])
        });
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn buckets() {
        // transformers 5.22 T5Attention._relative_position_bucket(rel, True, 32, 128).
        let want: [(i64, usize); 14] = [
            (0, 0),
            (1, 17),
            (-1, 1),
            (7, 23),
            (8, 24),
            (-8, 8),
            (12, 25),
            (-50, 13),
            (127, 31),
            (-511, 15),
            (20, 26),
            (-20, 10),
            (64, 30),
            (200, 31),
        ];
        for (r, w) in want {
            assert_eq!(super::relative_bucket(r, 32, 128), w, "rel {r}");
        }
    }

    /// Several sequences through the encoder at once give each sequence's own states, with and
    /// without an attention mask (the tiny Stable Diffusion 3.5 release's T5).
    #[test]
    fn batch_matches_single() {
        let dir = crate::testdir::path("t5-batch");
        let _ = std::fs::remove_dir_all(&dir);
        crate::sd3::tiny::write_tiny_release(&dir).unwrap();
        let t5 = super::T5Encoder::load(&dir.join("text_encoder_3"), &dir.join("tokenizer_3"), crate::model::Quant::Bf16).unwrap();
        let texts = ["a red fox in the snow", "", "blurry, low quality"];
        let len = 24;
        let one: Vec<Vec<f32>> = texts.iter().map(|t| t5.encode(t, len).unwrap()).collect();
        assert_eq!(t5.encode_many(&texts, len).unwrap(), one);
        assert!(one[0] != one[1] && one[0].iter().all(|v| v.is_finite()));
        let one: Vec<(Vec<f32>, usize)> = texts.iter().map(|t| t5.encode_masked(t, len).unwrap()).collect();
        assert_eq!(t5.encode_masked_many(&texts, len).unwrap(), one);
        assert!(one[0].1 > one[1].1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
