//! GGUF (llama.cpp) checkpoints: the header (metadata and tensor table), the mapping from
//! llama.cpp tensor names back to the Hugging Face names the loaders use, and the config,
//! tokenizer and chat template that GGUF files carry in their metadata.
//!
//! Supported architectures: `qwen35` (Qwen3.5 / 3.6 / 3.8 dense hybrids), `qwen35moe`, `qwen3`,
//! `qwen3moe` (Qwen3-30B-A3B, Qwen3-235B-A22B, Qwen3-Coder-30B-A3B),
//! `llama` (Llama 3), `gemma3` (Gemma 3 text models: norms stored with their `1 +`, a SentencePiece
//! vocabulary without merges) and `gemma4` (Gemma 4 text models, dense and 26B-A4B MoE; the vision
//! tower of the `mmproj` files is not read for either).
//! llama.cpp's converter changes some tensors on the way; the loaders undo that where needed:
//! RMSNorm weights already include the `+1` of Qwen3.5's zero-centred norms, `ssm_a` holds
//! `-exp(A_log)`, and when there are fewer key heads than value heads the Gated DeltaNet value
//! heads are stored in tiled order (value head `h` reads key head `h % n_k` instead of
//! `h / (n_v / n_k)`). See `QwenConfig::v_heads_tiled`.
//!
//! Llama: the converter permutes the rows of `q_proj` / `k_proj` within each head for ggml's
//! adjacent-pair RoPE (`LlamaModel.permute`: rows `[n_head, 2, d/2]` become `[n_head, d/2, 2]`,
//! so stored row `2i + j` of a head is Hugging Face row `j * d/2 + i`). Rotating adjacent pairs of
//! the stored layout is the same arithmetic as rotate-half RoPE on the original layout, and the
//! query / key dot products do not depend on the order within a head, so the weights stay mapped
//! as they are and the attention uses the interleaved RoPE (`QwenConfig::rope_interleaved`). The
//! llama3 frequency scaling is not in the metadata: the converter stores the resulting divisor of
//! each frequency as the `rope_freqs.weight` tensor (loaded as `rope_freqs`).

use crate::tokenizer::{BpeMerges, BpeSpec, CachedBpe};
use anyhow::{Context, Result, bail};
use serde_json::{Value as Json, json};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, Mutex};

/// A metadata value.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Value {
    U(u64),
    I(i64),
    F(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U(v) => Some(v),
            Value::I(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F(v) => Some(v),
            Value::U(v) => Some(v as f64),
            Value::I(v) => Some(v as f64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// One tensor of the file: llama.cpp name, dimensions in ggml order (`ne[0]` is the row length),
/// ggml type id and absolute byte range.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct Tensor {
    pub name: String,
    pub ne: Vec<usize>,
    pub ggml_type: u32,
    pub start: usize,
    pub end: usize,
}

#[derive(Default)]
#[non_exhaustive]
pub struct Header {
    pub meta: BTreeMap<String, Value>,
    pub tensors: Vec<Tensor>,
}

/// Elements per block and bytes per block of a ggml type.
pub fn type_size(t: u32) -> Option<(usize, usize)> {
    Some(match t {
        0 => (1, 4),      // F32
        1 => (1, 2),      // F16
        2 => (32, 18),    // Q4_0
        3 => (32, 20),    // Q4_1
        6 => (32, 22),    // Q5_0
        7 => (32, 24),    // Q5_1
        8 => (32, 34),    // Q8_0
        10 => (256, 84),  // Q2_K
        11 => (256, 110), // Q3_K
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        16 => (256, 66),  // IQ2_XXS
        17 => (256, 74),  // IQ2_XS
        18 => (256, 98),  // IQ3_XXS
        19 => (256, 50),  // IQ1_S
        20 => (32, 18),   // IQ4_NL
        21 => (256, 110), // IQ3_S
        22 => (256, 82),  // IQ2_S
        23 => (256, 136), // IQ4_XS
        24 => (1, 1),     // I8
        25 => (1, 2),     // I16
        26 => (1, 4),     // I32
        27 => (1, 8),     // I64
        28 => (1, 8),     // F64
        29 => (256, 56),  // IQ1_M
        34 => (256, 54),  // TQ1_0
        35 => (256, 66),  // TQ2_0
        39 => (32, 17),   // MXFP4
        40 => (64, 36),   // NVFP4
        41 => (128, 18),  // Q1_0
        42 => (64, 18),   // Q2_0
        142 => (128, 34), // PQ2_0 (PrismML fork)
        143 => (128, 28), // PTQ1_0 (PrismML fork)
        30 => (1, 2),     // BF16
        _ => return None,
    })
}

/// Whether `path` is a GGUF file (by its magic).
pub fn is_gguf(path: &Path) -> bool {
    let mut m = [0u8; 4];
    path.is_file() && std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut m)).is_ok() && &m == b"GGUF"
}

/// Fails for a file named `*.gguf` that does not start with the GGUF magic (a damaged or
/// truncated file: one quantization on the Hub has its whole header zeroed), which would
/// otherwise be reported as "not a directory or repo id".
pub fn check_magic(path: &Path) -> Result<()> {
    if path.is_file() && path.extension().is_some_and(|e| e == "gguf") && !is_gguf(path) {
        bail!(
            "{}: not a GGUF file (it does not start with the GGUF magic: a damaged or incomplete download or upload)",
            path.display()
        );
    }
    Ok(())
}

/// The most layers (`<arch>.block_count`) a file may say it has.
const MAX_LAYERS: u64 = 1 << 16;

/// How deep metadata arrays may nest (llama.cpp writes none nested).
const MAX_ARRAY_DEPTH: usize = 8;

/// The smallest a tensor's entry in the table can be: an empty name's length, a dimension
/// count, a type and an offset.
const MIN_TENSOR_ENTRY: usize = 8 + 4 + 4 + 8;

struct Reader<R> {
    r: R,
    pos: usize,
}

impl<R: Read> Reader<R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0u8; N];
        self.r.read_exact(&mut b).context("GGUF header truncated")?;
        self.pos += N;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn len(&mut self) -> Result<usize> {
        let n = self.u64()?;
        // Bounds every allocation by something sane before trusting the file.
        if n > 1 << 32 || n > usize::MAX as u64 {
            bail!("GGUF header: implausible length {n}");
        }
        Ok(n as usize)
    }
    fn string(&mut self) -> Result<String> {
        let n = self.len()?;
        // Short strings (a vocabulary can have half a million of them) go
        // straight into their final allocation. For a larger length, grow
        // only as far as the file goes in case the length was damaged.
        let b = if n <= 1 << 16 {
            let mut b = vec![0; n];
            self.r.read_exact(&mut b).context("GGUF header truncated")?;
            b
        } else {
            let mut b = Vec::with_capacity(1 << 16);
            (&mut self.r).take(n as u64).read_to_end(&mut b).context("GGUF header truncated")?;
            if b.len() != n {
                bail!("GGUF header truncated");
            }
            b
        };
        self.pos += n;
        Ok(String::from_utf8(b).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
    }
    fn value(&mut self, t: u32) -> Result<Value> {
        self.value_at(t, 0)
    }
    /// A value of type `t`, `depth` arrays deep (nested arrays are bounded: each level is a
    /// stack frame).
    fn value_at(&mut self, t: u32, depth: usize) -> Result<Value> {
        Ok(match t {
            0 => Value::U(self.bytes::<1>()?[0] as u64),
            1 => Value::I(self.bytes::<1>()?[0] as i8 as i64),
            2 => Value::U(u16::from_le_bytes(self.bytes()?) as u64),
            3 => Value::I(i16::from_le_bytes(self.bytes()?) as i64),
            4 => Value::U(self.u32()? as u64),
            5 => Value::I(i32::from_le_bytes(self.bytes()?) as i64),
            6 => Value::F(f32::from_le_bytes(self.bytes()?) as f64),
            7 => Value::Bool(self.bytes::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let (et, n) = (self.u32()?, self.len()?);
                if et == 9 && depth >= MAX_ARRAY_DEPTH {
                    bail!("GGUF metadata: arrays nested more than {MAX_ARRAY_DEPTH} deep");
                }
                let mut v = Vec::with_capacity(n.min(1 << 16));
                for _ in 0..n {
                    v.push(self.value_at(et, depth + 1)?);
                }
                Value::Array(v)
            }
            10 => Value::U(self.u64()?),
            11 => Value::I(i64::from_le_bytes(self.bytes()?)),
            12 => Value::F(f64::from_le_bytes(self.bytes()?)),
            t => bail!("GGUF metadata: unknown value type {t}"),
        })
    }
}

/// Parses the header of a GGUF file of `file_len` bytes.
pub fn parse_header(r: impl Read, file_len: usize) -> Result<Header> {
    parse_header_with(r, file_len, |r, _, t| r.value(t))
}

/// The tensor loader still validates the offsets against the bytes it
/// actually mapped. It only keeps scalar tokenizer metadata. Skip the
/// vocabulary tables here, as the tokenizer already has them in [`header`].
pub(crate) fn parse_weight_header(file: &[u8]) -> Result<Header> {
    parse_header_with(file, file.len(), |r, k, t| {
        if t == 9 && k.starts_with("tokenizer.") {
            match r.r.first_chunk().copied().map(u32::from_le_bytes) {
                Some(8) => {
                    r.u32()?;
                    for _ in 0..r.len()? {
                        let n = r.len()?;
                        r.skip(n)?;
                    }
                    return Ok(Value::Array(Vec::new()));
                }
                Some(4..=6) => {
                    r.u32()?;
                    let n = r.len()?.checked_mul(4).context("GGUF header truncated")?;
                    r.skip(n)?;
                    return Ok(Value::Array(Vec::new()));
                }
                _ => {}
            }
        }
        r.value(t)
    })
}

impl Reader<&[u8]> {
    fn skip(&mut self, n: usize) -> Result<()> {
        self.r = self.r.get(n..).context("GGUF header truncated")?;
        self.pos += n;
        Ok(())
    }
}

fn parse_header_with<R: Read>(r: R, file_len: usize, value: impl Fn(&mut Reader<R>, &str, u32) -> Result<Value>) -> Result<Header> {
    let mut r = Reader { r, pos: 0 };
    if &r.bytes::<4>()? != b"GGUF" {
        bail!("not a GGUF file");
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        bail!("GGUF version {version} is not supported");
    }
    let (n_tensors, n_kv) = (r.len()?, r.len()?);
    if n_tensors.saturating_mul(MIN_TENSOR_ENTRY) > file_len {
        bail!("GGUF header: {n_tensors} tensors do not fit in a file of {file_len} bytes");
    }
    let mut meta = BTreeMap::new();
    for _ in 0..n_kv {
        let k = r.string()?;
        let t = r.u32()?;
        let v = value(&mut r, &k, t)?;
        meta.insert(k, v);
    }
    // The configs size per-layer tables by the block count: bounded before anything trusts it.
    let arch = meta.get("general.architecture").and_then(Value::as_str).unwrap_or("");
    if let Some(n) = meta.get(&format!("{arch}.block_count")).and_then(Value::as_u64)
        && n > MAX_LAYERS
    {
        bail!("GGUF metadata: implausible {arch}.block_count {n}");
    }
    let mut raw = Vec::with_capacity(n_tensors.min(1 << 16));
    for _ in 0..n_tensors {
        let name = r.string()?;
        let nd = r.u32()? as usize;
        if nd > 4 {
            bail!("GGUF tensor {name}: {nd} dimensions");
        }
        let mut ne = (0..nd).map(|_| r.len()).collect::<Result<Vec<_>>>()?;
        // Some writers store every tensor with ggml's four dimensions, the unused ones 1
        // (AtomicChat's Muse Glimmer quants, ggml-org's Muse Glimmer drafters: a norm is
        // `[6656, 1, 1, 1]`); llama.cpp's own writer stores `ggml_n_dims` of them, and ggml reads
        // both alike. Such a record is read as llama.cpp would have written it.
        if nd == 4 {
            while ne.len() > 1 && ne.last() == Some(&1) {
                ne.pop();
            }
        }
        let (t, off) = (r.u32()?, r.u64()?);
        let off = usize::try_from(off).with_context(|| format!("GGUF tensor {name}: offset {off} is out of range"))?;
        raw.push((name, ne, t, off));
    }
    let align = match meta.get("general.alignment") {
        None => 32,
        Some(v) => match v.as_u64() {
            // (llama.cpp refuses 0; it is read as no alignment.)
            Some(a) if a <= 1 << 30 => (a as usize).max(1),
            _ => bail!("GGUF header: implausible alignment {v:?}"),
        },
    };
    let data_start = r.pos.next_multiple_of(align);
    let mut tensors = Vec::with_capacity(raw.len());
    for (name, ne, t, off) in raw {
        let (blk, bytes) = type_size(t).with_context(|| format!("GGUF tensor {name}: unknown ggml type {t}"))?;
        let n = ne
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .with_context(|| format!("GGUF tensor {name}: {ne:?} elements overflow"))?;
        if ne.first().is_some_and(|&r| r % blk != 0) {
            bail!("GGUF tensor {name}: row length {} is not a multiple of the block size {blk}", ne[0]);
        }
        let end = data_start
            .checked_add(off)
            .and_then(|start| Some((start, start.checked_add((n / blk).checked_mul(bytes)?)?)));
        let Some((start, end)) = end.filter(|&(_, end)| end <= file_len) else {
            bail!("GGUF tensor {name} extends past the end of the file");
        };
        tensors.push(Tensor {
            name,
            ne,
            ggml_type: t,
            start,
            end,
        });
    }
    Ok(Header { meta, tensors })
}

/// The metadata at the start of a GGUF file, from its first bytes `head` alone: the pairs that
/// are whole in them (llama.cpp writes `general.*` and the architecture's keys before the
/// tokenizer's tables), without the tensor table, and whether that is all of the file's
/// metadata. An error when `head` is not the start of a GGUF file.
pub fn parse_meta_prefix(head: &[u8]) -> Result<(Header, bool)> {
    let mut r = Reader { r: head, pos: 0 };
    if &r.bytes::<4>()? != b"GGUF" {
        bail!("not a GGUF file");
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        bail!("GGUF version {version} is not supported");
    }
    let (_n_tensors, n_kv) = (r.len()?, r.len()?);
    let mut meta = BTreeMap::new();
    for _ in 0..n_kv {
        let Ok(k) = r.string() else { break };
        let Ok(v) = r.u32().and_then(|t| r.value(t)) else { break };
        meta.insert(k, v);
    }
    let whole = meta.len() == n_kv;
    Ok((Header { meta, tensors: Vec::new() }, whole))
}

/// Reads just the header of `path` (metadata and tensor table, not the weights).
pub fn read_header(path: &Path) -> Result<Header> {
    let f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let len = f.metadata()?.len() as usize;
    read_open_header(path, f, len)
}

fn read_open_header(path: &Path, f: std::fs::File, len: usize) -> Result<Header> {
    parse_header(std::io::BufReader::with_capacity(1 << 20, f), len).with_context(|| format!("{}", path.display()))
}

#[derive(PartialEq)]
struct HeaderStamp {
    len: u64,
    modified: std::time::SystemTime,
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
}

impl HeaderStamp {
    fn new(meta: &std::fs::Metadata) -> Option<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Some(Self {
            len: meta.len(),
            modified: meta.modified().ok()?,
            #[cfg(unix)]
            identity: (meta.dev(), meta.ino(), meta.ctime(), meta.ctime_nsec()),
        })
    }
}

struct CachedHeader {
    path: std::path::PathBuf,
    stamp: HeaderStamp,
    loaded: LoadedHeader,
}

#[derive(Clone)]
struct LoadedHeader {
    header: Arc<Header>,
    bpe: Arc<Mutex<CachedBpe>>,
}

// A checkpoint and its sidecars can use several headers during a load.
// Each can hold tens of MiB of vocabulary long after the model unloads.
const RECENT_HEADERS: usize = 4;

/// [`read_header`], shared by the config, tokenizer, template and EOS
/// lookups. Keep only recent files and recheck the opened file on reuse.
pub fn header(path: &Path) -> Result<Arc<Header>> {
    Ok(cached_header(path, &HEADERS)?.header)
}

static HEADERS: Mutex<Vec<CachedHeader>> = Mutex::new(Vec::new());

/// Keep concurrent loads of one file from building a vocabulary more than
/// once. Only files with identical tokenizers can share a slot.
pub(crate) fn load_tokenizer(path: &Path) -> Result<crate::tokenizer::Tokenizer> {
    cached_header(path, &HEADERS)?.tokenizer()
}

impl LoadedHeader {
    fn tokenizer(&self) -> Result<crate::tokenizer::Tokenizer> {
        let mut bpe = self.bpe.lock().unwrap();
        bpe.load(|| self.header.bpe_spec())
            .map_err(|e| anyhow::anyhow!("GGUF tokenizer: {e}"))
    }
}

fn cached_header(path: &Path, cache: &Mutex<Vec<CachedHeader>>) -> Result<LoadedHeader> {
    let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let meta = file.metadata()?;
    let read = || {
        read_open_header(path, file, meta.len() as usize).map(|h| LoadedHeader {
            header: Arc::new(h),
            bpe: Arc::default(),
        })
    };
    let Some(stamp) = HeaderStamp::new(&meta) else { return read() };
    let find = |entries: &mut [CachedHeader]| {
        let i = entries.iter().position(|e| e.path == path && e.stamp == stamp)?;
        entries[i..].rotate_left(1);
        Some(entries.last()?.loaded.clone())
    };
    if let Some(h) = find(&mut cache.lock().unwrap()) {
        return Ok(h);
    }
    let mut loaded = read()?;
    // Different quants can have the exact same tokenizer. Compare the
    // complete tokenizer metadata outside the lock, and only against live
    // vocabularies. We never infer equivalence from the filename.
    let candidates: Vec<_> = cache.lock().unwrap().iter().rev().map(|e| e.loaded.clone()).collect();
    for h in candidates {
        if h.bpe.try_lock().is_ok_and(|s| s.live()) && loaded.header.same_tokenizer(&h.header) {
            loaded.bpe = h.bpe;
            break;
        }
    }
    let mut entries = cache.lock().unwrap();
    // Another load may have finished reading the same file.
    if let Some(h) = find(&mut entries) {
        return Ok(h);
    }
    let old = entries
        .iter()
        .position(|e| e.path == path)
        .or_else(|| (entries.len() == RECENT_HEADERS).then_some(0));
    let evicted = old.map(|i| entries.remove(i));
    entries.push(CachedHeader {
        path: path.to_path_buf(),
        stamp,
        loaded: loaded.clone(),
    });
    drop(entries);
    drop(evicted); // releasing all the vocabulary strings can take time
    Ok(loaded)
}

impl Header {
    pub fn get(&self, k: &str) -> Option<&Value> {
        self.meta.get(k)
    }
    pub fn arch(&self) -> &str {
        self.get("general.architecture").and_then(Value::as_str).unwrap_or("")
    }
    /// Whether this is a Qwen model's file without an MTP layer of its own
    /// (`<arch>.nextn_predict_layers`, the layers past the main ones): one whose release may
    /// ship the layer as a sidecar ([`mtp_sidecar_name`]).
    pub fn lacks_qwen_mtp(&self) -> bool {
        // (And llama.cpp's Mistral 5 files, whose conversions ship the head as `mtp-*.gguf`.)
        (self.arch().starts_with("qwen") || matches!(self.arch(), "nemochonk" | "mistral5"))
            && self.arch_u64("nextn_predict_layers").unwrap_or(0) == 0
    }

    fn arch_u64(&self, k: &str) -> Option<usize> {
        self.get(&format!("{}.{k}", self.arch()))
            .and_then(Value::as_u64)
            .map(|v| v as usize)
    }
    fn arch_f64(&self, k: &str) -> Option<f64> {
        self.get(&format!("{}.{k}", self.arch())).and_then(Value::as_f64)
    }
    /// A per-layer metadata value (an array, or one value for every layer).
    fn arch_per_layer(&self, k: &str) -> Option<Vec<Value>> {
        let n = self.n_layers();
        match self.get(&format!("{}.{k}", self.arch()))? {
            Value::Array(a) if a.len() == n => Some(a.clone()),
            Value::Array(_) => None,
            v => Some(vec![v.clone(); n]),
        }
    }
    fn has(&self, name: &str) -> bool {
        self.tensors.iter().any(|t| t.name == name)
    }

    /// The `model_type` of the equivalent Hugging Face checkpoint.
    pub fn model_type(&self) -> Result<&'static str> {
        Ok(match self.arch() {
            "qwen35" => "qwen3_5_text",
            "qwen35moe" => "qwen3_5_moe_text",
            "qwen4exp" => "qwen4_exp_text",
            "qwen3" => "qwen3",
            "qwen3moe" => "qwen3_moe",
            // Qwen3-VL's language model is a dense Qwen3 (its M-RoPE is plain RoPE on text); the
            // vision tower is in a separate `mmproj` file.
            "qwen3vl" => "qwen3",
            "qwen2" => "qwen2",
            "llama" => "llama",
            "granite" => "granite",
            "gemma4" => "gemma4_text",
            "gemma3" => "gemma3_text",
            "mistral-large4" => "mistral_large4_text",
            "deepseek4" => "deepseek_v4",
            "deepseek41" => "deepseek_v41",
            "minimax-m2" => "minimax_m2",
            "minimax-m3" => "minimax_m3_vl_text",
            "minicpm5_moe" => "minicpm5_moe",
            "glm5-next" => "glm5_next_text",
            "glm-dsa" => "glm_moe_dsa",
            "kimi-k3" => "kimi_k3",
            "kimi-k31" => "kimi_k31",
            "nemotron_h" | "nemotron_h_moe" => "nemotron_h",
            "nemochonk" | "mistral5" => crate::mistral5::MODEL_TYPE,
            "inkling2" => "inkling2",
            "inkling2_loop" => "inkling2_loop",
            "muse-glimmer" => crate::glimmer::MODEL_TYPE,
            // GigaAM conversions: transcribe.cpp's (`gigaam`) and audio.cpp's (`audiocpp`, family
            // `gigaam_asr`); see `crate::gigaam::gguf`.
            "gigaam" => crate::gigaam::MODEL_TYPE,
            "audiocpp" if self.get("audiocpp.model_spec.family").and_then(Value::as_str) == Some("gigaam_asr") => crate::gigaam::MODEL_TYPE,
            a => bail!(
                "GGUF architecture {a:?} is not supported (qwen35, qwen35moe, qwen4exp, qwen3, qwen3moe, qwen3vl, llama, granite, gemma3, gemma4, mistral-large4, deepseek4, deepseek41, minimax-m2, minimax-m3, glm5-next, glm-dsa, nemotron_h, nemotron_h_moe, nemochonk, mistral5, inkling2, inkling2_loop, muse-glimmer, minicpm5_moe and qwen2 are, and the GigaAM conversions gigaam and audiocpp)"
            ),
        })
    }

    /// Transformer layers, not counting the MTP (NextN) layers stored after them.
    pub fn n_layers(&self) -> usize {
        // (Saturating: a damaged file may claim more MTP layers than blocks.)
        (self.arch_u64("block_count").unwrap_or(0)).saturating_sub(self.arch_u64("nextn_predict_layers").unwrap_or(0))
    }

    /// The Hugging Face `config.json` this file was converted from (the fields the loaders read).
    pub fn config_json(&self) -> Result<Json> {
        let mt = self.model_type()?;
        if mt == "gemma4_text" {
            return self.gemma4_config();
        }
        if mt == "gemma3_text" {
            return self.gemma3_config();
        }
        if mt == "mistral_large4_text" {
            return self.mistral4_config();
        }
        if mt == "deepseek_v4" {
            return self.deepseek4_config();
        }
        if mt == "deepseek_v41" {
            return crate::deepseek4::gguf_config_v41(self, self.deepseek4_config()?);
        }
        if crate::glm5::is_model_type(mt) {
            return crate::glm5::gguf_config(self);
        }
        if matches!(mt, "kimi_k3" | "kimi_k31") {
            return crate::kimi::gguf_config(self);
        }
        if mt == "nemotron_h" {
            return crate::nemotron::gguf_config(self);
        }
        if mt == crate::mistral5::MODEL_TYPE {
            return crate::mistral5::gguf_config(self);
        }
        if crate::inkling::is_model_type(mt) {
            return crate::inkling::gguf_config(self);
        }
        if crate::glimmer::is_model_type(mt) {
            return crate::glimmer::gguf_config(self);
        }
        if crate::minicpm::is_model_type(mt) {
            return self.minicpm5_config();
        }
        let granite = mt == "granite";
        let llama = mt == "llama" || granite;
        let minimax = matches!(mt, "minimax_m2" | "minimax_m3_vl_text");
        if let Some(t) = self.get(&format!("{}.rope.scaling.type", self.arch())).and_then(Value::as_str)
            && !matches!(t, "none" | "llama3")
        {
            bail!("GGUF RoPE scaling {t:?} is not supported");
        }
        let need = |k: &str| {
            self.arch_u64(k)
                .with_context(|| format!("GGUF metadata has no {}.{k}", self.arch()))
        };
        let h = need("embedding_length")?;
        // (Counts a size is divided by: zero in a damaged file.)
        let positive = |k: &str| -> Result<usize> {
            let n = need(k)?;
            if n == 0 {
                bail!("GGUF metadata: {}.{k} is 0", self.arch());
            }
            Ok(n)
        };
        let head_dim = self
            .arch_u64("attention.key_length")
            .unwrap_or(h / positive("attention.head_count")?);
        // A split file's first part may hold only metadata: the vocabulary's size then.
        let vocab = self
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .and_then(|t| t.ne.get(1).copied())
            .or_else(|| self.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|a| a.len()))
            .context("GGUF has no token_embd.weight")?;
        let mut c = json!({
            "model_type": mt,
            "hidden_size": h,
            "intermediate_size": self.arch_u64("feed_forward_length").unwrap_or(0),
            "num_hidden_layers": self.n_layers(),
            "num_attention_heads": need("attention.head_count")?,
            "num_key_value_heads": self.arch_u64("attention.head_count_kv").unwrap_or(need("attention.head_count")?),
            "head_dim": head_dim,
            "rms_norm_eps": self.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(if llama { 1e-5 } else { 1e-6 }),
            "vocab_size": vocab,
            "rope_theta": self.arch_f64("rope.freq_base").unwrap_or(if llama { 10_000.0 } else { 10_000_000.0 }),
            "tie_word_embeddings": self.has("token_embd.weight") && !self.has("output.weight"),
            "mtp_num_hidden_layers": self.arch_u64("nextn_predict_layers").unwrap_or(0),
        });
        if llama {
            let rot = self.arch_u64("rope.dimension_count").unwrap_or(head_dim);
            if rot != head_dim {
                bail!("GGUF Llama with partial RoPE ({rot} of {head_dim} dimensions) is not supported");
            }
            if granite {
                // Granite's scales (llama.cpp: 0 or absent means the default).
                let o = c.as_object_mut().unwrap();
                for (k, g) in [
                    ("attention_multiplier", "attention.scale"),
                    ("embedding_multiplier", "embedding_scale"),
                    ("residual_multiplier", "residual_scale"),
                    ("logits_scaling", "logit_scale"),
                ] {
                    if let Some(v) = self.arch_f64(g).filter(|&v| v != 0.0) {
                        o.insert(k.into(), json!(v));
                    }
                }
            }
        } else if minimax {
            // MiniMax M2: every layer a sigmoid-routed MoE without a shared expert, partial RoPE.
            let o = c.as_object_mut().unwrap();
            o.insert("num_local_experts".into(), json!(need("expert_count")?));
            o.insert("num_experts_per_tok".into(), json!(need("expert_used_count")?));
            o.insert("intermediate_size".into(), json!(need("expert_feed_forward_length")?));
            o.insert(
                "rotary_dim".into(),
                json!(self.arch_u64("rope.dimension_count").unwrap_or(head_dim)),
            );
            o.insert("scoring_func".into(), json!("sigmoid"));
            if let Some(s) = self.arch_f64("expert_weights_scale").filter(|&s| s > 0.0) {
                o.insert("routed_scaling_factor".into(), json!(s));
            }
            if mt == "minimax_m3_vl_text" {
                // M3: leading dense layers, a shared expert, swigluoai (llama.cpp's constants),
                // the MSA indexer on the MoE layers; norms with the 1 folded in.
                let n = self.n_layers();
                let dense = self.arch_u64("leading_dense_block_count").unwrap_or(0);
                let ff = need("expert_feed_forward_length")?;
                o.insert("dense_intermediate_size".into(), json!(need("feed_forward_length")?));
                o.insert(
                    "shared_intermediate_size".into(),
                    json!(ff * self.arch_u64("expert_shared_count").unwrap_or(0)),
                );
                o.insert(
                    "moe_layer_freq".into(),
                    json!((0..n).map(|l| (l >= dense) as u8).collect::<Vec<_>>()),
                );
                o.insert("hidden_act".into(), json!("swigluoai"));
                for (k, g) in [
                    ("index_n_heads", "attention.indexer.head_count"),
                    ("index_head_dim", "attention.indexer.key_length"),
                    ("index_topk_blocks", "attention.indexer.top_k"),
                    ("index_block_size", "attention.indexer.block_size"),
                    ("index_local_blocks", "attention.indexer.local_blocks"),
                ] {
                    if let Some(v) = self.arch_u64(g) {
                        o.insert(k.into(), json!(v));
                    }
                }
            }
        } else if mt == "qwen3_moe" {
            // Qwen3 MoE: softmax-routed experts renormalized over the chosen ones unless
            // `expert_weights_norm` is false (llama.cpp's `qwen3moe` renormalizes when the key
            // is missing: the releases), no shared expert. A layer with a dense MLP in place of
            // the router (none in the releases) is one of `mlp_only_layers`.
            let norm = !matches!(self.get(&format!("{}.expert_weights_norm", self.arch())), Some(Value::Bool(false)));
            let o = c.as_object_mut().unwrap();
            o.insert("num_experts".into(), json!(need("expert_count")?));
            o.insert("num_experts_per_tok".into(), json!(need("expert_used_count")?));
            o.insert("moe_intermediate_size".into(), json!(need("expert_feed_forward_length")?));
            o.insert("norm_topk_prob".into(), json!(norm));
            let dense: Vec<usize> = (0..self.n_layers())
                .filter(|l| self.has(&format!("blk.{l}.ffn_up.weight")) && !self.has(&format!("blk.{l}.ffn_gate_inp.weight")))
                .collect();
            if !dense.is_empty() {
                o.insert("mlp_only_layers".into(), json!(dense));
            }
        } else if !matches!(mt, "qwen3" | "qwen2") {
            let (nk, nv) = (need("ssm.group_count")?, positive("ssm.time_step_rank")?);
            let o = c.as_object_mut().unwrap();
            o.insert(
                "full_attention_interval".into(),
                json!(self.arch_u64("full_attention_interval").unwrap_or(4)),
            );
            o.insert("linear_conv_kernel_dim".into(), json!(need("ssm.conv_kernel")?));
            o.insert("linear_key_head_dim".into(), json!(need("ssm.state_size")?));
            o.insert("linear_value_head_dim".into(), json!(need("ssm.inner_size")? / nv));
            o.insert("linear_num_key_heads".into(), json!(nk));
            o.insert("linear_num_value_heads".into(), json!(nv));
            o.insert("attn_output_gate".into(), json!(true));
            let rot = self.arch_u64("rope.dimension_count").unwrap_or(head_dim / 4);
            o.insert("partial_rotary_factor".into(), json!(rot as f64 / head_dim as f64));
        }
        if mt == "qwen3_5_moe_text" || mt == "qwen4_exp_text" {
            let o = c.as_object_mut().unwrap();
            o.insert("num_experts".into(), json!(need("expert_count")?));
            o.insert("num_experts_per_tok".into(), json!(need("expert_used_count")?));
            o.insert("moe_intermediate_size".into(), json!(need("expert_feed_forward_length")?));
            o.insert(
                "shared_expert_intermediate_size".into(),
                json!(self.arch_u64("expert_shared_feed_forward_length").unwrap_or(0)),
            );
        }
        if crate::minicpmo::is_header(self) {
            c["mrope_canvas"] = json!(true);
        }
        // Qwen3-VL uses plain RoPE on text but interleaves the three axes for
        // image spans. llama.cpp pads (time, height, width) with a fourth zero.
        if matches!(self.arch(), "qwen3vl" | "qwen35" | "qwen35moe")
            && let Some(sections) = self.get(&format!("{}.rope.dimension_sections", self.arch()))
        {
            let axes = sections
                .as_array()
                .and_then(|s| s.get(..3))
                .and_then(|s| s.iter().map(Value::as_u64).collect::<Option<Vec<_>>>())
                .context("GGUF: expected three Qwen rotary sections")?;
            c["rope_scaling"] = json!({ "mrope_section": axes });
        }
        if mt == "qwen4_exp_text" {
            self.qwen4exp_config(c.as_object_mut().unwrap())?;
        }
        Ok(c)
    }

    /// The Qwen4-Exp keys (hyper-connections, QSA indexer, n-gram embedding; see
    /// `crate::qwen4exp`) of the `config.json` a qwen4exp file was converted from. The n-gram hash
    /// constants, buffers of the safetensors checkpoint, come along as config keys.
    fn qwen4exp_config(&self, o: &mut serde_json::Map<String, Json>) -> Result<()> {
        let need = |k: &str| {
            self.arch_u64(k)
                .with_context(|| format!("GGUF metadata has no {}.{k}", self.arch()))
        };
        let arr = |k: &str| -> Option<Vec<u64>> {
            self.get(&format!("{}.{k}", self.arch()))
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_u64).collect())
        };
        o.insert("hc_count".into(), json!(need("hyper_connection.count")?));
        o.insert("hc_lowrank".into(), json!(need("hyper_connection.low_rank")?));
        o.insert("output_gate_type".into(), json!("sigmoid"));
        o.insert("indexer_n_heads".into(), json!(need("attention.indexer.head_count")?));
        o.insert("indexer_head_dim".into(), json!(need("attention.indexer.key_length")?));
        o.insert("indexer_budget".into(), json!(need("attention.indexer.top_k")?));
        let ratio = arr("attention.compress_ratios")
            .and_then(|r| r.into_iter().find(|&v| v > 0))
            .unwrap_or(4);
        o.insert("indexer_compress_ratio".into(), json!(ratio));
        if let Some(ple) = arr("ple.layers") {
            o.insert("ple_layer_ids".into(), json!(ple.iter().map(|l| l + 1).collect::<Vec<_>>()));
            o.insert("ngram_size".into(), json!(need("ple.ngram_size")?));
            o.insert("heads_per_ngram".into(), json!(need("ple.heads_per_ngram")?));
            o.insert("ple_conv_kernel_size".into(), json!(need("ple.conv_kernel")?));
            o.insert("eos_token_id".into(), json!(need("ple.eos_token_id")?));
            if let Some(img) = self.arch_u64("ple.image_token_id") {
                o.insert("image_token_id".into(), json!(img));
            }
            let h = need("embedding_length")?;
            o.insert("ple_embed_dim".into(), json!(h));
            for (k, key) in [
                ("ple_layer_multipliers", "ple.layer_multipliers"),
                ("ple_head_offsets", "ple.head_offsets"),
                ("ple_head_vocab_sizes", "ple.head_vocab_sizes"),
            ] {
                o.insert(k.into(), json!(arr(key).with_context(|| format!("GGUF metadata has no {key}"))?));
            }
        }
        if let Some(sec) = arr("rope.dimension_sections") {
            o.insert(
                "rope_parameters".into(),
                json!({
                    "rope_theta": self.arch_f64("rope.freq_base").unwrap_or(10_000_000.0),
                    "mrope_section": sec.iter().take(3).collect::<Vec<_>>(),
                    "mrope_interleaved": true,
                    "partial_rotary_factor": o.get("partial_rotary_factor").cloned().unwrap_or(json!(0.25)),
                }),
            );
        }
        Ok(())
    }

    /// The Gemma 4 text config (`Gemma4TextConfig` fields; the attention shape of the global
    /// layers comes from the per-layer KV head counts and the `key_length` / `key_length_swa` pair).
    /// MiniCPM5 MoE (`minicpm5_moe`): the transformers keys `crate::minicpm` reads.
    fn minicpm5_config(&self) -> Result<Json> {
        let need = |k: &str| {
            self.arch_u64(k)
                .with_context(|| format!("GGUF metadata has no {}.{k}", self.arch()))
        };
        let h = need("embedding_length")?;
        let heads = need("attention.head_count")?;
        let head_dim = self.arch_u64("attention.key_length").unwrap_or(h / heads.max(1));
        let rot = self.arch_u64("rope.dimension_count").unwrap_or(head_dim);
        if rot != head_dim {
            bail!("MiniCPM5 GGUF with partial RoPE ({rot} of {head_dim} dimensions) is not supported");
        }
        if let Some(t) = self.get(&format!("{}.rope.scaling.type", self.arch())).and_then(Value::as_str)
            && t != "none"
        {
            bail!("GGUF RoPE scaling {t:?} is not supported");
        }
        // llama.cpp's gating functions: 1 softmax, 2 sigmoid (its default here).
        if let Some(f) = self.arch_u64("expert_gating_func")
            && f != 2
        {
            bail!("MiniCPM5 GGUF expert gating function {f} is not supported (2, sigmoid, is)");
        }
        let norm = !matches!(self.get(&format!("{}.expert_weights_norm", self.arch())), Some(Value::Bool(false)));
        let vocab = self
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .and_then(|t| t.ne.get(1).copied())
            .or_else(|| self.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|a| a.len()))
            .context("GGUF has no token_embd.weight")?;
        Ok(json!({
            "model_type": "minicpm5_moe",
            "hidden_size": h,
            "intermediate_size": need("feed_forward_length")?,
            "moe_intermediate_size": need("expert_feed_forward_length")?,
            "num_hidden_layers": self.n_layers(),
            "num_attention_heads": heads,
            "num_key_value_heads": self.arch_u64("attention.head_count_kv").unwrap_or(heads),
            "head_dim": head_dim,
            "rms_norm_eps": self.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            "vocab_size": vocab,
            "rope_theta": self.arch_f64("rope.freq_base").unwrap_or(5_000_000.0),
            "tie_word_embeddings": self.has("token_embd.weight") && !self.has("output.weight"),
            "n_routed_experts": need("expert_count")?,
            "num_experts_per_tok": need("expert_used_count")?,
            "n_shared_experts": self.arch_u64("expert_shared_count").unwrap_or(0),
            "first_k_dense_replace": self.arch_u64("leading_dense_block_count").unwrap_or(1),
            "routed_scaling_factor": self.arch_f64("expert_weights_scale").filter(|&s| s > 0.0).unwrap_or(1.0),
            "norm_topk_prob": norm,
            "use_gated_attention": true,
            "eos_token_id": self.eos_ids(),
        }))
    }

    /// The Gemma 3 text config (`Gemma3TextConfig` fields) as llama.cpp reads a `gemma3` file
    /// (`src/models/gemma3.cpp`): sliding layers only when `attention.sliding_window` is there
    /// and positive, in the pattern of `attention.sliding_window_pattern` (per layer, or every
    /// n-th layer global; default 6: five local layers, then a global one); the local layers'
    /// RoPE base `rope.freq_base_swa` (default 10k) unscaled, the global ones' `rope.freq_base`
    /// with the linear `rope.scaling.factor` (8 on 4B and up); queries scaled by
    /// `1 / sqrt(head_dim)`, by `1 / sqrt(hidden / heads)` on the 27B (62 layers, llama.cpp's
    /// test, which is the release's `query_pre_attn_scalar` 168). The converter adds Gemma's
    /// `1 +` to every norm weight (`gemma3_gguf`). The vision tower is in a separate `mmproj`
    /// file and is not read.
    fn gemma3_config(&self) -> Result<Json> {
        let need = |k: &str| {
            self.arch_u64(k)
                .with_context(|| format!("GGUF metadata has no {}.{k}", self.arch()))
        };
        let n = self.n_layers();
        crate::config::check_layer_count(n)?;
        let h = need("embedding_length")?;
        let heads = need("attention.head_count")?;
        if heads == 0 {
            bail!("GGUF metadata: {}.attention.head_count is 0", self.arch());
        }
        let hd = self.arch_u64("attention.key_length").unwrap_or(256);
        if let Some(v) = self.arch_u64("attention.value_length")
            && v != hd
        {
            bail!("Gemma 3 GGUF with values of {v} and keys of {hd} is not supported");
        }
        let vocab = self
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .and_then(|t| t.ne.get(1).copied())
            .or_else(|| self.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|a| a.len()))
            .context("GGUF has no token_embd.weight")?;
        let window = self.arch_u64("attention.sliding_window").unwrap_or(0);
        let pattern = self.get(&format!("{}.attention.sliding_window_pattern", self.arch()));
        let sliding: Vec<bool> = match pattern {
            _ if window == 0 => vec![false; n],
            Some(Value::Array(v)) if v.len() == n => v.iter().map(|x| matches!(x, Value::Bool(true))).collect(),
            Some(Value::Array(v)) => bail!(
                "{}.attention.sliding_window_pattern has {} entries, expected {n}",
                self.arch(),
                v.len()
            ),
            // (llama.cpp: 0 makes every layer a sliding one.)
            p => {
                let k = p.and_then(Value::as_u64).unwrap_or(6) as usize;
                (0..n).map(|i| k == 0 || i % k < k - 1).collect()
            }
        };
        let rope_scaling = match self.get(&format!("{}.rope.scaling.type", self.arch())).and_then(Value::as_str) {
            None | Some("none") => Json::Null,
            Some("linear") => match self.arch_f64("rope.scaling.factor").filter(|f| *f != 0.0 && *f != 1.0) {
                Some(f) if f.is_finite() && f > 0.0 => json!({"rope_type": "linear", "factor": f}),
                Some(f) => bail!("GGUF RoPE scaling factor {f} is not supported"),
                None => Json::Null,
            },
            Some(t) => bail!("Gemma 3 GGUF RoPE scaling {t:?} is not supported (linear is)"),
        };
        let scalar = if n == 62 { h / heads } else { hd };
        Ok(json!({
            "model_type": "gemma3_text",
            "gemma3_gguf": true,
            "hidden_size": h,
            "intermediate_size": need("feed_forward_length")?,
            "num_hidden_layers": n,
            "num_attention_heads": heads,
            "num_key_value_heads": self.arch_u64("attention.head_count_kv").unwrap_or(heads),
            "head_dim": hd,
            "query_pre_attn_scalar": scalar,
            "rms_norm_eps": self.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            "vocab_size": vocab,
            "sliding_window": if window > 0 { window } else { 4096 },
            "layer_types": sliding.iter().map(|&s| if s { "sliding_attention" } else { "full_attention" }).collect::<Vec<_>>(),
            "rope_theta": self.arch_f64("rope.freq_base").unwrap_or(1_000_000.0),
            "rope_local_base_freq": self.arch_f64("rope.freq_base_swa").unwrap_or(10_000.0),
            "rope_scaling": rope_scaling,
            "final_logit_softcapping": self.arch_f64("final_logit_softcapping").filter(|&c| c != 0.0),
            "tie_word_embeddings": !self.has("output.weight"),
        }))
    }

    fn gemma4_config(&self) -> Result<Json> {
        let need = |k: &str| {
            self.arch_u64(k)
                .with_context(|| format!("GGUF metadata has no {}.{k}", self.arch()))
        };
        let n = self.n_layers();
        let vocab = self
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .and_then(|t| t.ne.get(1).copied())
            .context("GGUF has no token_embd.weight")?;
        let sliding: Vec<bool> = match self.arch_per_layer("attention.sliding_window_pattern") {
            Some(v) => v.iter().map(|x| matches!(x, Value::Bool(true))).collect(),
            None => (0..n).map(|i| (i + 1) % 6 != 0).collect(),
        };
        let kv: Vec<usize> = self
            .arch_per_layer("attention.head_count_kv")
            .context("GGUF metadata has no head_count_kv")?
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as usize)
            .collect();
        let ff: Vec<usize> = self
            .arch_per_layer("feed_forward_length")
            .context("GGUF metadata has no feed_forward_length")?
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as usize)
            .collect();
        let first_full = sliding.iter().position(|s| !s).unwrap_or(n - 1);
        let first_swa = sliding.iter().position(|s| *s).unwrap_or(0);
        let inter = *ff.iter().min().unwrap_or(&0);
        let h = need("embedding_length")?;
        let per_layer = self.arch_u64("embedding_length_per_layer_input").unwrap_or(0);
        // Global layers without a value projection read their keys as values.
        let k_eq_v = (0..n).any(|l| !sliding[l] && !self.has(&format!("blk.{l}.attn_v.weight")));
        let mut c = json!({
            "model_type": "gemma4_text",
            "hidden_size": h,
            "intermediate_size": inter,
            "use_double_wide_mlp": ff.iter().any(|&f| f > inter),
            "num_hidden_layers": n,
            "num_attention_heads": need("attention.head_count")?,
            "num_key_value_heads": kv[first_swa],
            "num_global_key_value_heads": kv[first_full],
            "attention_k_eq_v": k_eq_v,
            "head_dim": self.arch_u64("attention.key_length_swa").unwrap_or(256),
            "global_head_dim": self.arch_u64("attention.key_length").unwrap_or(512),
            "rms_norm_eps": self.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            "vocab_size": vocab,
            "vocab_size_per_layer_input": vocab,
            "hidden_size_per_layer_input": per_layer,
            "num_kv_shared_layers": self.arch_u64("attention.shared_kv_layers").unwrap_or(0),
            "sliding_window": self.arch_u64("attention.sliding_window").unwrap_or(512),
            "final_logit_softcapping": self.arch_f64("final_logit_softcapping"),
            "layer_types": sliding.iter().map(|&s| if s { "sliding_attention" } else { "full_attention" }).collect::<Vec<_>>(),
            "rope_parameters": {
                "full_attention": {
                    "rope_theta": self.arch_f64("rope.freq_base").unwrap_or(1_000_000.0),
                    "rope_type": "proportional",
                    "partial_rotary_factor": 0.25,
                },
                "sliding_attention": {
                    "rope_theta": self.arch_f64("rope.freq_base_swa").unwrap_or(10_000.0),
                    "rope_type": "default",
                },
            },
            "tie_word_embeddings": !self.has("output.weight"),
        });
        if let Some(e) = self.arch_u64("expert_count").filter(|&e| e > 0) {
            let o = c.as_object_mut().unwrap();
            o.insert("enable_moe_block".into(), json!(true));
            o.insert("num_experts".into(), json!(e));
            o.insert("top_k_experts".into(), json!(need("expert_used_count")?));
            o.insert("moe_intermediate_size".into(), json!(need("expert_feed_forward_length")?));
        }
        Ok(c)
    }

    /// The Mistral Large 4 text config (`MistralLarge4TextConfig` fields). llama.cpp stores the MLA
    /// shapes as the absorbed attention sees them: `key_length` = latent + rotary part,
    /// `key_length_mla` / `value_length_mla` = the per-head query-key / value sizes.
    fn mistral4_config(&self) -> Result<Json> {
        let need = |k: &str| {
            self.arch_u64(k)
                .with_context(|| format!("GGUF metadata has no {}.{k}", self.arch()))
        };
        let n = self.n_layers();
        // The embedding may sit in a later part of a split model: the vocabulary size key, else
        // the token list.
        let vocab = self
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .and_then(|t| t.ne.get(1).copied())
            .or_else(|| self.arch_u64("vocab_size"))
            .or_else(|| self.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|a| a.len()))
            .context("GGUF has no token_embd.weight")?;
        let split = self.get("split.count").and_then(Value::as_u64).unwrap_or(1) > 1;
        let flags = |k: &str| -> Vec<bool> {
            match self.arch_per_layer(k) {
                Some(v) => v.iter().map(|x| matches!(x, Value::Bool(true))).collect(),
                None => vec![true; n],
            }
        };
        let rope = flags("attention.rope_pattern");
        let full = flags("attention.indexer.types");
        let src: Vec<usize> = match self.arch_per_layer("attention.kv_source_map") {
            Some(v) => v.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect(),
            None => (0..n).collect(),
        };
        // 1 = softmax (llama.cpp's LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX), this model's router.
        if let Some(g) = self.arch_u64("expert_gating_func")
            && g != 1
        {
            bail!("GGUF mistral-large4 with expert gating function {g} is not supported (softmax only)");
        }
        if matches!(self.get(&format!("{}.expert_weights_norm", self.arch())), Some(Value::Bool(false))) {
            bail!("GGUF mistral-large4 without normalized expert weights is not supported");
        }
        let rot = need("rope.dimension_count")?;
        let qk = need("attention.key_length_mla")?;
        let theta = self.arch_f64("rope.freq_base").unwrap_or(10_000.0);
        let rope_parameters = match self.get(&format!("{}.rope.scaling.type", self.arch())).and_then(Value::as_str) {
            Some("yarn") => json!({
                "rope_type": "yarn",
                "rope_theta": theta,
                "factor": self.arch_f64("rope.scaling.factor").unwrap_or(1.0),
                "original_max_position_embeddings": self.arch_u64("rope.scaling.original_context_length").unwrap_or(4096),
                "beta_fast": self.arch_f64("rope.scaling.yarn_beta_fast").unwrap_or(32.0),
                "beta_slow": self.arch_f64("rope.scaling.yarn_beta_slow").unwrap_or(1.0),
                // llama.cpp's converter only takes YaRN without magnitude scaling for this model.
                "attention_factor": 1.0,
            }),
            None | Some("none") => json!({"rope_type": "default", "rope_theta": theta}),
            Some(t) => bail!("GGUF RoPE scaling {t:?} is not supported for mistral-large4"),
        };
        Ok(json!({
            "model_type": "mistral_large4_text",
            "hidden_size": need("embedding_length")?,
            "intermediate_size": self.arch_u64("feed_forward_length").unwrap_or(0),
            "moe_intermediate_size": need("expert_feed_forward_length")?,
            "num_hidden_layers": n,
            "num_attention_heads": need("attention.head_count")?,
            "vocab_size": vocab,
            "rms_norm_eps": self.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
            "kv_lora_rank": need("attention.kv_lora_rank")?,
            "qk_rope_head_dim": rot,
            "qk_nope_head_dim": qk - rot,
            "v_head_dim": need("attention.value_length_mla")?,
            "n_routed_experts": need("expert_count")?,
            "num_experts_per_tok": need("expert_used_count")?,
            "n_shared_experts": self.arch_u64("expert_shared_count").unwrap_or(1),
            "routed_scaling_factor": self.arch_f64("expert_weights_scale").unwrap_or(1.0),
            "n_group": self.arch_u64("expert_group_count").unwrap_or(1),
            "topk_group": self.arch_u64("expert_group_used_count").unwrap_or(1),
            "first_k_dense_replace": self.arch_u64("leading_dense_block_count").unwrap_or(1),
            "index_topk": need("attention.indexer.top_k")?,
            "index_head_dim": need("attention.indexer.key_length")?,
            "index_n_heads": need("attention.indexer.head_count")?,
            "indexer_types": full.iter().map(|&f| if f { "full" } else { "shared" }).collect::<Vec<_>>(),
            "no_rope_layers": rope.iter().map(|&r| r as u8).collect::<Vec<_>>(),
            "kv_source_layers": src,
            "final_logit_softcapping": self.arch_f64("final_logit_softcapping"),
            // (In a split model the head may be in another part; the loader looks for it.)
            "tie_word_embeddings": !split && !self.has("output.weight"),
            "rope_parameters": rope_parameters,
            "indexer_norm_eps": self.arch_f64("attention.layer_norm_epsilon").unwrap_or(1e-6),
        }))
    }

    /// The DeepSeek V4 config (`config.json` keys of deepseek-ai/DeepSeek-V4-Flash).
    pub(crate) fn deepseek4_config(&self) -> Result<Json> {
        let need = |k: &str| {
            self.arch_u64(k)
                .with_context(|| format!("GGUF metadata has no {}.{k}", self.arch()))
        };
        // A DSpark draft (`dflash`, window-only stages) may leave the indexer's keys out, as
        // llama.cpp's conversion of DeepSeek V4.1's does.
        let index = |k: &str, or: usize| match self.arch_u64(k) {
            None if self.arch() == "dflash" => Ok(or),
            _ => need(k),
        };
        let vocab = self
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .and_then(|t| t.ne.get(1).copied())
            .or_else(|| self.arch_u64("vocab_size"))
            .or_else(|| self.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|a| a.len()))
            .context("GGUF has no token_embd.weight")?;
        let split = self.get("split.count").and_then(Value::as_u64).unwrap_or(1) > 1;
        // llama.cpp's gating functions: 1 softmax, 2 sigmoid, 4 sqrt(softplus).
        let scoring = match self.arch_u64("expert_gating_func") {
            Some(1) => "softmax",
            Some(2) => "sigmoid",
            Some(4) | None => "sqrtsoftplus",
            Some(g) => bail!("GGUF deepseek4 with expert gating function {g} is not supported"),
        };
        let first = |k: &str| match self.get(&format!("{}.{k}", self.arch())) {
            Some(Value::Array(a)) => a.first().and_then(Value::as_f64),
            Some(v) => v.as_f64(),
            None => None,
        };
        let ratios: Vec<u64> = self
            .get(&format!("{}.attention.compress_ratios", self.arch()))
            .and_then(Value::as_array)
            .context("GGUF deepseek4 has no attention.compress_ratios")?
            .iter()
            .map(|v| v.as_u64().unwrap_or(0))
            .collect();
        let rope_scaling = match self.get(&format!("{}.rope.scaling.type", self.arch())).and_then(Value::as_str) {
            Some("yarn") => json!({
                "type": "yarn",
                "factor": self.arch_f64("rope.scaling.factor").unwrap_or(1.0),
                "original_max_position_embeddings": self.arch_u64("rope.scaling.original_context_length").unwrap_or(0),
                "beta_fast": self.arch_f64("rope.scaling.yarn_beta_fast").unwrap_or(32.0),
                "beta_slow": self.arch_f64("rope.scaling.yarn_beta_slow").unwrap_or(1.0),
            }),
            None | Some("none") => Json::Null,
            Some(t) => bail!("GGUF RoPE scaling {t:?} is not supported for deepseek4"),
        };
        Ok(json!({
            "model_type": "deepseek_v4",
            "hidden_size": need("embedding_length")?,
            "num_hidden_layers": self.n_layers(),
            "num_attention_heads": need("attention.head_count")?,
            "head_dim": need("attention.key_length")?,
            "qk_rope_head_dim": need("rope.dimension_count")?,
            "q_lora_rank": need("attention.q_lora_rank")?,
            "o_groups": need("attention.output_group_count")?,
            "o_lora_rank": need("attention.output_lora_rank")?,
            "vocab_size": vocab,
            "rms_norm_eps": self.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            "n_routed_experts": need("expert_count")?,
            "n_shared_experts": self.arch_u64("expert_shared_count").unwrap_or(1),
            "num_experts_per_tok": need("expert_used_count")?,
            "moe_intermediate_size": need("expert_feed_forward_length")?,
            "routed_scaling_factor": self.arch_f64("expert_weights_scale").unwrap_or(1.0),
            "scoring_func": scoring,
            "norm_topk_prob": !matches!(self.get(&format!("{}.expert_weights_norm", self.arch())), Some(Value::Bool(false))),
            "swiglu_limit": first("swiglu_clamp_exp").unwrap_or(0.0),
            "num_hash_layers": self.arch_u64("hash_layer_count").unwrap_or(0),
            "sliding_window": need("attention.sliding_window")?,
            "compress_ratios": ratios,
            "compress_rope_theta": self.arch_f64("attention.compress_rope_freq_base").unwrap_or(160_000.0),
            "rope_theta": self.arch_f64("rope.freq_base").unwrap_or(10_000.0),
            "rope_scaling": rope_scaling,
            "index_n_heads": index("attention.indexer.head_count", 1)?,
            "index_head_dim": index("attention.indexer.key_length", need("attention.key_length")?)?,
            "index_topk": index("attention.indexer.top_k", 0)?,
            "hc_mult": self.arch_u64("hyper_connection.count").unwrap_or(4),
            "hc_sinkhorn_iters": self.arch_u64("hyper_connection.sinkhorn_iterations").unwrap_or(20),
            "hc_eps": self.arch_f64("hyper_connection.epsilon").unwrap_or(1e-6),
            // (In a split model the head may be in another part; the loader looks for it.)
            "tie_word_embeddings": !split && !self.has("output.weight"),
        }))
    }

    /// End-of-generation token ids.
    pub fn eos_ids(&self) -> Vec<u32> {
        let mut v: Vec<u32> = ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"]
            .iter()
            .filter_map(|k| self.get(k).and_then(Value::as_u64).map(|x| x as u32))
            .collect();
        v.dedup();
        // Gemma 3: the release's `generation_config.json` ends on `<eos>` and `<end_of_turn>`
        // (llama.cpp finds the latter by its text; ggml-org's files give `<eos>`, unsloth's
        // `<end_of_turn>`).
        if self.arch() == "gemma3"
            && let Some(tokens) = self.get("tokenizer.ggml.tokens").and_then(Value::as_array)
        {
            for name in ["<eos>", "<end_of_turn>"] {
                if let Some(id) = tokens.iter().position(|t| t.as_str() == Some(name))
                    && !v.contains(&(id as u32))
                {
                    v.push(id as u32);
                }
            }
        }
        v
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.get("tokenizer.chat_template").and_then(Value::as_str)
    }

    /// A Hugging Face `tokenizer.json` equivalent to the GGUF vocabulary (byte-level BPE).
    pub fn tokenizer_json(&self) -> Result<Json> {
        Ok(self.bpe_spec()?.into_json())
    }

    fn same_tokenizer(&self, other: &Header) -> bool {
        fn fields(h: &Header) -> impl Iterator<Item = (&String, &Value)> {
            h.meta.iter().filter(|(name, _)| name.starts_with("tokenizer."))
        }
        self.arch() == other.arch() && fields(self).eq(fields(other))
    }

    fn bpe_spec(&self) -> Result<BpeSpec<'_>> {
        let model = self.get("tokenizer.ggml.model").and_then(Value::as_str).unwrap_or("");
        if model == "gemma4" {
            return self.gemma4_bpe();
        }
        if model == "llama" && self.arch() == "gemma3" {
            return self.gemma3_spm();
        }
        if model != "gpt2" {
            bail!("GGUF tokenizer model {model:?} is not supported (only byte-level BPE, \"gpt2\")");
        }
        let pre = self.get("tokenizer.ggml.pre").and_then(Value::as_str).unwrap_or("");
        if pre == "kimi-k2" {
            return self.kimi_bpe();
        }
        // Mistral 5's tekken vocabulary is a tiktoken one too: its ids are the ranks.
        if matches!(self.arch(), "nemochonk" | "mistral5") {
            return self.tekken_rank_bpe();
        }
        // Llama 3 and Mistral's tekken (as their tokenizer.json): no normalizer, and a word found
        // whole in the vocabulary is one token whatever the merges say (`ignore_merges`).
        // (Inkling-2: the GPT-4o split of MiniMax's, `ignore_merges`, no normalizer; `llama4`, the
        // name llama.cpp's converter gives Muse Glimmer's tokenizer, is the same split over the
        // same vocabulary. Qwen4: Qwen3.5's
        // split and vocabulary, tiktoken-encoded: `ignore_merges`, no normalizer, as its
        // `tokenizer-compat/tokenizer.json` and llama.cpp's `qwen4`.)
        let whole_words = matches!(
            pre,
            "llama-bpe" | "glm4" | "tekken" | "tekken-num3" | "pixtral" | "inkling2" | "llama4" | "qwen4"
        );
        let tekken = matches!(pre, "tekken" | "tekken-num3" | "pixtral");
        // DeepSeek V3 / V4: digits in groups of up to three and CJK runs split off first, no
        // normalizer.
        let deepseek = matches!(pre, "deepseek-v3" | "joyai-llm");
        // MiniCPM5: digits in groups of up to three split off first, no normalizer.
        let minicpm5 = pre == "minicpm5";
        // Granite (as its tokenizer.json): GPT-2's ByteLevel split, no normalizer.
        let gpt2 = pre == "granite-docling";
        use crate::tokenizer::regex::split;
        let regex = match pre {
            "deepseek-v3" | "joyai-llm" => {
                r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##
            }
            "tekken" | "pixtral" => split::TEKKEN,
            // Numbers in right-aligned groups of three digits (Mistral Large 4).
            "tekken-num3" => split::TEKKEN_NUM3,
            "qwen35" | "qwen4" => split::QWEN35,
            // MiniMax M2 / M3 (as its tokenizer.json): the GPT-4o split with digits in threes.
            "minimax-m2" | "inkling2" | "llama4" => split::GPT4O,
            "qwen2" => split::QWEN2,
            "minicpm5" => split::MINICPM5,
            // (GLM-4 / GLM-5 use the same split.)
            "llama-bpe" | "glm4" => split::LLAMA,
            "granite-docling" => r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
            p => bail!(
                "GGUF pre-tokenizer {p:?} is not supported (qwen35, qwen4, qwen2, llama-bpe, granite-docling, tekken, tekken-num3, deepseek-v3, joyai-llm, minimax-m2, inkling2, llama4 and minicpm5 are)"
            ),
        };
        let tokens = self
            .get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .context("GGUF has no tokenizer.ggml.tokens")?;
        let types = self.get("tokenizer.ggml.token_type").and_then(Value::as_array);
        let merges: Vec<&str> = self
            .get("tokenizer.ggml.merges")
            .and_then(Value::as_array)
            .context("GGUF has no tokenizer.ggml.merges")?
            .iter()
            .filter_map(Value::as_str)
            .collect();
        let mut vocab = std::collections::HashMap::with_capacity(tokens.len());
        let mut added = Vec::new();
        for (id, t) in tokens.iter().enumerate() {
            let s = t.as_str().context("non-string token")?;
            // 1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte.
            match types.and_then(|ty| ty.get(id)).and_then(Value::as_u64).unwrap_or(1) {
                3 | 4 => {
                    let special = types.and_then(|ty| ty[id].as_u64()) == Some(3)
                        && !(pre == "joyai-llm" && deepseek41_plain_added(id, tokens.len()));
                    added.push(json!({"id": id, "content": s, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": special}));
                    // Tekken numbers its specials first (0..1000), DeepSeek's BOS / EOS / pad are
                    // 0..3 (MiniCPM5: 0..21): the model vocabulary must hold them too, or the tokenizer renumbers
                    // the added tokens after it.
                    if tekken || deepseek || minicpm5 {
                        vocab.insert(s.to_string(), u32::try_from(id)?);
                    }
                }
                5 => {}
                _ => {
                    vocab.insert(s.to_string(), u32::try_from(id)?);
                }
            }
        }
        let byte_level = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
        let split = |r: &str| json!({"type": "Split", "pattern": {"Regex": r}, "behavior": "Isolated", "invert": false});
        let mut pretok = Vec::new();
        if deepseek {
            pretok.push(split(r"\p{N}{1,3}"));
            pretok.push(split("[一-龥぀-ゟ゠-ヿ]+"));
        }
        if minicpm5 {
            pretok.push(split(r"\p{N}{1,3}"));
        }
        pretok.push(split(regex));
        pretok.push(byte_level.clone());
        let settings = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": if whole_words || deepseek || gpt2 || minicpm5 { Json::Null } else { json!({"type": "NFC"}) },
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": pretok},
            "post_processor": byte_level,
            "decoder": byte_level,
            "model": {
                "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "",
                "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false, "ignore_merges": whole_words,
            },
        });
        Ok(BpeSpec {
            settings,
            vocab,
            merges: BpeMerges::Text(merges),
        })
    }

    /// Mistral 5 (`tekken-num3` of a `nemochonk` or `mistral5` file): the tekken vocabulary as
    /// byte-level BPE whose merges follow tiktoken's ranks, which are the ids, as
    /// [`crate::mistral5::tekken_json`] builds it from `tekken.json` (the file's own merge list
    /// is an approximation of them and is not used). A control token is special; a user-defined
    /// one (`[THINK]`, `[/THINK]`) is kept in decoded text.
    fn tekken_rank_bpe(&self) -> Result<BpeSpec<'_>> {
        let tokens = self
            .get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .context("GGUF has no tokenizer.ggml.tokens")?;
        let types = self.get("tokenizer.ggml.token_type").and_then(Value::as_array);
        let (mut normal, mut added) = (Vec::new(), Vec::new());
        for (id, t) in tokens.iter().enumerate() {
            let s = t.as_str().context("non-string token")?;
            // 1 normal, 3 control, 4 user-defined, 5 unused.
            match types.and_then(|ty| ty.get(id)).and_then(Value::as_u64).unwrap_or(1) {
                // (mistral-common: `[THINK]` and `[/THINK]` are no control tokens. Conversions
                // mark every special token as one.)
                ty @ (3 | 4) => added.push((s.to_string(), id as u32, ty == 3 && !matches!(s, "[THINK]" | "[/THINK]"))),
                5 => {}
                _ => normal.push((s, id as u32)),
            }
        }
        crate::kimi::ranked_bpe(normal.iter().copied(), &added, crate::mistral5::tiny::TEKKEN_PATTERN, true)
    }

    /// Kimi K2 / K3 (`kimi-k2`): the tiktoken vocabulary as byte-level BPE whose merges follow
    /// tiktoken's ranks (the file's own merge list is an approximation of them and is not used).
    fn kimi_bpe(&self) -> Result<BpeSpec<'_>> {
        let tokens = self
            .get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .context("GGUF has no tokenizer.ggml.tokens")?;
        let types = self.get("tokenizer.ggml.token_type").and_then(Value::as_array);
        let (mut normal, mut added) = (Vec::new(), Vec::new());
        for (id, t) in tokens.iter().enumerate() {
            let s = t.as_str().context("non-string token")?;
            // 1 normal, 3 control, 4 user-defined, 5 unused.
            match types.and_then(|ty| ty.get(id)).and_then(Value::as_u64).unwrap_or(1) {
                3 | 4 => added.push((s.to_string(), id as u32, true)),
                5 => {}
                _ => normal.push((s, id as u32)),
            }
        }
        crate::kimi::ranked_bpe(normal.iter().copied(), &added, crate::kimi::PRETOKENIZER, false)
    }

    /// Gemma 3's `tokenizer.json` (as transformers converts the release's SentencePiece model)
    /// from llama.cpp's copy of that model: `tokenizer.ggml.model` "llama", the pieces with
    /// their scores and types and no merges. The converter wrote the added tokens (control and
    /// user-defined) with a score of -1000 and the user-defined ones with spaces for `▁`; the
    /// SentencePiece model has 0 for those scores and the `▁`. The merges are transformers'
    /// (`generate_merges`): every split of a piece into two pieces, by the scores of the pieces
    /// split, longer left then right parts first, then by piece and part ids. On the release's
    /// vocabulary this gives its `tokenizer.json`'s 514,906 merges in order and its vocabulary.
    /// The added tokens are special as there: the control tokens other than `<mask>` and the
    /// `<unusedN>` ones.
    fn gemma3_spm(&self) -> Result<BpeSpec<'_>> {
        use std::borrow::Cow;
        let tokens = self
            .get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .context("GGUF has no tokenizer.ggml.tokens")?;
        let types = self
            .get("tokenizer.ggml.token_type")
            .and_then(Value::as_array)
            .context("GGUF has no tokenizer.ggml.token_type")?;
        let scores = self
            .get("tokenizer.ggml.scores")
            .and_then(Value::as_array)
            .context("GGUF has no tokenizer.ggml.scores")?;
        if types.len() != tokens.len() || scores.len() != tokens.len() {
            bail!(
                "GGUF vocabulary: {} tokens, {} types, {} scores",
                tokens.len(),
                types.len(),
                scores.len()
            );
        }
        let added_kind = |i: usize| matches!(types[i].as_u64(), Some(3 | 4));
        let mut pieces: Vec<Cow<'_, str>> = Vec::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            let s = t.as_str().context("non-string token")?;
            pieces.push(if types[i].as_u64() == Some(4) && s.contains(' ') {
                Cow::Owned(s.replace(' ', "\u{2581}"))
            } else {
                Cow::Borrowed(s)
            });
        }
        let mut vocab = std::collections::HashMap::with_capacity(pieces.len());
        let mut added = Vec::new();
        for (id, p) in pieces.iter().enumerate() {
            if vocab.insert(p.to_string(), u32::try_from(id)?).is_some() {
                bail!("GGUF vocabulary has {p:?} twice");
            }
            if added_kind(id) {
                let unused = p
                    .strip_prefix("<unused")
                    .and_then(|r| r.strip_suffix('>'))
                    .is_some_and(|n| n.parse::<u32>().is_ok());
                let special = types[id].as_u64() == Some(3) && !unused && p != "<mask>";
                added.push(json!({"id": id, "content": p, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": special}));
            }
        }
        let score = |i: usize| if added_kind(i) { 0.0 } else { scores[i].as_f64().unwrap_or(0.0) };
        // (Left and right parts, the score of the piece split, the parts' lengths in characters.)
        type Merge<'a> = (Cow<'a, str>, Cow<'a, str>, f64, usize, usize);
        let mut merges: Vec<Merge<'_>> = Vec::new();
        let mut local = Vec::new();
        for (i, p) in pieces.iter().enumerate() {
            local.clear();
            for (k, _) in p.char_indices().skip(1) {
                if let (Some(&l), Some(&r)) = (vocab.get(&p[..k]), vocab.get(&p[k..])) {
                    local.push((l, r, k));
                }
            }
            local.sort_unstable();
            for &(_, _, k) in &local {
                let (l, r) = match p {
                    Cow::Borrowed(s) => (Cow::Borrowed(&s[..k]), Cow::Borrowed(&s[k..])),
                    Cow::Owned(s) => (Cow::Owned(s[..k].to_string()), Cow::Owned(s[k..].to_string())),
                };
                let (nl, nr) = (l.chars().count(), r.chars().count());
                merges.push((l, r, score(i), nl, nr));
            }
        }
        // (Stable: equal keys keep the order above, as Python's sort.)
        merges.sort_by(|a, b| b.2.total_cmp(&a.2).then(b.3.cmp(&a.3)).then(b.4.cmp(&a.4)));
        let merges = merges.into_iter().map(|(l, r, ..)| (l, r)).collect();
        let unk = self
            .get("tokenizer.ggml.unknown_token_id")
            .and_then(Value::as_u64)
            .and_then(|i| pieces.get(i as usize))
            .map_or("<unk>".to_string(), |p| p.to_string());
        let bos = self
            .get("tokenizer.ggml.bos_token_id")
            .and_then(Value::as_u64)
            .and_then(|i| pieces.get(i as usize).map(|p| (i, p.to_string())));
        let add_bos = !matches!(self.get("tokenizer.ggml.add_bos_token"), Some(Value::Bool(false)));
        let post = match bos {
            Some((id, b)) if add_bos => json!({
                "type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": b, "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
                "pair": [
                    {"SpecialToken": {"id": b, "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": b, "type_id": 1}}, {"Sequence": {"id": "B", "type_id": 1}},
                ],
                "special_tokens": {b.clone(): {"id": b, "ids": [id], "tokens": [b]}},
            }),
            _ => Json::Null,
        };
        let settings = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
            "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false},
            "post_processor": post,
            "decoder": {"type": "Sequence", "decoders": [
                {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
            ]},
            "model": {
                "type": "BPE", "dropout": null, "unk_token": unk, "continuing_subword_prefix": null,
                "end_of_word_suffix": null, "fuse_unk": true, "byte_fallback": true, "ignore_merges": false,
            },
        });
        Ok(BpeSpec {
            settings,
            vocab,
            merges: BpeMerges::Cows(merges),
        })
    }

    /// Gemma 4's `tokenizer.json`: SentencePiece-style BPE over `▁`-for-space text with byte
    /// fallback, rebuilt from the GGUF vocabulary and merges (control and user-defined tokens are
    /// the added tokens).
    fn gemma4_bpe(&self) -> Result<BpeSpec<'_>> {
        let tokens = self
            .get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .context("GGUF has no tokenizer.ggml.tokens")?;
        let types = self.get("tokenizer.ggml.token_type").and_then(Value::as_array);
        let mut vocab = std::collections::HashMap::with_capacity(tokens.len());
        let mut added = Vec::new();
        for (id, t) in tokens.iter().enumerate() {
            let s = t.as_str().context("non-string token")?;
            if let Some(3 | 4) = types.and_then(|ty| ty.get(id)).and_then(Value::as_u64) {
                added.push(json!({"id": id, "content": s, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}));
            }
            vocab.insert(s.to_string(), u32::try_from(id)?);
        }
        let merges = self
            .get("tokenizer.ggml.merges")
            .and_then(Value::as_array)
            .context("GGUF has no tokenizer.ggml.merges")?
            .iter()
            .filter_map(Value::as_str)
            .map(|m| m.split_once(' ').unwrap_or((m, "")))
            .collect();
        let unk = self
            .get("tokenizer.ggml.unknown_token_id")
            .and_then(Value::as_u64)
            .and_then(|i| tokens.get(i as usize))
            .and_then(Value::as_str)
            .unwrap_or("<unk>");
        let settings = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
            "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false},
            "post_processor": null,
            "decoder": {"type": "Sequence", "decoders": [
                {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
            ]},
            "model": {
                "type": "BPE", "dropout": null, "unk_token": unk, "continuing_subword_prefix": null,
                "end_of_word_suffix": null, "fuse_unk": true, "byte_fallback": true, "ignore_merges": false,
            },
        });
        Ok(BpeSpec {
            settings,
            vocab,
            merges: BpeMerges::Pairs(merges),
        })
    }

    pub fn tokenizer(&self) -> Result<crate::tokenizer::Tokenizer> {
        self.bpe_spec()?.build().map_err(|e| anyhow::anyhow!("GGUF tokenizer: {e}"))
    }
}

/// Whether token `id` of DeepSeek V4.1's vocabulary (`vocab` tokens: the release's 129280) is
/// an added token that its `tokenizer.json` does not mark special: the chat format's own
/// (`<｜System｜>` 128799 through `<｜read_url｜>` 128845: `<｜User｜>`, `<｜Assistant｜>`, the
/// reminder and task tokens, ...) and the image placeholder with the six tokens after it
/// (129264 through 129270). llama.cpp's converter writes those that look like special tokens
/// (`<｜...｜>`, `<|...|>`: 49 of the 54) as control tokens, which a tokenizer rebuilt from the
/// header would then drop from a decode that skips special tokens, where the official
/// tokenizer keeps them (and DeepSeek's `generate.py` decodes a reply with every token).
/// Their ids and their encoding do not depend on this. A vocabulary of another size (a test
/// model's) is taken as its header says.
pub(crate) fn deepseek41_plain_added(id: usize, vocab: usize) -> bool {
    vocab == 129280 && matches!(id, 128799..=128845 | 129264..=129270)
}

/// The Hugging Face name and shape of GGUF tensor `t` (None for tensors the loaders do not use).
/// Shapes are given in PyTorch order (the reverse of ggml's `ne`).
pub fn hf_tensor(arch: &str, t: &Tensor, n_layers: usize) -> Option<(String, Vec<usize>)> {
    // DeepSeek V4: read in DeepSeek's own naming (as its safetensors release).
    if arch == "deepseek4" {
        return crate::deepseek4::gguf_name(&t.name, &t.ne);
    }
    if arch == "deepseek41" {
        return crate::deepseek4::gguf_name_v41(&t.name, &t.ne);
    }
    // GLM-5.3 / GLM-5.3-Flash: the release's naming.
    if matches!(arch, "glm5-next" | "glm-dsa") {
        return crate::glm5::gguf_name(&t.name, &t.ne, n_layers);
    }
    if matches!(arch, "kimi-k3" | "kimi-k31") {
        return crate::kimi::gguf_name(&t.name, &t.ne);
    }
    // Inkling-2: the release's naming.
    if matches!(arch, "inkling2" | "inkling2_loop") {
        return crate::inkling::gguf_name(&t.name, &t.ne);
    }
    // Muse Glimmer: the release's naming.
    if arch == "muse-glimmer" {
        return crate::glimmer::gguf_name(&t.name, &t.ne);
    }
    // Nemotron-H: transformers' naming.
    if matches!(arch, "nemotron_h" | "nemotron_h_moe") {
        return crate::nemotron::gguf_name(&t.name, &t.ne, n_layers);
    }
    // Mistral 5 (NemoChonk): Mistral's naming, by block.
    if arch == "nemochonk" {
        return crate::mistral5::gguf_name(&t.name, &t.ne, n_layers);
    }
    if arch == "mistral5" {
        return crate::mistral5::gguf_name_fork(&t.name, &t.ne, n_layers);
    }
    let mut shape: Vec<usize> = t.ne.iter().rev().copied().collect();
    let name = match t.name.as_str() {
        "token_embd.weight" => "model.embed_tokens.weight".to_string(),
        "output_norm.weight" => "model.norm.weight".to_string(),
        "output.weight" => "lm_head.weight".to_string(),
        // Llama 3: the divisor of each RoPE frequency (the llama3 scaling, see the module docs).
        "rope_freqs.weight" => "rope_freqs".to_string(),
        "per_layer_token_embd.weight" if arch == "qwen4exp" => "model.ngram_embedding.weight".to_string(),
        // Gemma 4 E2B / E4B per-layer embeddings.
        "per_layer_token_embd.weight" => "model.embed_tokens_per_layer.weight".to_string(),
        "per_layer_model_proj.weight" => "model.per_layer_model_projection.weight".to_string(),
        "per_layer_proj_norm.weight" => "model.per_layer_projection_norm.weight".to_string(),
        // FastMTP sidecars: draft-vocabulary index -> target token id (for a trimmed output head).
        "d2t" => "mtp.d2t".to_string(),
        // Qwen4-Exp: the final hyper-connection mixer (in place of the output norm) and the
        // n-gram hash embedding table.
        "output_hc_norm.weight" if arch == "qwen4exp" => "model.hyper_connection_mixer.hc_norm.weight".to_string(),
        "output_hc_down.weight" if arch == "qwen4exp" => "model.hyper_connection_mixer.input_mix_weight_down.weight".to_string(),
        "output_hc_up.weight" if arch == "qwen4exp" => "model.hyper_connection_mixer.input_mix_weight_up.weight".to_string(),
        n => {
            let rest = n.strip_prefix("blk.")?;
            let (l, rest) = rest.split_once('.')?;
            let l: usize = l.parse().ok()?;
            let mtp = l >= n_layers;
            let (base, suffix) = rest.rsplit_once('.').unwrap_or((rest, ""));
            if mtp {
                let top = match base {
                    "nextn.eh_proj" => Some("mtp.fc.weight"),
                    "nextn.enorm" => Some("mtp.pre_fc_norm_embedding.weight"),
                    "nextn.hnorm" => Some("mtp.pre_fc_norm_hidden.weight"),
                    "nextn.shared_head_norm" => Some("mtp.norm.weight"),
                    "nextn.embed_tokens" => Some("mtp.embed_tokens.weight"),
                    "nextn.shared_head_head" => Some("mtp.lm_head.weight"),
                    _ => None,
                };
                if let Some(top) = top {
                    return Some((top.to_string(), shape));
                }
            }
            if arch == "qwen4exp"
                && let Some(n) = qwen4exp_name(base, suffix, &mut shape, &t.ne)
            {
                return Some((
                    match n.strip_prefix('/') {
                        Some(top) => top.to_string(),
                        None if mtp => format!("mtp.layers.{}.{n}", l - n_layers),
                        None => format!("model.layers.{l}.{n}"),
                    },
                    shape,
                ));
            }
            let hf = match (arch, base) {
                // Gemma 3 has the dense subset of Gemma 4's names.
                ("gemma4" | "gemma3", _) => {
                    let n = match (base, suffix) {
                        ("ffn_norm", _) => "pre_feedforward_layernorm.weight",
                        ("post_ffw_norm", _) => "post_feedforward_layernorm.weight",
                        ("post_ffw_norm_1", _) => "post_feedforward_layernorm_1.weight",
                        ("pre_ffw_norm_2", _) => "pre_feedforward_layernorm_2.weight",
                        ("post_ffw_norm_2", _) => "post_feedforward_layernorm_2.weight",
                        ("ffn_gate_inp", "scale") => "router.scale",
                        ("ffn_gate_inp", _) => "router.proj.weight",
                        ("ffn_down_exps", "scale") => "router.per_expert_scale",
                        ("ffn_gate_up_exps", _) => "experts.gate_up_proj",
                        ("ffn_gate_exps", _) => "experts.gate_proj",
                        ("ffn_up_exps", _) => "experts.up_proj",
                        ("ffn_down_exps", _) => "experts.down_proj",
                        ("layer_output_scale", _) => "layer_scalar",
                        ("inp_gate", _) => "per_layer_input_gate.weight",
                        ("proj", _) => "per_layer_projection.weight",
                        ("post_norm", _) => "post_per_layer_input_norm.weight",
                        _ => "",
                    };
                    if !n.is_empty() {
                        return Some((format!("model.layers.{l}.{n}"), shape));
                    }
                    match base {
                        "attn_norm" => "input_layernorm.weight",
                        "post_attention_norm" => "post_attention_layernorm.weight",
                        "attn_q" => "self_attn.q_proj.weight",
                        "attn_k" => "self_attn.k_proj.weight",
                        "attn_v" => "self_attn.v_proj.weight",
                        "attn_output" => "self_attn.o_proj.weight",
                        "attn_q_norm" => "self_attn.q_norm.weight",
                        "attn_k_norm" => "self_attn.k_norm.weight",
                        "ffn_gate" => "mlp.gate_proj.weight",
                        "ffn_up" => "mlp.up_proj.weight",
                        "ffn_down" => "mlp.down_proj.weight",
                        _ => return None,
                    }
                }
                // Mistral Large 4: MLA with kv_b split per head into `attn_k_b` (`[n_head, latent,
                // nope]`, transposed for the absorbed query) and `attn_v_b` (`[n_head, v, latent]`),
                // per-head query scaling (SSMax), the DSA indexer.
                ("mistral-large4", _) => {
                    let n = match (base, suffix) {
                        ("attn_norm", _) => "input_layernorm.weight",
                        ("ffn_norm", _) => "post_attention_layernorm.weight",
                        ("attn_q", _) => "self_attn.q_proj.weight",
                        ("attn_kv_a_mqa", _) => "self_attn.kv_a_proj_with_mqa.weight",
                        ("attn_kv_a_norm", _) => "self_attn.kv_a_layernorm.weight",
                        ("attn_k_b", _) => "self_attn.k_b",
                        ("attn_v_b", _) => "self_attn.v_b",
                        ("attn_output", _) => "self_attn.o_proj.weight",
                        ("attn_ssmax", "bias") => "self_attn.softmax_scaling.bias",
                        ("attn_ssmax", _) => "self_attn.softmax_scaling.scale",
                        ("indexer.q_norm", "bias") => "self_attn.indexer.q_input_norm.bias",
                        ("indexer.q_norm", _) => "self_attn.indexer.q_input_norm.weight",
                        ("indexer.attn_q_b", _) => "self_attn.indexer.wq_b.weight",
                        ("indexer.attn_k", _) => "self_attn.indexer.wk.weight",
                        ("indexer.k_norm", "bias") => "self_attn.indexer.k_norm.bias",
                        ("indexer.k_norm", _) => "self_attn.indexer.k_norm.weight",
                        ("indexer.proj", _) => "self_attn.indexer.weights_proj.weight",
                        ("indexer.ssmax", "bias") => "self_attn.indexer.softmax_scaling.bias",
                        ("indexer.ssmax", _) => "self_attn.indexer.softmax_scaling.scale",
                        ("ffn_gate", _) => "mlp.gate_proj.weight",
                        ("ffn_up", _) => "mlp.up_proj.weight",
                        ("ffn_down", _) => "mlp.down_proj.weight",
                        ("ffn_gate_inp", _) => "mlp.gate.weight",
                        ("ffn_gate_exps", _) => "mlp.experts.gate_proj",
                        ("ffn_up_exps", _) => "mlp.experts.up_proj",
                        ("ffn_down_exps", _) => "mlp.experts.down_proj",
                        ("ffn_gate_shexp", _) => "mlp.shared_experts.gate_proj.weight",
                        ("ffn_up_shexp", _) => "mlp.shared_experts.up_proj.weight",
                        ("ffn_down_shexp", _) => "mlp.shared_experts.down_proj.weight",
                        _ => return None,
                    };
                    return Some((format!("model.layers.{l}.{n}"), shape));
                }
                (_, "attn_norm") => "input_layernorm.weight",
                (
                    "qwen3" | "qwen3moe" | "qwen3vl" | "qwen2" | "llama" | "granite" | "minimax-m2" | "minimax-m3" | "minicpm5_moe",
                    "ffn_norm",
                ) => "post_attention_layernorm.weight",
                // Qwen2's query / key / value biases.
                (_, "attn_q") if suffix == "bias" => "self_attn.q_proj.bias",
                (_, "attn_k") if suffix == "bias" => "self_attn.k_proj.bias",
                (_, "attn_v") if suffix == "bias" => "self_attn.v_proj.bias",
                // MiniMax M3's lightning indexer.
                (_, "indexer.q_proj") => "self_attn.indexer.q_proj.weight",
                (_, "indexer.k_proj") => "self_attn.indexer.k_proj.weight",
                (_, "indexer.q_norm") => "self_attn.indexer.q_norm.weight",
                (_, "indexer.k_norm") => "self_attn.indexer.k_norm.weight",
                // MiniMax: the router's selection bias.
                (_, "exp_probs_b") => "mlp.e_score_correction_bias",
                (_, "post_attention_norm") => "post_attention_layernorm.weight",
                (_, "attn_q") => "self_attn.q_proj.weight",
                (_, "attn_k") => "self_attn.k_proj.weight",
                (_, "attn_v") => "self_attn.v_proj.weight",
                (_, "attn_output") => "self_attn.o_proj.weight",
                (_, "attn_q_norm") => "self_attn.q_norm.weight",
                (_, "attn_k_norm") => "self_attn.k_norm.weight",
                (_, "attn_qkv") => "linear_attn.in_proj_qkv.weight",
                // MiniCPM5: the query projection's gate rows (interleaved back at load).
                ("minicpm5_moe", "attn_gate") => "self_attn.q_gate.weight",
                (_, "attn_gate") => "linear_attn.in_proj_z.weight",
                (_, "ssm_alpha") => "linear_attn.in_proj_a.weight",
                (_, "ssm_beta") => "linear_attn.in_proj_b.weight",
                (_, "ssm_out") => "linear_attn.out_proj.weight",
                (_, "ssm_norm") => "linear_attn.norm.weight",
                (_, "ssm_a") => "linear_attn.ssm_a",
                (_, "ssm_dt") if suffix == "bias" => "linear_attn.dt_bias",
                (_, "ssm_conv1d") => {
                    // ggml {K, C} -> HF Conv1d [C, 1, K].
                    shape = vec![*t.ne.get(1)?, 1, t.ne[0]];
                    "linear_attn.conv1d.weight"
                }
                (_, "ffn_gate") => "mlp.gate_proj.weight",
                (_, "ffn_up") => "mlp.up_proj.weight",
                (_, "ffn_down") => "mlp.down_proj.weight",
                (_, "ffn_gate_inp") => "mlp.gate.weight",
                (_, "ffn_gate_exps") => "mlp.experts.gate_proj",
                (_, "ffn_up_exps") => "mlp.experts.up_proj",
                (_, "ffn_down_exps") => "mlp.experts.down_proj",
                (_, "ffn_gate_up_exps") => "mlp.experts.gate_up_proj",
                (_, "ffn_gate_shexp") => "mlp.shared_expert.gate_proj.weight",
                (_, "ffn_up_shexp") => "mlp.shared_expert.up_proj.weight",
                (_, "ffn_down_shexp") => "mlp.shared_expert.down_proj.weight",
                (_, "ffn_gate_inp_shexp") => {
                    shape = vec![1, *t.ne.first()?];
                    "mlp.shared_expert_gate.weight"
                }
                _ => return None,
            };
            if mtp {
                format!("mtp.layers.{}.{hf}", l - n_layers)
            } else {
                format!("model.layers.{l}.{hf}")
            }
        }
    };
    Some((name, shape))
}

/// The transformers `T5EncoderModel` name of a llama.cpp `t5encoder` tensor (others unchanged).
fn t5_hf_name(n: &str) -> String {
    match n {
        "token_embd.weight" => return "shared.weight".into(),
        "enc.output_norm.weight" => return "encoder.final_layer_norm.weight".into(),
        _ => {}
    }
    let Some((l, rest)) = n.strip_prefix("enc.blk.").and_then(|r| r.split_once('.')) else {
        return n.to_string();
    };
    let hf = match rest {
        "attn_q.weight" => "layer.0.SelfAttention.q.weight",
        "attn_k.weight" => "layer.0.SelfAttention.k.weight",
        "attn_v.weight" => "layer.0.SelfAttention.v.weight",
        "attn_o.weight" => "layer.0.SelfAttention.o.weight",
        "attn_rel_b.weight" => "layer.0.SelfAttention.relative_attention_bias.weight",
        "attn_norm.weight" => "layer.0.layer_norm.weight",
        "ffn_gate.weight" => "layer.1.DenseReluDense.wi_0.weight",
        "ffn_up.weight" => "layer.1.DenseReluDense.wi_1.weight",
        "ffn_down.weight" => "layer.1.DenseReluDense.wo.weight",
        "ffn_norm.weight" => "layer.1.layer_norm.weight",
        _ => return n.to_string(),
    };
    format!("encoder.block.{l}.{hf}")
}

/// A tensor of a GGUF file under its Hugging Face name and shape.
#[derive(Default)]
#[non_exhaustive]
pub struct HfTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub ggml_type: u32,
    pub start: usize,
    pub end: usize,
}

/// The tensors of a GGUF file the loaders use, under Hugging Face names.
pub fn hf_tensors(h: &Header) -> Result<Vec<HfTensor>> {
    // Diffusion transformers (city96-style FLUX and SD 3 quants, unsloth Qwen-Image, calcuis "pig" files such
    // as OmniGen2), llama.cpp vision `clip` files (mmproj) and DFlash / DSpark drafts (`dflash`,
    // or `dspark` from llama.cpp's DSpark branch; see `crate::dspark`) keep their original tensor
    // names; T5 encoders (`t5encoder`) get the transformers names.
    // (ComfyUI conversions of Qwen-Image-2.1 carry no metadata at all: a file without an
    // architecture whose tensors are a diffusion model's keeps its names too.)
    if own_names(h) {
        let t5 = h.arch() == "t5encoder";
        // DeepSeek V4 DSpark drafts: the stages (and their head) named as the target's layers.
        let ds4 = h.arch() == "dflash" && h.get("dflash.hyper_connection.count").is_some();
        return Ok(h
            .tensors
            .iter()
            .map(|t| match crate::deepseek4::gguf_name(&t.name, &t.ne).filter(|_| ds4) {
                Some((name, shape)) => HfTensor {
                    name,
                    shape,
                    ggml_type: t.ggml_type,
                    start: t.start,
                    end: t.end,
                },
                None => HfTensor {
                    name: if t5 { t5_hf_name(&t.name) } else { t.name.clone() },
                    shape: t.ne.iter().rev().copied().collect(),
                    ggml_type: t.ggml_type,
                    start: t.start,
                    end: t.end,
                },
            })
            .collect());
    }
    h.model_type()?;
    Ok(hf_tensors_as(h, h.arch(), h.n_layers()))
}

/// The Qwen4-Exp name (relative to the layer, or absolute after a `/`) of a block tensor that is
/// not in the generic Qwen mapping; adjusts `shape` where the layouts differ.
fn qwen4exp_name(base: &str, suffix: &str, shape: &mut Vec<usize>, ne: &[usize]) -> Option<&'static str> {
    if suffix == "bias" {
        return None;
    }
    Some(match base {
        "hc_attn_norm" => "attn_hyper_connection.hc_norm.weight",
        "hc_attn_down" => "attn_hyper_connection.input_mix_weight_down.weight",
        "hc_attn_up" => "attn_hyper_connection.input_mix_weight_up.weight",
        "hc_attn_inject" => "attn_hyper_connection.block_inject_weight.weight",
        "hc_ffn_norm" => "mlp_hyper_connection.hc_norm.weight",
        "hc_ffn_down" => "mlp_hyper_connection.input_mix_weight_down.weight",
        "hc_ffn_up" => "mlp_hyper_connection.input_mix_weight_up.weight",
        "hc_ffn_inject" => "mlp_hyper_connection.block_inject_weight.weight",
        // Merged weights of llama.cpp's converter (unsloth's Qwen4 files): `[a | b]` rows of two
        // matrices that read the same input, split again by `hf_tensors_as` (`QWEN4EXP_MERGED`).
        "hc_attn_down_inject" => "attn_hyper_connection.down_inject.weight",
        "hc_ffn_down_inject" => "mlp_hyper_connection.down_inject.weight",
        "attn_qkv_gate" => "linear_attn.in_proj_qkvz.weight",
        "ssm_beta_alpha" => "linear_attn.in_proj_ba.weight",
        "indexer.q_proj" => "self_attn.indexer.q_proj.weight",
        "indexer.k_proj" => "self_attn.indexer.k_proj.weight",
        "indexer.q_norm" => "self_attn.indexer.q_layernorm.weight",
        "indexer.k_norm" => "self_attn.indexer.k_layernorm.weight",
        "ple_key" => "ple.key_proj.weight",
        "ple_value" => "ple.value_proj.weight",
        "ple_norm_key" => "ple.norm_key.weight",
        "ple_norm_query" => "ple.norm_query.weight",
        "ple_norm_conv" => "ple.norm_conv.weight",
        "ple_conv1d" => {
            // ggml {K, C} -> HF Conv1d [C, 1, K].
            *shape = vec![*ne.get(1)?, 1, ne[0]];
            "ple.conv1d.weight"
        }
        "nextn.hc_head_norm" => "/mtp.hyper_connection_mixer.hc_norm.weight",
        "nextn.hc_head_down" => "/mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "nextn.hc_head_up" => "/mtp.hyper_connection_mixer.input_mix_weight_up.weight",
        _ => return None,
    })
}

/// The merged Qwen4-Exp weights llama.cpp's converter writes (`conversion/qwen4exp.py`,
/// `_SHARED_INPUT_MERGES`: `torch.cat([a, b], dim=0)`, so whole rows of `a` then of `b`): the
/// merged name's suffix, the names of its two halves.
const QWEN4EXP_MERGED: [(&str, &str, &str); 3] = [
    (
        "_hyper_connection.down_inject.weight",
        "_hyper_connection.input_mix_weight_down.weight",
        "_hyper_connection.block_inject_weight.weight",
    ),
    (
        "linear_attn.in_proj_qkvz.weight",
        "linear_attn.in_proj_qkv.weight",
        "linear_attn.in_proj_z.weight",
    ),
    (
        "linear_attn.in_proj_ba.weight",
        "linear_attn.in_proj_b.weight",
        "linear_attn.in_proj_a.weight",
    ),
];

/// Rows of the first half of each of [`QWEN4EXP_MERGED`]: the hyper-connections' low rank, the
/// Gated DeltaNet's conv channels (`2 k_heads k_dim + v_heads v_dim`) and its value heads. None
/// for a file without the metadata (a later part of a split model).
fn qwen4exp_merge_rows(h: &Header) -> Option<[usize; 3]> {
    let get = |k: &str| h.get(&format!("qwen4exp.{k}")).and_then(Value::as_u64).map(|v| v as usize);
    let (nk, dk, inner, nv) = (
        get("ssm.group_count")?,
        get("ssm.state_size")?,
        get("ssm.inner_size")?,
        get("ssm.time_step_rank")?,
    );
    Some([get("hyper_connection.low_rank")?, 2 * nk * dk + inner, nv])
}

/// [`hf_tensors`] for one file of a split model, named with the first file's architecture and
/// layer count (the other files carry only the `split.*` metadata). Merged Qwen4-Exp weights
/// are split only when `h` has the metadata to split by: [`hf_tensors_of`] takes it from the
/// first file.
pub fn hf_tensors_as(h: &Header, arch: &str, n_layers: usize) -> Vec<HfTensor> {
    hf_tensors_named(h, h, arch, n_layers)
}

/// [`hf_tensors`] for a later file `h` of the split model whose first file's header is `first`:
/// the tensors named, and llama.cpp's merged Qwen4-Exp weights split, by the first file's
/// metadata. (ggml-org's Qwen4-35B-A3B files and those made with its recipe keep every tensor
/// out of the first part.)
pub fn hf_tensors_of(h: &Header, first: &Header) -> Vec<HfTensor> {
    hf_tensors_named(h, first, first.arch(), first.n_layers())
}

/// Whether the tensors of `h` keep their own names ([`hf_tensors`]: diffusion transformers,
/// `clip` files, drafts, T5 encoders), every one of them read under it.
pub(crate) fn own_names(h: &Header) -> bool {
    // MiniCPM-o ships a Whisper encoder and its audio projector together.
    let minicpmo_audio = h.arch() == "whisper"
        && h.get("audio_pool_step").is_some()
        && h.get("d_model").is_some()
        && h.tensors.iter().any(|t| t.name == "audio_projector.linear1.weight");
    let bare_diffusion = h.arch().is_empty()
        && h.tensors
            .iter()
            .any(|t| t.name.starts_with("model.diffusion_model.") || t.name == "img_in.weight");
    bare_diffusion
        || minicpmo_audio
        || matches!(
            h.arch(),
            "flux"
                | "sd3"
                | "qwen_image"
                | "qwen_image21"
                | "pig"
                | "omnigen2"
                | "moss_image"
                | "t5encoder"
                | "clip"
                | "dflash"
                | "dspark"
                | "gigaam"
                | "audiocpp"
        )
}

/// The tensors of `h` the loaders give no name ([`hf_tensor`] is None for them: they are not
/// read), in the file's order, for a model of architecture `arch` with `n_layers` layers (a
/// later part of a split model: the first file's, as [`hf_tensors_of`]). Empty for the files
/// whose tensors keep their own names ([`hf_tensors`]).
pub fn unnamed_tensors(h: &Header, arch: &str, n_layers: usize) -> Vec<String> {
    h.tensors
        .iter()
        .filter(|t| hf_tensor(arch, t, n_layers).is_none())
        .map(|t| t.name.clone())
        .collect()
}

/// Whether the unnamed tensor `name` ([`unnamed_tensors`]) is in the namespace of a layer the
/// loader builds: `blk.<l>.` for one of the model's `n_layers` layers. A loader that knows
/// the family reads every weight of its layers, so a name it cannot place there is a layout
/// it does not know (a new conversion, a weight added to the block) and the model would run
/// with that weight ignored. Not the tensors beside the layers (a vision tower's `v.*`, a
/// projector's `mm.*`, tables a family does not use) nor the next-token-prediction blocks
/// after the last layer or under `nextn.`, which several loaders leave out on purpose.
pub fn in_layer_namespace(name: &str, n_layers: usize) -> bool {
    let Some((l, rest)) = name.strip_prefix("blk.").and_then(|r| r.split_once('.')) else {
        return false;
    };
    l.parse::<usize>().is_ok_and(|l| l < n_layers) && !rest.starts_with("nextn.")
}

/// What a load says of the tensors of `path` it does not read ([`unnamed_tensors`]): nothing
/// when there are none; otherwise one line on stderr, once per file, with their count and the
/// first few names (`oxinfer doctor` lists them all), and an error when one of them is in a
/// layer's namespace ([`in_layer_namespace`]): the file has a layout this loader does not
/// know, and running it would ignore a weight. `OXINFER_GGUF_UNKNOWN=warn` loads such a file
/// anyway (the line says which tensors are ignored).
pub fn check_unnamed(path: &Path, h: &Header, arch: &str, n_layers: usize) -> Result<()> {
    let names = unnamed_tensors(h, arch, n_layers);
    if names.is_empty() {
        return Ok(());
    }
    let first = |v: &[&String]| {
        let mut s = v.iter().take(4).map(|n| n.as_str()).collect::<Vec<_>>().join(", ");
        if v.len() > 4 {
            s.push_str(", ...");
        }
        s
    };
    let layer: Vec<&String> = names.iter().filter(|n| in_layer_namespace(n, n_layers)).collect();
    let tolerate = std::env::var("OXINFER_GGUF_UNKNOWN").is_ok_and(|v| v == "warn");
    if !layer.is_empty() && !tolerate {
        bail!(
            "{}: {} tensor{} in the layers of this {arch} model {} not known to the loader ({}): the file has a \
             layout this version does not read, and running it would ignore {}. `oxinfer doctor --model ...` lists \
             every such tensor; OXINFER_GGUF_UNKNOWN=warn loads the file without them",
            path.display(),
            layer.len(),
            if layer.len() == 1 { "" } else { "s" },
            if layer.len() == 1 { "is" } else { "are" },
            first(&layer),
            if layer.len() == 1 { "it" } else { "them" },
        );
    }
    static SAID: std::sync::Mutex<Vec<std::path::PathBuf>> = std::sync::Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.iter().any(|p| p == path) {
        said.push(path.to_path_buf());
        let all: Vec<&String> = names.iter().collect();
        eprintln!(
            "[{}: {} tensor{} not read by the {arch} loader ({}){}]",
            path.file_name().and_then(|n| n.to_str()).unwrap_or("GGUF"),
            names.len(),
            if names.len() == 1 { "" } else { "s" },
            first(&all),
            if layer.is_empty() {
                String::new()
            } else {
                format!(
                    "; {} of them in the model's layers, ignored (OXINFER_GGUF_UNKNOWN=warn)",
                    layer.len()
                )
            }
        );
    }
    Ok(())
}

fn hf_tensors_named(h: &Header, meta: &Header, arch: &str, n_layers: usize) -> Vec<HfTensor> {
    let merge_rows = if arch == "qwen4exp" { qwen4exp_merge_rows(meta) } else { None };
    let mut out = Vec::with_capacity(h.tensors.len());
    for t in &h.tensors {
        let Some((name, shape)) = hf_tensor(arch, t, n_layers) else {
            continue;
        };
        // A merged weight becomes its two halves: byte ranges of whole rows.
        let merged = merge_rows.and_then(|rows| {
            let i = QWEN4EXP_MERGED.iter().position(|m| name.ends_with(m.0))?;
            let (blk, bytes) = type_size(t.ggml_type)?;
            let (cols, n) = (*t.ne.first()?, *t.ne.get(1)?);
            let a = rows[i];
            if t.ne.len() != 2 || cols % blk != 0 || a >= n || (t.end - t.start) != n * (cols / blk) * bytes {
                return None;
            }
            let split = t.start + a * (cols / blk) * bytes;
            let stem = &name[..name.len() - QWEN4EXP_MERGED[i].0.len()];
            Some([
                (format!("{stem}{}", QWEN4EXP_MERGED[i].1), a, t.start, split),
                (format!("{stem}{}", QWEN4EXP_MERGED[i].2), n - a, split, t.end),
            ])
        });
        match merged {
            Some(halves) => out.extend(halves.into_iter().map(|(name, rows, start, end)| HfTensor {
                name,
                shape: vec![rows, t.ne[0]],
                ggml_type: t.ggml_type,
                start,
                end,
            })),
            None => out.push(HfTensor {
                name,
                shape,
                ggml_type: t.ggml_type,
                start: t.start,
                end: t.end,
            }),
        }
    }
    out
}

/// The `-NNNNN-of-MMMMM.gguf` part of a split GGUF file name: (prefix, index, count, digits).
pub fn split_name(name: &str) -> Option<(&str, usize, usize, usize)> {
    let stem = name.strip_suffix(".gguf")?;
    let (head, count) = stem.rsplit_once("-of-")?;
    let (prefix, idx) = head.rsplit_once('-')?;
    if idx.is_empty() || idx.len() != count.len() || !idx.bytes().chain(count.bytes()).all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((prefix, idx.parse().ok()?, count.parse().ok()?, idx.len()))
}

/// Resolve a local GGUF model for a load. The weights can be opened
/// through any numbered part, but the config, tokenizer, chat template and
/// draft lookup all need the first one, even before the weights are opened.
pub(crate) fn local_model(path: &Path) -> Result<Option<std::path::PathBuf>> {
    if !is_gguf(path) {
        check_magic(path)?;
        return Ok(None);
    }
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if split_name(name).is_some_and(|(_, i, n, _)| (2..=n).contains(&i)) {
        return Ok(split_files(path)?.into_iter().next());
    }
    Ok(Some(path.to_path_buf()))
}

/// All files of the GGUF model `path` belongs to, in order: `path` alone, or for a split model
/// (`split.count` > 1, files `name-00001-of-00009.gguf` ...) every part, given any of them.
pub fn split_files(path: &Path) -> Result<Vec<std::path::PathBuf>> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let Some((prefix, _, count, digits)) = split_name(name) else {
        return Ok(vec![path.to_path_buf()]);
    };
    if count <= 1 {
        return Ok(vec![path.to_path_buf()]);
    }
    let dir = path.parent().unwrap_or(Path::new("."));
    (1..=count)
        .map(|i| {
            let p = dir.join(format!("{prefix}-{i:0digits$}-of-{count:0digits$}.gguf"));
            if p.is_file() {
                Ok(p)
            } else if let Some(other) = unnamed_part(dir, i - 1, count) {
                Ok(other)
            } else {
                bail!("split GGUF part {} is missing", p.display())
            }
        })
        .collect()
}

/// Part `no` (from 0) of a split model of `count` parts that is not named as one. DeepSeek V4.1
/// shares an engram file between quants in `dir` or its parent. Qwen4 GSQ-RCO shares the n-gram
/// table in `dir/ngram/`, at more than one precision. Prefer the smallest matching table there.
fn unnamed_part(dir: &Path, no: usize, count: usize) -> Option<std::path::PathBuf> {
    let split = |h: &Header, k: &str| h.get(k).and_then(Value::as_u64).map(|v| v as usize);
    let matches_part = |h: &Header| split(h, "split.no") == Some(no) && split(h, "split.count") == Some(count);
    [Some(dir), dir.parent()]
        .into_iter()
        .flatten()
        .filter_map(|d| std::fs::read_dir(d).ok())
        .flat_map(|rd| rd.flatten().map(|e| e.path()))
        .filter(|p| {
            let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            n.ends_with(".gguf") && split_name(n).is_none() && !is_mmproj_name(n) && !is_mtp_name(n) && !n.starts_with("dspark")
        })
        .find(|p| header(p).is_ok_and(|h| matches_part(&h)))
        .or_else(|| {
            std::fs::read_dir(dir.join("ngram"))
                .ok()?
                .flatten()
                .filter(|e| e.file_name().to_str().is_some_and(is_ngram_name))
                .filter_map(|e| {
                    let p = e.path();
                    let size = p.metadata().ok()?.len();
                    let h = header(&p).ok()?;
                    (matches_part(&h) && h.has("per_layer_token_embd.weight")).then_some((size, p))
                })
                .min()
                .map(|(_, p)| p)
        })
}

/// The MTP sidecar among `names` (paths in a repository or a folder) for the GGUF model
/// `model`: a file named `mtp-*.gguf` in the model's folder, the one above it, or an `MTP/`
/// folder of either (unsloth's layout). Of several, the one named after the model
/// (`mtp-<model file>`, the same quantization), else the first that says `Q8_0`, else the first
/// by name. Releases whose main files leave the MTP layer out ship it this way
/// (OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF: `mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf`).
pub fn mtp_sidecar_name<'a>(names: impl IntoIterator<Item = &'a str>, model: &str) -> Option<String> {
    let folder_of = |n: &'a str| n.rsplit_once('/').map_or("", |(d, _)| d);
    let at = model.rsplit_once('/').map_or("", |(d, _)| d);
    let up = at.rsplit_once('/').map_or("", |(d, _)| d);
    let base_of = |n: &'a str| n.rsplit('/').next().unwrap_or(n);
    // (A split model: its name without `-00001-of-0000N`.)
    let model_base = model.rsplit('/').next().unwrap_or(model);
    let model_base = match split_name(model_base) {
        Some((pre, ..)) => format!("{pre}.gguf"),
        None => model_base.to_string(),
    }
    .to_ascii_lowercase();
    let mut cands: Vec<&str> = names
        .into_iter()
        .filter(|n| {
            let b = base_of(n).to_ascii_lowercase();
            let of = folder_of(n);
            let near = |d: &str| of == d || of.strip_suffix("MTP").is_some_and(|r| r.trim_end_matches('/') == d);
            b.starts_with("mtp-") && b.ends_with(".gguf") && (near(at) || (!at.is_empty() && near(up)))
        })
        .collect();
    cands.sort_by_key(|n| {
        let b = base_of(n).to_ascii_lowercase();
        let rank = if b.strip_prefix("mtp-") == Some(model_base.as_str()) {
            0
        } else if b.contains("q8_0") {
            1
        } else {
            2
        };
        (rank, n.to_string())
    });
    cands.first().map(|n| n.to_string())
}

/// A separately named Qwen4 n-gram shard, such as `Qwen4-35B-A3B-ngram-Q8_0.gguf`.
pub(crate) fn is_ngram_name(name: &str) -> bool {
    let n = name.rsplit('/').next().unwrap_or(name).to_ascii_lowercase();
    n.ends_with(".gguf") && (n.starts_with("ngram-") || n.contains("-ngram-"))
}

/// Whether GGUF file name `name` (a file name or a repository path) is a llama.cpp vision
/// projector rather than a model: `mmproj*.gguf`, or a name with an `mmproj` part such as
/// PrismML's `Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf` (case-insensitive).
pub fn is_mmproj_name(name: &str) -> bool {
    let n = name.rsplit('/').next().unwrap_or(name).to_ascii_lowercase();
    n.ends_with(".gguf") && (n.starts_with("mmproj") || ["-mmproj", "_mmproj", ".mmproj"].iter().any(|p| n.contains(p)))
}

/// Whether a file name is a separate multi-token prediction head's, as the conversions of
/// Mistral 5 name it: `mtp-*.gguf` (Serveurperso's `mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf`).
pub fn is_mtp_name(name: &str) -> bool {
    let n = name.rsplit('/').next().unwrap_or(name).to_ascii_lowercase();
    n.ends_with(".gguf") && n.starts_with("mtp-")
}

/// Whether a file name is a DSpark draft's as releases name it: `dspark*.gguf` (unsloth's
/// `dspark-Mistral-Large-4-1T-A52B-Q8_0.gguf`) or `*-DSpark.gguf` (AtomicChat's
/// `DeepSeek-V4.1-Flash-1214-DSpark.gguf`), or Muse Glimmer's DFlash-2 drafter
/// (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`), case-insensitive. The names
/// `crate::dspark::draft_for` looks for beside a model and a download brings along.
pub fn is_dspark_name(name: &str) -> bool {
    let n = name.rsplit('/').next().unwrap_or(name).to_ascii_lowercase();
    n.ends_with(".gguf") && (n.starts_with("dspark") || n.ends_with("-dspark.gguf") || n.starts_with("dflash-muse-glimmer"))
}

/// The first file of the GGUF model in folder `dir` (a single `.gguf`, or part 1 of a split one;
/// leaving out vision projectors, n-gram tables, `dspark*` / `*-DSpark.gguf` drafts and
/// `mtp-*.gguf` heads), when the folder holds no other checkpoint. A folder that holds nothing
/// but one `mtp-*.gguf` head (what `--mtp-from DIR` may name) is that file.
pub fn model_in_dir(dir: &Path) -> Option<std::path::PathBuf> {
    if !dir.is_dir() || dir.join("config.json").is_file() || dir.join("model_index.json").is_file() {
        return None;
    }
    let (mut heads, mut ggufs): (Vec<std::path::PathBuf>, Vec<std::path::PathBuf>) = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            n.ends_with(".gguf")
                && !n.eq_ignore_ascii_case(crate::ajax::GGUF_ADAPTER)
                && !is_mmproj_name(n)
                && !is_ngram_name(n)
                && !is_dspark_name(n)
                && split_name(n).is_none_or(|s| s.1 == 1)
        })
        .partition(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(is_mtp_name));
    ggufs.sort();
    heads.sort();
    match (ggufs.as_slice(), heads.as_slice()) {
        ([one], _) | ([], [one]) => Some(one.clone()),
        _ => None,
    }
}

/// String metadata worth keeping on the opened file (scalars only; arrays such as the vocabulary
/// are read from the header directly).
pub fn scalar_metadata(h: &Header) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    for (k, v) in &h.meta {
        let s = match v {
            Value::Str(s) if s.len() < 256 => s.clone(),
            Value::U(x) => x.to_string(),
            Value::I(x) => x.to_string(),
            Value::F(x) => x.to_string(),
            Value::Bool(b) => b.to_string(),
            _ => continue,
        };
        m.insert(k.clone(), s);
    }
    m.insert("format".into(), "gguf".into());
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen3vl_image_rotary_sections() {
        let mut h = Header::default();
        h.meta.insert("general.architecture".into(), Value::Str("qwen3vl".into()));
        h.meta
            .insert("tokenizer.ggml.tokens".into(), Value::Array(vec![Value::Str("a".into())]));
        for (key, n) in [
            ("block_count", 1),
            ("embedding_length", 4096),
            ("feed_forward_length", 12288),
            ("attention.head_count", 32),
        ] {
            h.meta.insert(format!("qwen3vl.{key}"), Value::U(n));
        }
        let config = |h: &Header| crate::config::QwenConfig::from_json(h.config_json().unwrap(), true).unwrap();
        assert_eq!(config(&h).mrope_section(), None);
        let key = "qwen3vl.rope.dimension_sections";
        h.meta.insert(key.into(), Value::Array([24, 20, 20, 0].map(Value::I).into()));
        let cfg = config(&h);
        assert_eq!(cfg.mrope_section(), Some([24, 20, 20].as_slice()));
        assert!(cfg.mrope_interleaved);
        h.meta.insert(key.into(), Value::Array(vec![Value::I(1)]));
        assert!(h.config_json().is_err());
    }

    /// Loading directly uses the same token numbers, merge priority, added tokens and
    /// fallbacks as loading a tokenizer.json exported from this header.
    #[test]
    fn direct_tokenizer_matches_export() {
        let words = ["a", "b", "c", "ab", "bc", "<s>", "[THINK]", "<0x78>"];
        let strings = |words: &[&str]| Value::Array(words.iter().map(|s| Value::Str(s.to_string())).collect());
        for (arch, model, pre) in [
            ("qwen4exp", "gpt2", "qwen4"),
            ("nemochonk", "gpt2", "tekken-num3"),
            ("kimi", "gpt2", "kimi-k2"),
            ("gemma4", "gemma4", ""),
            ("minicpm5", "gpt2", "minicpm5"),
        ] {
            let mut h = Header::default();
            for (k, v) in [
                ("general.architecture", arch),
                ("tokenizer.ggml.model", model),
                ("tokenizer.ggml.pre", pre),
            ] {
                h.meta.insert(k.to_string(), Value::Str(v.to_string()));
            }
            h.meta.insert("tokenizer.ggml.tokens".into(), strings(&words));
            h.meta.insert(
                "tokenizer.ggml.token_type".into(),
                Value::Array([1, 1, 1, 1, 1, 3, 4, 6].into_iter().map(Value::U).collect()),
            );
            // The GGUF ranks bc first, tiktoken ranks ab first by id.
            h.meta.insert("tokenizer.ggml.merges".into(), strings(&["b c", "a b"]));
            let direct = h.tokenizer().unwrap();
            let export = h.tokenizer_json().unwrap();
            assert!(export["model"]["vocab"].as_object().unwrap().values().map(Json::as_u64).is_sorted());
            let json = crate::tokenizer::from_value(&export).unwrap();
            assert_eq!(direct.get_vocab(true), json.get_vocab(true));
            let ranked = matches!(arch, "nemochonk" | "kimi");
            assert_eq!(
                direct.encode("abc", false).unwrap().get_ids(),
                if ranked { &[3, 2] } else { &[0, 4] }
            );
            for text in ["abc", "ab<s>bc[THINK]a", "aabcabc"] {
                let a = direct.encode(text, false).unwrap();
                assert_eq!(a.get_ids(), json.encode(text, false).unwrap().get_ids(), "{arch}: {text}");
                for skip in [true, false] {
                    assert_eq!(direct.decode(a.get_ids(), skip).unwrap(), json.decode(a.get_ids(), skip).unwrap());
                }
            }
            if arch == "gemma4" {
                assert_eq!(direct.encode("x", false).unwrap().get_ids(), &[7]);
            }
            if arch == "qwen4exp" {
                for bad in ["a b c", "ab", "a z", "a c"] {
                    h.meta.insert("tokenizer.ggml.merges".into(), strings(&[bad]));
                    assert!(h.tokenizer().is_err(), "{bad}");
                    assert!(crate::tokenizer::from_value(&h.tokenizer_json().unwrap()).is_err(), "{bad}");
                }
            }
        }
    }

    /// A folder's model leaves out the files that go with one, and a folder of nothing but a
    /// multi-token prediction head (`--mtp-from DIR`) is that head.
    #[test]
    fn model_in_dir_and_heads() {
        let dir = crate::testdir::path("gguf-model-in-dir");
        let touch = |sub: &str, names: &[&str]| {
            let d = dir.join(sub);
            std::fs::create_dir_all(&d).unwrap();
            for n in names {
                std::fs::write(d.join(n), b"").unwrap();
            }
            d
        };
        let d = touch("both", &["m-Q4_K_M.gguf", "mtp-m-BF16.gguf", "mmproj-m-BF16.gguf"]);
        assert_eq!(model_in_dir(&d), Some(d.join("m-Q4_K_M.gguf")));
        let d = touch("head", &["mtp-m-Q8_0.gguf"]);
        assert_eq!(model_in_dir(&d), Some(d.join("mtp-m-Q8_0.gguf")));
        let d = touch("heads", &["mtp-m-Q8_0.gguf", "mtp-m-BF16.gguf"]);
        assert_eq!(model_in_dir(&d), None);
        let d = touch("two", &["a.gguf", "b.gguf", "mtp-a.gguf"]);
        assert_eq!(model_in_dir(&d), None);
    }

    /// The added tokens of DeepSeek V4.1 that its `tokenizer.json` does not mark special, by
    /// their ids in the release's vocabulary.
    #[test]
    fn deepseek41_plain_added_tokens() {
        let plain: Vec<usize> = (0..129280).filter(|&id| deepseek41_plain_added(id, 129280)).collect();
        assert_eq!(plain.len(), 54);
        assert_eq!((plain[0], plain[46], plain[47], plain[53]), (128799, 128845, 129264, 129270));
        // (A test model's vocabulary: as its header says.)
        assert!(!(0..300).any(|id| deepseek41_plain_added(id, 300)));
        assert!(!deepseek41_plain_added(128803, 129281));
    }

    /// A tokenizer rebuilt from a GGUF header of DeepSeek V4.1 (`$OXINFER_DS41_GGUF`: a file of
    /// the model, its header is enough) decodes every token as the official `tokenizer.json`
    /// (`$OXINFER_DS41_TOKENIZER`) does, special tokens skipped or not, and marks the same
    /// tokens special.
    #[test]
    #[ignore = "needs DeepSeek-V4.1-Flash's tokenizer.json and a GGUF file of it"]
    fn deepseek41_gguf_tokenizer_decodes_as_the_official_one() {
        let gguf = std::env::var("OXINFER_DS41_GGUF").expect("OXINFER_DS41_GGUF=MODEL.gguf");
        let json = std::env::var("OXINFER_DS41_TOKENIZER").expect("OXINFER_DS41_TOKENIZER=tokenizer.json");
        let from_header = header(std::path::Path::new(&gguf)).unwrap().tokenizer().unwrap();
        let official = crate::tokenizer::Tokenizer::from_file(json).unwrap();
        let (mut same, mut kept) = (0, 0);
        for id in 0..129280u32 {
            for skip in [false, true] {
                // (Ids the vocabulary does not use decode to nothing in both.)
                assert_eq!(
                    from_header.decode(&[id], skip).unwrap(),
                    official.decode(&[id], skip).unwrap(),
                    "token {id}, special tokens skipped: {skip}"
                );
            }
            same += 1;
            let added = official.decode(&[id], true).unwrap();
            kept += usize::from(deepseek41_plain_added(id as usize, 129280) && !added.is_empty());
        }
        // A reply with the chat format's tokens in it, as the browser build shows one.
        let reply = [128804, 128821, 72, 128822, 128803, 1];
        assert_eq!(from_header.decode(&reply, true).unwrap(), official.decode(&reply, true).unwrap());
        eprintln!("{same} tokens decode the same; {kept} added tokens that are not special are kept");
    }

    /// A tiny `qwen3` file of two layers with the tensors `extra` beside its own.
    fn tiny_with(name: &str, extra: &[&str]) -> std::path::PathBuf {
        use crate::deepseek4::tiny::{Meta, gguf_bytes};
        let dir = crate::testdir::path(name);
        std::fs::create_dir_all(&dir).unwrap();
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = ["token_embd.weight", "blk.0.attn_q.weight", "blk.1.attn_q.weight"]
            .iter()
            .chain(extra)
            .map(|n| (n.to_string(), vec![2, 2], vec![0.5; 4]))
            .collect();
        tensors.push(("output_norm.weight".into(), vec![2], vec![1.0; 2]));
        let meta = [("general.architecture", Meta::Str("qwen3")), ("qwen3.block_count", Meta::U32(2))];
        let path = dir.join("model.gguf");
        std::fs::write(&path, gguf_bytes(&meta, &tensors)).unwrap();
        path
    }

    /// Tensors the loader does not read: beside the layers (a tower's, a block after the last
    /// layer, `nextn.` ones) the file loads and they are listed; inside a layer's namespace
    /// the load is an error that names them, unless `OXINFER_GGUF_UNKNOWN=warn`.
    #[test]
    fn unknown_tensors_are_said_and_refused_inside_a_layer() {
        // Every tensor known: nothing to say.
        let p = tiny_with("gguf-unknown-none", &[]);
        let h = read_header(&p).unwrap();
        assert!(unnamed_tensors(&h, h.arch(), h.n_layers()).is_empty());
        assert!(crate::safetensors::SafeTensors::open(&p, false).is_ok());
        assert!(crate::devcheck::unread_tensors(&p).is_empty());

        // Beside the layers: loaded, listed.
        let beside = [
            "v.patch_embd.weight",
            "mm.0.weight",
            "blk.2.attn_q_extra.weight",
            "blk.1.nextn.thing.weight",
        ];
        let p = tiny_with("gguf-unknown-beside", &beside);
        let h = read_header(&p).unwrap();
        assert_eq!(unnamed_tensors(&h, h.arch(), h.n_layers()), beside);
        assert!(beside.iter().all(|n| !in_layer_namespace(n, h.n_layers())));
        check_unnamed(&p, &h, h.arch(), h.n_layers()).unwrap();
        let st = crate::safetensors::SafeTensors::open(&p, false).unwrap();
        assert_eq!(st.names().count(), 4);
        let said = crate::devcheck::unread_tensors(&p);
        assert_eq!(said.len(), 5, "{said:?}");
        assert!(
            said[0].contains("4 of 8") && said.iter().all(|l| !l.contains("IGNORED")),
            "{said:?}"
        );

        // In a layer: refused, with the name.
        let p = tiny_with("gguf-unknown-layer", &["v.patch_embd.weight", "blk.1.attn_rot.weight"]);
        let h = read_header(&p).unwrap();
        assert!(in_layer_namespace("blk.1.attn_rot.weight", h.n_layers()));
        let err = format!("{:#}", check_unnamed(&p, &h, h.arch(), h.n_layers()).unwrap_err());
        assert!(err.contains("blk.1.attn_rot.weight") && !err.contains("v.patch_embd"), "{err}");
        let err = match crate::safetensors::SafeTensors::open(&p, false) {
            Err(e) => format!("{e:#}"),
            Ok(_) => panic!("a file with an unknown weight in a layer loaded"),
        };
        assert!(
            err.contains("blk.1.attn_rot.weight") && err.contains("OXINFER_GGUF_UNKNOWN"),
            "{err}"
        );
        let said = crate::devcheck::unread_tensors(&p);
        assert!(
            said.iter().any(|l| l.contains("blk.1.attn_rot.weight") && l.contains("IGNORED")),
            "{said:?}"
        );
    }

    #[test]
    fn mmproj_names() {
        for n in [
            "mmproj-F16.gguf",
            "sub/mmproj-model-f16.gguf",
            "Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf",
            "X_mmproj_BF16.GGUF",
        ] {
            assert!(is_mmproj_name(n), "{n}");
        }
        for n in [
            "Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf",
            "Qwen3-8B-Q8_0.gguf",
            "mmproj-F16.bin",
            "mmprojector/model.gguf",
        ] {
            assert!(!is_mmproj_name(n), "{n}");
        }
    }

    /// A `.gguf` file without the magic is reported as such; other paths are left to the caller.
    #[test]
    fn damaged_gguf_files_are_named() {
        let dir = crate::testdir::path("gguf-magic");
        std::fs::create_dir_all(&dir).unwrap();
        let (bad, good, other) = (dir.join("zeroed.gguf"), dir.join("ok.gguf"), dir.join("notes.txt"));
        std::fs::write(&bad, [0u8; 64]).unwrap();
        std::fs::write(&good, b"GGUF\x03\0\0\0").unwrap();
        std::fs::write(&other, b"hello").unwrap();
        let e = check_magic(&bad).unwrap_err().to_string();
        assert!(e.contains("not a GGUF file"), "{e}");
        assert!(check_magic(&good).is_ok() && check_magic(&other).is_ok());
        assert!(check_magic(&dir).is_ok() && check_magic(&dir.join("missing.gguf")).is_ok());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The header parser sizes every tensor type the kernels decode exactly as they do (a wrong
    /// size would shift every later tensor).
    #[test]
    fn tensor_type_sizes_match_the_kernels() {
        for kind in crate::ggml::GgmlType::ALL {
            assert_eq!(type_size(kind.id()), Some((kind.block_size(), kind.type_size())), "{kind}");
        }
        // The 1-bit / ternary types: mainline's, and the PrismML fork's 142 / 143.
        for (id, name) in [
            (34, "TQ1_0"),
            (35, "TQ2_0"),
            (41, "Q1_0"),
            (42, "Q2_0"),
            (142, "PQ2_0"),
            (143, "PTQ1_0"),
        ] {
            assert_eq!(crate::ggml::GgmlType::from_id(id).map(|k| k.name()), Some(name));
        }
    }

    fn put_str(b: &mut Vec<u8>, s: &str) {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    }

    #[test]
    fn cached_vocabularies_are_shared_only_while_live_and_matching() {
        use crate::deepseek4::tiny::{Meta, gguf_bytes};
        let dir = crate::testdir::TestDir::new("gguf-bpe");
        let cache = Mutex::new(Vec::new());
        let load = |name: &'static str, order: [&str; 2]| {
            let path = dir.path().join(name);
            let meta = [
                ("general.architecture", Meta::Str("qwen4exp")),
                ("general.name", Meta::Str(name)),
                ("tokenizer.ggml.model", Meta::Str("gpt2")),
                ("tokenizer.ggml.pre", Meta::Str("qwen4")),
                (
                    "tokenizer.ggml.tokens",
                    Meta::Strs(["a", "b", "c", "ab", "bc"].map(str::to_owned).to_vec()),
                ),
                ("tokenizer.ggml.merges", Meta::Strs(order.map(str::to_owned).to_vec())),
            ];
            std::fs::write(&path, gguf_bytes(&meta, &[])).unwrap();
            cached_header(&path, &cache).unwrap()
        };
        let first = load("first.gguf", ["a b", "b c"]);
        let mut one = first.tokenizer().unwrap();
        let alias = cached_header(&dir.path().join("first.gguf"), &cache).unwrap().tokenizer().unwrap();
        let other = load("another.gguf", ["a b", "b c"]).tokenizer().unwrap();
        let changed = load("changed.gguf", ["b c", "a b"]).tokenizer().unwrap();
        assert!(one.shares_model(&alias));
        assert!(one.shares_model(&other));
        assert!(!one.shares_model(&changed));
        one.set_id_limit(Some(1));
        one.add_special_tokens_at(&[("<only_here>", 5)]).unwrap();
        assert!(one.encode("abc", false).is_err());
        assert_eq!(other.token_to_id("<only_here>"), None);
        assert_eq!(alias.encode("abc", false).unwrap().get_ids(), &[3, 2]);
        assert_eq!(changed.encode("abc", false).unwrap().get_ids(), &[0, 4]);
        drop((one, alias, other));
        assert!(!first.bpe.lock().unwrap().live());
        let fresh = first.tokenizer().unwrap();
        assert_eq!(fresh.encode("abc", false).unwrap().get_ids(), &[3, 2]);
        assert!(fresh.shares_model(&first.tokenizer().unwrap()));
    }

    #[test]
    fn cached_headers_are_recent_and_track_the_file_at_the_path() {
        let cache = Mutex::new(Vec::new());
        let dir = crate::testdir::path("gguf-recent");
        std::fs::create_dir_all(&dir).unwrap();
        let path = |n: usize| dir.join(format!("model-{n}.gguf"));
        let write = |n, arch: &str| {
            let mut bytes = b"GGUF".to_vec();
            bytes.extend(3u32.to_le_bytes());
            bytes.extend(0u64.to_le_bytes());
            bytes.extend(1u64.to_le_bytes());
            put_str(&mut bytes, "general.architecture");
            bytes.extend(8u32.to_le_bytes());
            put_str(&mut bytes, arch);
            std::fs::write(path(n), bytes).unwrap();
        };
        let load = |n| cached_header(&path(n), &cache).unwrap().header;
        for i in 0..=RECENT_HEADERS {
            write(i, "qwen3");
        }
        let first = load(0);
        let second = load(1);
        for i in 2..RECENT_HEADERS {
            load(i);
        }
        assert!(Arc::ptr_eq(&first, &load(0)));
        load(RECENT_HEADERS);
        assert_eq!(cache.lock().unwrap().len(), RECENT_HEADERS);
        assert!(Arc::ptr_eq(&first, &load(0)));
        assert!(!Arc::ptr_eq(&second, &load(1)));
        #[cfg(unix)]
        {
            // Replace the file while preserving its length and timestamp.
            write(1, "qwen4");
            let stamp = std::fs::metadata(path(0)).unwrap().modified().unwrap();
            std::fs::File::options()
                .write(true)
                .open(path(1))
                .unwrap()
                .set_modified(stamp)
                .unwrap();
            std::fs::rename(path(1), path(0)).unwrap();
            assert_eq!(load(0).arch(), "qwen4");
        }
        write(0, "nemotron_h_moe");
        assert_eq!(load(0).arch(), "nemotron_h_moe");
        assert_eq!(first.arch(), "qwen3");
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(cached_header(&path(0), &cache).is_err());
    }

    #[test]
    fn weight_header_skips_only_the_tokenizer_tables() {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(5u64.to_le_bytes());
        for (key, ty) in [
            ("tokenizer.ggml.tokens", 8u32),
            ("tokenizer.ggml.token_type", 5),
            ("prism.hadamard.names", 8),
        ] {
            put_str(&mut b, key);
            b.extend(9u32.to_le_bytes());
            b.extend(ty.to_le_bytes());
            b.extend(2u64.to_le_bytes());
            if ty == 8 {
                put_str(&mut b, "語");
                put_str(&mut b, "");
            } else {
                b.extend([1u8; 8]);
            }
        }
        put_str(&mut b, "tokenizer.ggml.model");
        b.extend(8u32.to_le_bytes());
        put_str(&mut b, "gpt2");
        put_str(&mut b, "tokenizer.chat_template");
        b.extend(8u32.to_le_bytes());
        put_str(&mut b, &"x".repeat(65537));
        put_str(&mut b, "token_embd.weight");
        b.extend(1u32.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(0u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.resize(b.len().next_multiple_of(32) + 8, 0);
        let full = parse_header(&b[..], b.len()).unwrap();
        let h = parse_weight_header(&b).unwrap();
        assert_eq!(scalar_metadata(&full), scalar_metadata(&h));
        assert_eq!(h.chat_template().unwrap().len(), 65537);
        assert_eq!(h.get("prism.hadamard.names").unwrap().as_array().unwrap()[0].as_str(), Some("語"));
        assert!(h.get("tokenizer.ggml.tokens").unwrap().as_array().unwrap().is_empty());
        assert_eq!(h.tensors[0].start, full.tensors[0].start);
        assert_eq!(h.tensors[0].end, b.len());
        for n in (0..200).chain([b.len() - 100, b.len() - 1]) {
            assert!(parse_weight_header(&b[..n]).is_err());
        }
    }

    /// A tensor record with ggml's four dimensions, the unused ones 1 (AtomicChat's Muse Glimmer
    /// quants, ggml-org's Muse Glimmer drafters), reads as llama.cpp writes it (`ggml_n_dims`);
    /// a record of two dimensions keeps its 1 (a rank-1 LoRA's `[4096, 1]`).
    #[test]
    fn padded_dimensions_are_ggml_n_dims() {
        let dir = crate::testdir::path("gguf-padded-dims");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("padded.gguf");
        let tensors: [(&str, &[u64]); 4] = [
            ("norm.weight", &[64, 1, 1, 1]),
            ("matrix.weight", &[64, 8, 1, 1]),
            ("stack.weight", &[64, 8, 2, 1]),
            ("lora_a", &[64, 1]),
        ];
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend(0u64.to_le_bytes());
        let mut off = 0u64;
        for (name, ne) in tensors {
            put_str(&mut b, name);
            b.extend((ne.len() as u32).to_le_bytes());
            ne.iter().for_each(|d| b.extend(d.to_le_bytes()));
            b.extend(0u32.to_le_bytes()); // F32
            b.extend(off.to_le_bytes());
            off += ne.iter().product::<u64>() * 4;
        }
        b.resize(b.len().next_multiple_of(32) + off as usize, 0);
        std::fs::write(&path, b).unwrap();
        let h = read_header(&path).unwrap();
        let ne: Vec<&[usize]> = h.tensors.iter().map(|t| t.ne.as_slice()).collect();
        assert_eq!(ne, [&[64][..], &[64, 8], &[64, 8, 2], &[64, 1]]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn finds_shared_qwen4_ngram_shard() {
        let dir = crate::testdir::path("gguf-ngram");
        let tables = dir.join("ngram");
        std::fs::create_dir_all(&tables).unwrap();
        let first = dir.join("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf");
        let second = dir.join("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf");
        std::fs::write(&first, b"GGUF").unwrap();

        let write_table = |path: &Path, split_no: u16, kind: crate::ggml::GgmlType| {
            let mut b = b"GGUF".to_vec();
            b.extend(3u32.to_le_bytes()); // version
            b.extend(1u64.to_le_bytes()); // one tensor
            b.extend(2u64.to_le_bytes()); // two metadata entries
            for (key, value) in [("split.no", split_no), ("split.count", 2)] {
                put_str(&mut b, key);
                b.extend(2u32.to_le_bytes()); // U16
                b.extend(value.to_le_bytes());
            }
            put_str(&mut b, "per_layer_token_embd.weight");
            b.extend(2u32.to_le_bytes());
            b.extend(128u64.to_le_bytes());
            b.extend(1u64.to_le_bytes());
            b.extend(kind.id().to_le_bytes());
            b.extend(0u64.to_le_bytes());
            b.resize(b.len().next_multiple_of(32) + 128 / kind.block_size() * kind.type_size(), 0);
            std::fs::write(path, b).unwrap();
        };

        use crate::ggml::GgmlType::{BF16, Q8_0};
        write_table(&tables.join("unrelated-ngram-Q8_0.gguf"), 0, Q8_0);
        assert!(split_files(&first).is_err());
        let bf16 = tables.join("Qwen4-35B-A3B-ngram-BF16.gguf");
        write_table(&bf16, 1, BF16);
        assert_eq!(split_files(&first).unwrap(), vec![first.clone(), bf16.clone()]);
        let q8 = tables.join("Qwen4-35B-A3B-ngram-Q8_0.gguf");
        write_table(&q8, 1, Q8_0);
        assert_eq!(split_files(&first).unwrap(), vec![first.clone(), q8]);
        std::fs::copy(bf16, &second).unwrap();
        for file in [&first, &second, &dir] {
            assert_eq!(crate::engine::resolve_model(file.to_str().unwrap(), None).unwrap(), first);
        }
        assert_eq!(split_files(&first).unwrap(), vec![first, second]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The tokenizer rebuilt from a GGUF file against the checkpoint's own `tokenizer.json`, on a
    /// text file: `OXINFER_GGUF_TOK=FILE.gguf:MODEL_DIR:TEXT cargo test --release --lib -- --ignored
    /// gguf_tokenizer_matches`.
    #[test]
    #[ignore]
    fn gguf_tokenizer_matches_tokenizer_json() {
        let spec = std::env::var("OXINFER_GGUF_TOK").expect("OXINFER_GGUF_TOK=FILE.gguf:MODEL_DIR:TEXT");
        let parts: Vec<&str> = spec.split(':').collect();
        let ours = read_header(Path::new(parts[0])).unwrap().tokenizer().unwrap();
        let theirs = crate::tokenizer::Tokenizer::from_file(Path::new(parts[1]).join("tokenizer.json")).unwrap();
        let text = std::fs::read_to_string(parts[2]).unwrap();
        let (mut lines, mut tokens) = (0, 0);
        for line in text.split_inclusive('\n').chain([text.as_str()]) {
            let a = ours.encode(line, false).unwrap();
            let b = theirs.encode(line, false).unwrap();
            assert_eq!(a.get_ids(), b.get_ids(), "{line:?}");
            assert_eq!(ours.decode(a.get_ids(), false).unwrap(), line);
            lines += 1;
            tokens += a.get_ids().len();
        }
        eprintln!("{lines} texts, {tokens} tokens: identical");
    }

    #[test]
    fn llama_config_and_names() {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(3u64.to_le_bytes()); // tensors
        b.extend(6u64.to_le_bytes()); // kv
        put_str(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        put_str(&mut b, "llama");
        for (k, v) in [
            ("block_count", 1u32),
            ("embedding_length", 64),
            ("attention.head_count", 4),
            ("attention.head_count_kv", 2),
        ] {
            put_str(&mut b, &format!("llama.{k}"));
            b.extend(4u32.to_le_bytes());
            b.extend(v.to_le_bytes());
        }
        put_str(&mut b, "llama.rope.freq_base");
        b.extend(6u32.to_le_bytes());
        b.extend(500000f32.to_le_bytes());
        for (name, ne, off) in [
            ("rope_freqs.weight", vec![8u64], 0u64),
            ("token_embd.weight", vec![64, 10], 32),
            ("blk.0.ffn_norm.weight", vec![64], 32 + 640 * 4),
        ] {
            put_str(&mut b, name);
            b.extend((ne.len() as u32).to_le_bytes());
            for d in ne {
                b.extend(d.to_le_bytes());
            }
            b.extend(0u32.to_le_bytes());
            b.extend(off.to_le_bytes());
        }
        let len = b.len().next_multiple_of(32) + 32 + 640 * 4 + 64 * 4;
        b.resize(len, 0);
        let h = parse_header(&b[..], len).unwrap();
        let c = h.config_json().unwrap();
        assert_eq!(c["model_type"], "llama");
        assert_eq!((c["head_dim"].as_u64(), c["num_key_value_heads"].as_u64()), (Some(16), Some(2)));
        assert_eq!((c["rope_theta"].as_f64(), c["rms_norm_eps"].as_f64()), (Some(500000.0), Some(1e-5)));
        assert_eq!(c["tie_word_embeddings"], true);
        let names: Vec<String> = hf_tensors(&h).unwrap().into_iter().map(|t| t.name).collect();
        assert_eq!(
            names,
            [
                "rope_freqs",
                "model.embed_tokens.weight",
                "model.layers.0.post_attention_layernorm.weight"
            ]
        );
    }

    #[test]
    fn parses_a_small_file_and_maps_names() {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(2u64.to_le_bytes()); // tensors
        b.extend(3u64.to_le_bytes()); // kv
        put_str(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        put_str(&mut b, "qwen35");
        put_str(&mut b, "qwen35.block_count");
        b.extend(4u32.to_le_bytes());
        b.extend(3u32.to_le_bytes());
        put_str(&mut b, "qwen35.nextn_predict_layers");
        b.extend(4u32.to_le_bytes());
        b.extend(1u32.to_le_bytes());
        for (name, ne, t, off) in [
            ("blk.0.ssm_conv1d.weight", vec![4u64, 6], 0u32, 0u64),
            ("blk.2.nextn.eh_proj.weight", vec![64, 32], 8, 96),
        ] {
            put_str(&mut b, name);
            b.extend((ne.len() as u32).to_le_bytes());
            for d in ne {
                b.extend(d.to_le_bytes());
            }
            b.extend(t.to_le_bytes());
            b.extend(off.to_le_bytes());
        }
        let data = b.len().next_multiple_of(32);
        let len = data + 96 + 32 * 2 * 34;
        b.resize(len, 0);
        let h = parse_header(&b[..], len).unwrap();
        assert_eq!(h.n_layers(), 2);
        let ts = hf_tensors(&h).unwrap();
        assert_eq!(ts[0].name, "model.layers.0.linear_attn.conv1d.weight");
        assert_eq!(ts[0].shape, vec![6, 1, 4]);
        assert_eq!((ts[0].start, ts[0].end), (data, data + 96));
        assert_eq!(ts[1].name, "mtp.fc.weight");
        assert_eq!(ts[1].shape, vec![32, 64]);
        assert_eq!(ts[1].end - ts[1].start, 32 * 2 * 34);
    }

    /// llama.cpp's merged Qwen4-Exp weights (unsloth's Qwen4 files: `attn_qkv_gate`,
    /// `ssm_beta_alpha`, `hc_*_down_inject`, here as Q8_0 rows of 64) come back as their two
    /// halves: the first half's rows, then the rest, as byte ranges of the merged tensor; the MTP
    /// layer's too. The `qwen4` pre-tokenizer is Qwen3.5's split with `ignore_merges` and no
    /// normalizer.
    #[test]
    fn qwen4exp_merged_weights_split() {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(4u64.to_le_bytes()); // tensors
        b.extend(9u64.to_le_bytes()); // kv
        put_str(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        put_str(&mut b, "qwen4exp");
        // 2 key heads of 8, 4 value heads (inner 16): conv channels 2 * 2 * 8 + 16 = 48.
        for (k, v) in [
            ("block_count", 2u32),
            ("nextn_predict_layers", 1),
            ("hyper_connection.low_rank", 6),
            ("ssm.group_count", 2),
            ("ssm.state_size", 8),
            ("ssm.inner_size", 16),
            ("ssm.time_step_rank", 4),
        ] {
            put_str(&mut b, &format!("qwen4exp.{k}"));
            b.extend(4u32.to_le_bytes());
            b.extend(v.to_le_bytes());
        }
        put_str(&mut b, "tokenizer.ggml.pre");
        b.extend(8u32.to_le_bytes());
        put_str(&mut b, "qwen4");
        let row = 2 * 34; // 64 values of Q8_0
        let mut off = 0u64;
        let mut layout = Vec::new();
        for (name, rows) in [
            ("blk.0.attn_qkv_gate.weight", 48 + 16),
            ("blk.0.ssm_beta_alpha.weight", 8),
            ("blk.0.hc_attn_down_inject.weight", 6 + 4),
            ("blk.1.hc_ffn_down_inject.weight", 6 + 4),
        ] {
            put_str(&mut b, name);
            b.extend(2u32.to_le_bytes());
            b.extend(64u64.to_le_bytes());
            b.extend((rows as u64).to_le_bytes());
            b.extend(8u32.to_le_bytes());
            b.extend(off.to_le_bytes());
            layout.push(off as usize);
            off += (rows * row) as u64;
        }
        let data = b.len().next_multiple_of(32);
        let len = data + off as usize;
        b.resize(len, 0);
        let h = parse_header(&b[..], len).unwrap();
        assert_eq!(h.n_layers(), 1);
        let got: Vec<(String, Vec<usize>, usize, usize)> = hf_tensors(&h)
            .unwrap()
            .into_iter()
            .map(|t| (t.name, t.shape, t.start - data, t.end - data))
            .collect();
        let at = |i: usize, rows: usize| layout[i] + rows * row;
        let want = [
            ("model.layers.0.linear_attn.in_proj_qkv.weight", 48, at(0, 0), at(0, 48)),
            ("model.layers.0.linear_attn.in_proj_z.weight", 16, at(0, 48), at(0, 64)),
            ("model.layers.0.linear_attn.in_proj_b.weight", 4, at(1, 0), at(1, 4)),
            ("model.layers.0.linear_attn.in_proj_a.weight", 4, at(1, 4), at(1, 8)),
            (
                "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
                6,
                at(2, 0),
                at(2, 6),
            ),
            (
                "model.layers.0.attn_hyper_connection.block_inject_weight.weight",
                4,
                at(2, 6),
                at(2, 10),
            ),
            (
                "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
                6,
                at(3, 0),
                at(3, 6),
            ),
            (
                "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
                4,
                at(3, 6),
                at(3, 10),
            ),
        ];
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert_eq!((g.0.as_str(), g.1.as_slice(), g.2, g.3), (w.0, &[w.1, 64][..], w.2, w.3));
        }
        // A later part of a split model (no metadata) keeps the merged tensor whole.
        let part = hf_tensors_as(
            &Header {
                meta: BTreeMap::new(),
                tensors: h.tensors.clone(),
            },
            "qwen4exp",
            1,
        );
        assert_eq!(part[0].name, "model.layers.0.linear_attn.in_proj_qkvz.weight");
        assert_eq!(part[0].shape, vec![64, 64]);
        // With the first file's metadata (ggml-org's Qwen4 files: a first part of metadata
        // alone, the tensors in the parts after it), a later part's merged tensors are split
        // as the first file's are.
        let later = Header {
            meta: BTreeMap::new(),
            tensors: h.tensors.clone(),
        };
        let first = Header {
            meta: h.meta.clone(),
            tensors: Vec::new(),
        };
        let split: Vec<(String, Vec<usize>, usize)> = hf_tensors_of(&later, &first)
            .into_iter()
            .map(|t| (t.name, t.shape, t.end - t.start))
            .collect();
        let whole: Vec<(String, Vec<usize>, usize)> = got.iter().map(|g| (g.0.clone(), g.1.clone(), g.3 - g.2)).collect();
        assert_eq!(split, whole);
    }

    /// The `qwen4` pre-tokenizer (unsloth's Qwen4 files) is Qwen3.5's split with whole words kept
    /// (`ignore_merges`, as the release's `tokenizer-compat/tokenizer.json`) and no normalizer.
    #[test]
    fn qwen4_pre_tokenizer() {
        let mut meta = BTreeMap::new();
        meta.insert("tokenizer.ggml.model".to_string(), Value::Str("gpt2".into()));
        let tokens = ["a", "b", "ab", "abb", "<|im_end|>"];
        meta.insert(
            "tokenizer.ggml.tokens".to_string(),
            Value::Array(tokens.iter().map(|t| Value::Str(t.to_string())).collect()),
        );
        meta.insert(
            "tokenizer.ggml.token_type".to_string(),
            Value::Array([1u64, 1, 1, 1, 3].iter().map(|&t| Value::U(t)).collect()),
        );
        // The merges never build "abb" from "ab" + "b": only a whole-word lookup finds it.
        meta.insert("tokenizer.ggml.merges".to_string(), Value::Array(vec![Value::Str("a b".into())]));
        for (pre, ignore) in [("qwen35", false), ("qwen4", true)] {
            meta.insert("tokenizer.ggml.pre".to_string(), Value::Str(pre.into()));
            let h = Header {
                meta: meta.clone(),
                tensors: Vec::new(),
            };
            let j = h.tokenizer_json().unwrap();
            assert_eq!(j["model"]["ignore_merges"], ignore, "{pre}");
            assert_eq!(j["normalizer"].is_null(), ignore, "{pre}");
            let ids = h.tokenizer().unwrap().encode("abb", false).unwrap().get_ids().to_vec();
            assert_eq!(ids, if ignore { vec![3] } else { vec![2, 1] }, "{pre}");
        }
    }
}
