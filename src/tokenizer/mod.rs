//! Text tokenization from HuggingFace `tokenizer.json` files, implemented in-crate.
//!
//! [`Tokenizer`] loads the JSON format the HuggingFace `tokenizers` library writes and encodes /
//! decodes the way that library does: added tokens are split out first (the non-normalized ones
//! on the raw text, the normalized ones after normalization), the rest goes through the
//! normalizer, the pre-tokenizer and the model (BPE, Unigram, WordPiece or WordLevel), then the
//! post-processor adds the special tokens. Supported components:
//!
//! - normalizers: NFC / NFD / NFKC / NFKD, Lowercase, Strip, StripAccents, Replace, Prepend,
//!   BertNormalizer, Precompiled (SentencePiece charsmaps), Nmt, ByteLevel, Sequence;
//! - pre-tokenizers: ByteLevel, Split (string or regex, every split behavior), Whitespace,
//!   WhitespaceSplit, BertPreTokenizer, Metaspace, Digits, Punctuation, CharDelimiterSplit,
//!   FixedLength, UnicodeScripts, Sequence;
//! - models: BPE (byte fallback, unknown-token fusing, `ignore_merges`, dropout, subword prefix /
//!   suffix), Unigram (Viterbi, byte fallback), WordPiece, WordLevel;
//! - post-processors: TemplateProcessing, RobertaProcessing, BertProcessing, ByteLevel, Sequence;
//! - decoders: ByteLevel, Metaspace, WordPiece, Replace, ByteFallback, Fuse, Strip, BPEDecoder,
//!   CTC, Sequence;
//! - truncation (longest-first / only-first / only-second, stride, overflowing parts) and padding
//!   (fixed or batch-longest, `pad_to_multiple_of`), added tokens with every flag.
//!
//! Inputs can be single sequences or pairs, raw or pre-split into words ([`EncodeInput`]); there
//! are batch encode / decode and a streaming decoder ([`DecodeStream`]).
//!
//! Regex patterns run on [`regex`], a backtracking engine with the syntax and semantics of
//! `fancy-regex` (the reference's engine): lookaround including variable-length lookbehind,
//! atomic groups, possessive quantifiers, backreferences, conditionals, `\K` and `\G`. Offsets
//! are not tracked: encodings carry ids, type ids, the special-token and attention masks.

mod decode;
mod models;
mod normalize;
mod pretok;
pub mod regex;
mod scripts;
mod unicode;

use anyhow::{Context, Result, anyhow, bail};
use decode::{Decoder, PostProcessor};
use models::{Model, ModelJson};
use normalize::Normalizer;
use pretok::{Piece, PreTokenizer};
use serde::Deserialize;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Weak};

/// A token added on top of the model vocabulary (special tokens, chat markers, ...).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct AddedToken {
    pub content: String,
    /// Only matched as a whole word.
    pub single_word: bool,
    /// Swallows the whitespace before it.
    pub lstrip: bool,
    /// Swallows the whitespace after it.
    pub rstrip: bool,
    /// Matched on the normalized text (else on the raw input).
    pub normalized: bool,
    /// A special token (skipped by `decode(.., true)`).
    pub special: bool,
}

impl AddedToken {
    /// A token matched anywhere and keeping the whitespace around it; a special token is matched
    /// in the raw text, another one in the normalized text (the `tokenizers` defaults).
    pub fn new(content: impl Into<String>, special: bool) -> Self {
        Self {
            content: content.into(),
            single_word: false,
            lstrip: false,
            rstrip: false,
            normalized: !special,
            special,
        }
    }
}

#[derive(Deserialize)]
struct AddedTokenJson {
    #[allow(dead_code)]
    id: u32,
    content: String,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default = "yes")]
    normalized: bool,
    #[serde(default)]
    special: bool,
}

fn yes() -> bool {
    true
}

#[derive(Deserialize)]
struct FileJson<'a> {
    #[serde(default)]
    added_tokens: Vec<AddedTokenJson>,
    #[serde(default)]
    normalizer: Option<Value>,
    #[serde(default)]
    pre_tokenizer: Option<Value>,
    #[serde(default)]
    post_processor: Option<Value>,
    #[serde(default)]
    decoder: Option<Value>,
    #[serde(default)]
    truncation: Option<Value>,
    #[serde(default)]
    padding: Option<Value>,
    #[serde(borrow)]
    model: ModelJson<'a>,
}

/// Which end truncation and padding apply to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Direction {
    Left,
    #[default]
    Right,
}

/// How a pair of sequences is truncated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum TruncationStrategy {
    /// Shorten the longer sequence first (balanced when both are long).
    #[default]
    LongestFirst,
    /// Only the first sequence (an error when it is too short to reach the length).
    OnlyFirst,
    /// Only the second sequence.
    OnlySecond,
}

/// Truncation of encodings to at most `max_length` ids (special tokens included). The cut-off
/// parts become overflowing encodings, consecutive ones sharing `stride` ids.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TruncationParams {
    pub max_length: usize,
    pub direction: Direction,
    pub strategy: TruncationStrategy,
    pub stride: usize,
}

impl Default for TruncationParams {
    fn default() -> Self {
        TruncationParams {
            max_length: 512,
            direction: Direction::Right,
            strategy: TruncationStrategy::LongestFirst,
            stride: 0,
        }
    }
}

/// Padding of encodings: to a fixed length (`length`), or to the longest of a batch (`None`),
/// rounded up to `pad_to_multiple_of`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PaddingParams {
    /// None: pad to the batch's longest encoding (a single encoding: its own length).
    pub length: Option<usize>,
    pub pad_to_multiple_of: Option<usize>,
    pub pad_id: u32,
    pub pad_type_id: u32,
    pub pad_token: String,
    pub direction: Direction,
}

impl Default for PaddingParams {
    fn default() -> Self {
        PaddingParams {
            length: None,
            pad_to_multiple_of: None,
            pad_id: 0,
            pad_type_id: 0,
            pad_token: "[PAD]".into(),
            direction: Direction::Right,
        }
    }
}

/// The result of [`Tokenizer::encode`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Encoding {
    pub(crate) ids: Vec<u32>,
    pub(crate) type_ids: Vec<u32>,
    pub(crate) special: Vec<u32>,
    pub(crate) attention: Vec<u32>,
    pub(crate) overflowing: Vec<Encoding>,
}

impl Encoding {
    fn new(ids: Vec<u32>, type_id: u32) -> Encoding {
        let n = ids.len();
        Encoding {
            ids,
            type_ids: vec![type_id; n],
            special: vec![0; n],
            attention: vec![1; n],
            overflowing: Vec::new(),
        }
    }

    pub fn get_ids(&self) -> &[u32] {
        &self.ids
    }

    /// The sequence type of each token (0 for the first sequence, 1 for the pair, as the
    /// post-processor assigns them).
    pub fn get_type_ids(&self) -> &[u32] {
        &self.type_ids
    }

    /// 1 for the tokens the post-processor or padding added, 0 for the input's.
    pub fn get_special_tokens_mask(&self) -> &[u32] {
        &self.special
    }

    /// 0 for padding, 1 elsewhere.
    pub fn get_attention_mask(&self) -> &[u32] {
        &self.attention
    }

    /// The parts truncation cut off (each post-processed and padded like the encoding).
    pub fn get_overflowing(&self) -> &[Encoding] {
        &self.overflowing
    }

    pub fn take_overflowing(&mut self) -> Vec<Encoding> {
        std::mem::take(&mut self.overflowing)
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    fn slice(&self, a: usize, b: usize) -> Encoding {
        Encoding {
            ids: self.ids[a..b].to_vec(),
            type_ids: self.type_ids[a..b].to_vec(),
            special: self.special[a..b].to_vec(),
            attention: self.attention[a..b].to_vec(),
            overflowing: Vec::new(),
        }
    }

    /// Keeps `max_len` ids; the rest becomes overflowing windows of `max_len` overlapping by
    /// `stride`.
    fn truncate(&mut self, max_len: usize, stride: usize, direction: Direction) -> Result<()> {
        let n = self.ids.len();
        if max_len >= n {
            return Ok(());
        }
        if max_len == 0 {
            let o = std::mem::take(self);
            self.overflowing.push(o);
            return Ok(());
        }
        if stride >= max_len {
            bail!("truncation stride {stride} must be smaller than the length {max_len} it applies to");
        }
        let step = max_len - stride;
        let mut parts = Vec::new();
        match direction {
            Direction::Right => {
                for start in (0..n).step_by(step) {
                    let stop = (start + max_len).min(n);
                    parts.push((start, stop));
                    if stop == n {
                        break;
                    }
                }
            }
            Direction::Left => {
                for stop in (0..n).rev().step_by(step) {
                    let stop = stop + 1;
                    let start = stop.saturating_sub(max_len);
                    if start < stop {
                        parts.push((start, stop));
                        if start == 0 {
                            break;
                        }
                    }
                }
            }
        }
        let mut first = self.slice(parts[0].0, parts[0].1);
        first.overflowing = parts[1..].iter().map(|&(a, b)| self.slice(a, b)).collect();
        *self = first;
        Ok(())
    }

    /// Appends `other`; overflowing parts combine (ours with `other`, ours with its
    /// overflowing ones, us with its overflowing ones).
    fn merge_with(&mut self, other: Encoding) {
        let mut over = Vec::new();
        for o in &self.overflowing {
            let mut x = o.clone();
            x.merge_with(other.clone());
            over.push(x);
            for oo in &other.overflowing {
                let mut x = o.clone();
                x.merge_with(oo.clone());
                over.push(x);
            }
        }
        for oo in &other.overflowing {
            let mut x = self.clone();
            x.merge_with(oo.clone());
            over.push(x);
        }
        self.ids.extend(other.ids);
        self.type_ids.extend(other.type_ids);
        self.special.extend(other.special);
        self.attention.extend(other.attention);
        self.overflowing = over;
    }

    pub(crate) fn merge(encodings: impl IntoIterator<Item = Encoding>) -> Encoding {
        let mut e = Encoding::default();
        for x in encodings {
            e.merge_with(x);
        }
        e
    }

    /// Pads to `target` ids (the overflowing parts too).
    fn pad(&mut self, target: usize, p: &PaddingParams) {
        for o in &mut self.overflowing {
            o.pad(target, p);
        }
        if self.ids.len() >= target {
            return;
        }
        let n = target - self.ids.len();
        let pad = |v: &mut Vec<u32>, x: u32| match p.direction {
            Direction::Right => v.extend(std::iter::repeat_n(x, n)),
            Direction::Left => {
                v.splice(0..0, std::iter::repeat_n(x, n));
            }
        };
        pad(&mut self.ids, p.pad_id);
        pad(&mut self.type_ids, p.pad_type_id);
        pad(&mut self.special, 1);
        pad(&mut self.attention, 0);
    }
}

/// Pads every encoding to the fixed length or the longest one, rounded up to the multiple.
fn pad_encodings(encodings: &mut [Encoding], p: &PaddingParams) {
    let Some(longest) = encodings.iter().map(Encoding::len).max() else {
        return;
    };
    let mut target = p.length.unwrap_or(longest);
    if let Some(m) = p.pad_to_multiple_of
        && m > 0
        && !target.is_multiple_of(m)
    {
        target += m - target % m;
    }
    for e in encodings {
        e.pad(target, p);
    }
}

/// Truncates an encoding (and its pair) to `params.max_length` ids in total.
fn truncate_encodings(encoding: &mut Encoding, pair: Option<&mut Encoding>, t: &TruncationParams) -> Result<()> {
    if t.max_length == 0 {
        encoding.truncate(0, t.stride, t.direction)?;
        if let Some(p) = pair {
            p.truncate(0, t.stride, t.direction)?;
        }
        return Ok(());
    }
    let total = encoding.len() + pair.as_ref().map_or(0, |p| p.len());
    if total <= t.max_length {
        return Ok(());
    }
    let to_remove = total - t.max_length;
    match t.strategy {
        TruncationStrategy::LongestFirst => match pair {
            Some(p) => {
                let (mut n1, mut n2) = (encoding.len(), p.len());
                let swap = n1 > n2;
                if swap {
                    std::mem::swap(&mut n1, &mut n2);
                }
                n2 = if n1 > t.max_length { n1 } else { n1.max(t.max_length - n1) };
                if n1 + n2 > t.max_length {
                    n1 = t.max_length / 2;
                    n2 = n1 + t.max_length % 2;
                }
                if swap {
                    std::mem::swap(&mut n1, &mut n2);
                }
                encoding.truncate(n1, t.stride, t.direction)?;
                p.truncate(n2, t.stride, t.direction)?;
            }
            None => encoding.truncate(total - to_remove, t.stride, t.direction)?,
        },
        TruncationStrategy::OnlyFirst | TruncationStrategy::OnlySecond => {
            let target = if t.strategy == TruncationStrategy::OnlyFirst {
                encoding
            } else {
                pair.ok_or_else(|| anyhow!("truncation: the second sequence was not provided"))?
            };
            let n = target.len();
            if n <= to_remove {
                bail!("truncation: the sequence to truncate is too short to respect max_length");
            }
            target.truncate(n - to_remove, t.stride, t.direction)?;
        }
    }
    Ok(())
}

/// What [`Tokenizer::encode`] accepts: a text, or a text already split into words (each one
/// tokenized on its own, as `is_split_into_words` inputs are).
pub enum InputSequence<'a> {
    Raw(Cow<'a, str>),
    PreTokenized(Vec<Cow<'a, str>>),
}

impl<'a> From<&'a str> for InputSequence<'a> {
    fn from(s: &'a str) -> Self {
        InputSequence::Raw(Cow::Borrowed(s))
    }
}

impl<'a> From<&'a &'a str> for InputSequence<'a> {
    fn from(s: &'a &'a str) -> Self {
        InputSequence::Raw(Cow::Borrowed(s))
    }
}

impl<'a> From<&'a String> for InputSequence<'a> {
    fn from(s: &'a String) -> Self {
        InputSequence::Raw(Cow::Borrowed(s))
    }
}

impl From<String> for InputSequence<'_> {
    fn from(s: String) -> Self {
        InputSequence::Raw(Cow::Owned(s))
    }
}

impl<'a> From<&'a [&'a str]> for InputSequence<'a> {
    fn from(s: &'a [&'a str]) -> Self {
        InputSequence::PreTokenized(s.iter().map(|&w| Cow::Borrowed(w)).collect())
    }
}

impl<'a> From<Vec<&'a str>> for InputSequence<'a> {
    fn from(s: Vec<&'a str>) -> Self {
        InputSequence::PreTokenized(s.into_iter().map(Cow::Borrowed).collect())
    }
}

impl<'a> From<&'a [String]> for InputSequence<'a> {
    fn from(s: &'a [String]) -> Self {
        InputSequence::PreTokenized(s.iter().map(|w| Cow::Borrowed(w.as_str())).collect())
    }
}

impl From<Vec<String>> for InputSequence<'_> {
    fn from(s: Vec<String>) -> Self {
        InputSequence::PreTokenized(s.into_iter().map(Cow::Owned).collect())
    }
}

/// A single sequence or a pair (`(first, second)`), for [`Tokenizer::encode`].
pub enum EncodeInput<'a> {
    Single(InputSequence<'a>),
    Dual(InputSequence<'a>, InputSequence<'a>),
}

impl<'a, I: Into<InputSequence<'a>>> From<I> for EncodeInput<'a> {
    fn from(i: I) -> Self {
        EncodeInput::Single(i.into())
    }
}

impl<'a, A: Into<InputSequence<'a>>, B: Into<InputSequence<'a>>> From<(A, B)> for EncodeInput<'a> {
    fn from((a, b): (A, B)) -> Self {
        EncodeInput::Dual(a.into(), b.into())
    }
}

/// Leftmost-longest matching over a set of strings (the added tokens).
#[derive(Clone)]
struct Matcher {
    /// (node, byte) -> node; node 0 is the root.
    next: HashMap<(u32, u8), u32>,
    /// node -> added-token id for nodes that end a token.
    end: HashMap<u32, u32>,
    first: [bool; 256],
    nodes: u32,
}

impl Default for Matcher {
    fn default() -> Self {
        Matcher {
            next: HashMap::new(),
            end: HashMap::new(),
            first: [false; 256],
            nodes: 1,
        }
    }
}

impl Matcher {
    fn new<'a>(words: impl IntoIterator<Item = (&'a str, u32)>) -> Matcher {
        let mut m = Matcher::default();
        for (w, id) in words {
            if w.is_empty() {
                continue;
            }
            m.first[w.as_bytes()[0] as usize] = true;
            let mut n = 0u32;
            for &b in w.as_bytes() {
                n = match m.next.get(&(n, b)) {
                    Some(&x) => x,
                    None => {
                        let x = m.nodes;
                        m.nodes += 1;
                        m.next.insert((n, b), x);
                        x
                    }
                };
            }
            // (The first of equal words is the one matched.)
            m.end.entry(n).or_insert(id);
        }
        m
    }

    fn is_empty(&self) -> bool {
        self.end.is_empty()
    }

    /// The leftmost-longest match at or after `from`: (start, end, id).
    fn find(&self, s: &[u8], from: usize) -> Option<(usize, usize, u32)> {
        for i in from..s.len() {
            if !self.first[s[i] as usize] {
                continue;
            }
            let mut n = 0u32;
            let mut best = None;
            for (k, &b) in s[i..].iter().enumerate() {
                match self.next.get(&(n, b)) {
                    Some(&x) => n = x,
                    None => break,
                }
                if let Some(&id) = self.end.get(&n) {
                    best = Some((i, i + k + 1, id));
                }
            }
            if best.is_some() {
                return best;
            }
        }
        None
    }
}

/// A piece of the input: text still to tokenize, or an added token already identified.
enum Seg {
    Text(Piece),
    Token(u32),
}

/// A tokenizer loaded from a `tokenizer.json`.
#[derive(Clone)]
pub struct Tokenizer {
    model: Arc<Model>,
    // A cached GGUF's original settings live only as long as its users.
    source: Option<Arc<BpeSource>>,
    normalizer: Option<Normalizer>,
    pre_tokenizer: Option<PreTokenizer>,
    post_processor: Option<PostProcessor>,
    decoder: Option<Decoder>,
    added: HashMap<u32, AddedToken>,
    /// Most checkpoints group added tokens at one end of the vocabulary.
    /// Outside this range decoding can skip the added-token hash table.
    added_bounds: (u32, u32),
    /// The ids of `added` in the order they were first added (which of two that read the same
    /// is matched: [`Tokenizer::build_matchers`]).
    added_order: Vec<u32>,
    added_ids: HashMap<String, u32>,
    /// Normalized forms of normalized added tokens (when they differ from the content).
    normalized_cache: HashMap<u32, String>,
    special: HashSet<String>,
    raw_matcher: Matcher,
    norm_matcher: Matcher,
    truncation: Option<TruncationParams>,
    padding: Option<PaddingParams>,
    /// Special added tokens in the input are tokenized as plain text.
    encode_special_tokens: bool,
    /// Whether pieces need to know if they start at the input's start through the normalizer
    /// (Metaspace `prepend_scheme: first`).
    track_start: bool,
    /// Encoding refuses an id at or past this ([`Tokenizer::set_id_limit`]).
    id_limit: Option<u32>,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab_size", &self.model.vocab_size())
            .field("added_tokens", &self.added.len())
            .finish_non_exhaustive()
    }
}

fn direction(v: &Value) -> Direction {
    if v.as_str() == Some("Left") {
        Direction::Left
    } else {
        Direction::Right
    }
}

/// A checkpoint's BPE tables alongside its tokenizer settings. Keep the large
/// tables out of JSON unless a caller explicitly requests a tokenizer.json.
pub(crate) struct BpeSpec<'a> {
    pub settings: Value,
    pub vocab: HashMap<String, u32>,
    pub merges: BpeMerges<'a>,
}

pub(crate) enum BpeMerges<'a> {
    Text(Vec<&'a str>),
    Pairs(Vec<(&'a str, &'a str)>),
    /// tiktoken: normal token ids, in source order. The id is the rank.
    Ranked(Vec<u32>),
    /// Pairs some of which are not in the source as they are (Gemma 3 GGUF's user-defined
    /// tokens, stored with spaces for `▁`).
    Cows(Vec<(std::borrow::Cow<'a, str>, std::borrow::Cow<'a, str>)>),
}

impl BpeSpec<'_> {
    pub fn into_json(mut self) -> Value {
        let model = &mut self.settings["model"];
        // Keep exported tokenizers reproducible across processes. The lookup
        // table has a randomized iteration order.
        let mut vocab: Vec<_> = self.vocab.into_iter().collect();
        vocab.sort_unstable_by_key(|(_, id)| *id);
        let merges = match self.merges {
            BpeMerges::Text(m) => serde_json::json!(m),
            BpeMerges::Pairs(m) => serde_json::json!(m),
            BpeMerges::Ranked(m) => {
                let text: HashMap<_, _> = vocab.iter().map(|(s, id)| (*id, s.as_str())).collect();
                let normal: HashSet<_> = m.iter().map(|id| text[id]).collect();
                let mut pairs = Vec::new();
                for id in m {
                    let word = text[&id];
                    for (i, _) in word.char_indices().skip(1) {
                        let (a, b) = word.split_at(i);
                        if normal.contains(a) && normal.contains(b) {
                            pairs.push(serde_json::json!([a, b]));
                        }
                    }
                }
                Value::Array(pairs)
            }
            BpeMerges::Cows(m) => serde_json::json!(m),
        };
        model["vocab"] = Value::Object(vocab.into_iter().map(|(s, id)| (s, Value::from(id))).collect());
        model["merges"] = merges;
        self.settings
    }

    pub fn build(self) -> Result<Tokenizer> {
        self.build_with_settings().map(|(tok, _)| tok)
    }

    fn build_with_settings(self) -> Result<(Tokenizer, Value)> {
        let f = FileJson::deserialize(&self.settings).context("tokenizer.json")?;
        let tok = Tokenizer::from_parts(f, |m| Model::from_bpe(m, self.vocab, self.merges))?;
        Ok((tok, self.settings))
    }
}

/// Share only a live tokenizer's read-only vocabulary and merge table.
/// The settings rebuild the smaller per-tokenizer matchers and options.
#[derive(Default)]
pub(crate) struct CachedBpe(Weak<BpeSource>);

struct BpeSource {
    settings: Value,
    model: Arc<Model>,
}

impl CachedBpe {
    pub(crate) fn live(&self) -> bool {
        self.0.strong_count() > 0
    }

    pub(crate) fn load<'a>(&mut self, spec: impl FnOnce() -> Result<BpeSpec<'a>>) -> Result<Tokenizer> {
        let (mut tok, source) = if let Some(source) = self.0.upgrade() {
            let f = FileJson::deserialize(&source.settings).context("tokenizer.json")?;
            (Tokenizer::from_parts(f, |_| Ok(source.model.clone()))?, source)
        } else {
            let (tok, settings) = spec()?.build_with_settings()?;
            let source = Arc::new(BpeSource {
                model: tok.model.clone(),
                settings,
            });
            self.0 = Arc::downgrade(&source);
            (tok, source)
        };
        tok.source = Some(source);
        Ok(tok)
    }
}

impl Tokenizer {
    #[cfg(test)]
    pub(crate) fn shares_model(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.model, &other.model)
    }

    /// Loads a `tokenizer.json` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Tokenizer> {
        let path = path.as_ref();
        Self::from_bytes(crate::fsx::read(path)?).with_context(|| format!("tokenizer {}", path.display()))
    }

    /// Parses the contents of a `tokenizer.json`.
    pub fn from_bytes(bytes: impl AsRef<[u8]>) -> Result<Tokenizer> {
        let f: FileJson<'_> = serde_json::from_slice(bytes.as_ref()).context("tokenizer.json")?;
        Self::from_parts(f, Model::from_json)
    }

    fn from_parts<'a, M: Into<Arc<Model>>>(f: FileJson<'a>, make_model: impl FnOnce(ModelJson<'a>) -> Result<M>) -> Result<Tokenizer> {
        let model = make_model(f.model)?.into();
        let some = |v: Option<Value>| v.filter(|v| !v.is_null());
        let normalizer = some(f.normalizer).map(|v| Normalizer::from_json(&v)).transpose()?;
        let pre_tokenizer = some(f.pre_tokenizer).map(|v| PreTokenizer::from_json(&v)).transpose()?;
        let post_processor = some(f.post_processor).map(|v| PostProcessor::from_json(&v)).transpose()?;
        let decoder = some(f.decoder).map(|v| Decoder::from_json(&v)).transpose()?;
        let truncation = some(f.truncation)
            .map(|t| -> Result<TruncationParams> {
                Ok(TruncationParams {
                    max_length: t["max_length"].as_u64().unwrap_or(512) as usize,
                    direction: direction(&t["direction"]),
                    strategy: match t["strategy"].as_str().unwrap_or("LongestFirst") {
                        "LongestFirst" => TruncationStrategy::LongestFirst,
                        "OnlyFirst" => TruncationStrategy::OnlyFirst,
                        "OnlySecond" => TruncationStrategy::OnlySecond,
                        s => bail!("unsupported truncation strategy {s}"),
                    },
                    stride: t["stride"].as_u64().unwrap_or(0) as usize,
                })
            })
            .transpose()?;
        let padding = some(f.padding).map(|p| PaddingParams {
            length: p["strategy"]["Fixed"].as_u64().map(|n| n as usize),
            pad_to_multiple_of: p["pad_to_multiple_of"].as_u64().map(|n| n as usize),
            pad_id: p["pad_id"].as_u64().unwrap_or(0) as u32,
            pad_type_id: p["pad_type_id"].as_u64().unwrap_or(0) as u32,
            pad_token: p["pad_token"].as_str().unwrap_or("[PAD]").to_string(),
            direction: direction(&p["direction"]),
        });
        let mut t = Tokenizer {
            model,
            source: None,
            normalizer,
            pre_tokenizer,
            post_processor,
            decoder,
            added: HashMap::new(),
            added_bounds: (u32::MAX, 0),
            added_order: Vec::new(),
            added_ids: HashMap::new(),
            normalized_cache: HashMap::new(),
            special: HashSet::new(),
            raw_matcher: Matcher::default(),
            norm_matcher: Matcher::default(),
            truncation,
            padding,
            encode_special_tokens: false,
            track_start: false,
            id_limit: None,
        };
        t.track_start = t.pre_tokenizer.as_ref().is_some_and(PreTokenizer::uses_first);
        // Ids as the reference assigns them (the file's ids are not used): a token in the
        // vocabulary (or added before) keeps that id, the others are numbered from the
        // vocabulary size on.
        let mut next_id = t.model.vocab_size() as u32;
        for a in f.added_tokens {
            if a.content.is_empty() {
                continue;
            }
            let tok = AddedToken {
                content: a.content,
                single_word: a.single_word,
                lstrip: a.lstrip,
                rstrip: a.rstrip,
                normalized: a.normalized,
                special: a.special,
            };
            if let Some(id) = t.added_ids.get(&tok.content)
                && t.added.get(id) == Some(&tok)
            {
                continue;
            }
            let id = match t.token_to_id(&tok.content) {
                Some(id) => id,
                None => {
                    next_id += 1;
                    next_id - 1
                }
            };
            if tok.normalized
                && let Some(n) = &t.normalizer
            {
                let normed = n.normalize(tok.content.clone());
                if normed != tok.content {
                    t.normalized_cache.insert(id, normed);
                }
            }
            if tok.special {
                t.special.insert(tok.content.clone());
            }
            t.added_ids.insert(tok.content.clone(), id);
            t.insert_added(id, tok);
        }
        t.build_matchers();
        Ok(t)
    }

    /// Adds (or replaces) the added token `id`.
    fn insert_added(&mut self, id: u32, tok: AddedToken) {
        if self.added.insert(id, tok).is_none() {
            self.added_bounds.0 = self.added_bounds.0.min(id);
            self.added_bounds.1 = self.added_bounds.1.max(id);
            self.added_order.push(id);
        }
    }

    /// The matchers of the added tokens (raw and normalized text). Of tokens that read the
    /// same (normalized ones whose normalized forms are equal), the first one added is matched,
    /// specials first: HF tokenizers builds its trie of the special tokens then the others, in
    /// the order they were added, and takes the first of equal patterns.
    fn build_matchers(&mut self) {
        let mut order = self.added_order.clone();
        order.sort_by_key(|id| !self.added[id].special);
        let tokens = || order.iter().map(|id| (*id, &self.added[id]));
        let raw = Matcher::new(tokens().filter(|(_, a)| !a.normalized).map(|(id, a)| (a.content.as_str(), id)));
        let norm = Matcher::new(
            tokens()
                .filter(|(_, a)| a.normalized)
                .map(|(id, a)| (self.normalized_cache.get(&id).map(String::as_str).unwrap_or(a.content.as_str()), id)),
        );
        (self.raw_matcher, self.norm_matcher) = (raw, norm);
    }

    /// Adds special tokens (matched on the raw text, never split) at the given ids: what
    /// transformers does with the `additional_special_tokens` of a `tokenizer_config.json` that
    /// `tokenizer.json` does not hold, which it numbers after the last id. A token already there
    /// under that id is left as it is; an id held by another token, or the token under another
    /// id, is an error.
    pub fn add_special_tokens_at(&mut self, tokens: &[(&str, u32)]) -> Result<()> {
        for &(content, id) in tokens {
            match (self.token_to_id(content), self.token_str(id)) {
                (Some(have), _) if have != id => bail!("tokenizer: {content:?} is token {have}, not {id}"),
                (Some(_), _) if self.added.contains_key(&id) => continue,
                (None, Some(other)) => bail!("tokenizer: id {id} is {other:?}, not {content:?}"),
                _ => {}
            }
            self.special.insert(content.to_string());
            self.added_ids.insert(content.to_string(), id);
            self.insert_added(
                id,
                AddedToken {
                    content: content.to_string(),
                    single_word: false,
                    lstrip: false,
                    rstrip: false,
                    normalized: false,
                    special: true,
                },
            );
        }
        self.build_matchers();
        Ok(())
    }

    /// Adds the tokens a `tokenizer_config.json` lists in `added_tokens_decoder` and
    /// `tokenizer.json` does not hold, as transformers does when it loads the two files: in the
    /// order of their ids, each numbered after the last id in use. Qwen3.5-4B-Base is such a
    /// pair: its `tokenizer.json` stops before `<tool_response>`, `</tool_response>`, `<think>`
    /// and `</think>`, which its chat template writes and its embedding table has trained rows
    /// for. Only a token that is in no vocabulary yet and whose listed id is the one that
    /// numbering gives is added; the first one that would get another id ends the additions
    /// (nothing says which id is meant then). Returns how many were added.
    pub fn add_config_tokens(&mut self, config: &Value) -> usize {
        let Some(listed) = config["added_tokens_decoder"].as_object() else {
            return 0;
        };
        let mut listed: Vec<(u32, &Value)> = listed.iter().filter_map(|(id, t)| Some((id.parse().ok()?, t))).collect();
        listed.sort_by_key(|&(id, _)| id);
        let mut added = 0;
        for (id, t) in listed {
            let Some(content) = t["content"].as_str().filter(|c| !c.is_empty()) else {
                continue;
            };
            if self.token_to_id(content).is_some() {
                continue;
            }
            let next = (self.model.vocab_size() as u32).max(self.added.keys().max().map_or(0, |m| m + 1));
            if id != next || self.token_str(id).is_some() {
                break;
            }
            let flag = |k: &str, default: bool| t[k].as_bool().unwrap_or(default);
            let special = flag("special", false);
            let tok = AddedToken {
                content: content.to_string(),
                single_word: flag("single_word", false),
                lstrip: flag("lstrip", false),
                rstrip: flag("rstrip", false),
                normalized: flag("normalized", !special),
                special,
            };
            if tok.normalized
                && let Some(n) = &self.normalizer
            {
                let normed = n.normalize(tok.content.clone());
                if normed != tok.content {
                    self.normalized_cache.insert(id, normed);
                }
            }
            if special {
                self.special.insert(tok.content.clone());
            }
            self.added_ids.insert(tok.content.clone(), id);
            self.insert_added(id, tok);
            added += 1;
        }
        if added > 0 {
            self.build_matchers();
        }
        added
    }

    /// Sets (or clears) truncation (an error when the stride does not fit in the length left
    /// once the special tokens are counted).
    pub fn with_truncation(&mut self, t: Option<TruncationParams>) -> Result<&mut Self> {
        if let Some(t) = &t {
            let added = self.post_processor.as_ref().map_or(0, |p| p.added_tokens(false));
            match t.max_length.checked_sub(added) {
                Some(n) if n >= t.stride => {}
                _ => bail!(
                    "truncation stride {} does not fit in max_length {} minus {added} special tokens",
                    t.stride,
                    t.max_length
                ),
            }
        }
        self.truncation = t;
        Ok(self)
    }

    pub fn get_truncation(&self) -> Option<&TruncationParams> {
        self.truncation.as_ref()
    }

    /// Sets (or clears) padding.
    pub fn with_padding(&mut self, p: Option<PaddingParams>) -> &mut Self {
        self.padding = p;
        self
    }

    pub fn get_padding(&self) -> Option<&PaddingParams> {
        self.padding.as_ref()
    }

    /// Whether special added tokens in the input are tokenized as plain text (instead of
    /// becoming their own id).
    pub fn set_encode_special_tokens(&mut self, value: bool) {
        self.encode_special_tokens = value;
    }

    pub fn get_encode_special_tokens(&self) -> bool {
        self.encode_special_tokens
    }

    /// The whole vocabulary (token -> id), optionally with the added tokens.
    pub fn get_vocab(&self, with_added_tokens: bool) -> HashMap<String, u32> {
        let mut v = self.model.vocab().clone();
        if with_added_tokens {
            v.extend(self.added_ids.iter().map(|(t, &id)| (t.clone(), id)));
        }
        v
    }

    /// For building the token trie without copying the vocabulary. An
    /// added token already in the model appears twice under the same id.
    pub(crate) fn entries(&self) -> impl Iterator<Item = (&str, u32)> {
        self.model.vocab().iter().chain(&self.added_ids).map(|(s, &id)| (s.as_str(), id))
    }

    /// A byte-level decoder gives a token the same bytes in any position,
    /// including the bytes of incomplete UTF-8 sequences.
    pub(crate) fn byte_level_token(&self, id: u32) -> Option<Vec<u8>> {
        if matches!(self.decoder, Some(Decoder::ByteLevel)) {
            Some(decode::byte_level_bytes(std::iter::once(self.token_str(id)?)))
        } else {
            None
        }
    }

    /// `text` through the normalizer (`backend_tokenizer.normalizer.normalize_str`); unchanged
    /// without one.
    pub fn normalize_str(&self, text: &str) -> String {
        match &self.normalizer {
            Some(n) => n.normalize(text.to_string()),
            None => text.to_string(),
        }
    }

    /// The id of a token (added tokens first, then the model vocabulary).
    /// (None for a token past the limit of [`Tokenizer::set_id_limit`]: the model has no row
    /// for it.)
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.added_ids
            .get(token)
            .copied()
            .or_else(|| self.model.token_to_id(token))
            .filter(|&id| self.id_limit.is_none_or(|n| id < n))
    }

    /// The text of a token id (an added token's normalized form when it has one).
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.token_str(id).map(str::to_string)
    }

    pub(crate) fn token_str(&self, id: u32) -> Option<&str> {
        let (first, last) = self.added_bounds;
        if (first..=last).contains(&id)
            && let Some(a) = self.added.get(&id)
        {
            return Some(self.normalized_cache.get(&id).map(String::as_str).unwrap_or(&a.content));
        }
        self.model.id_to_token(id)
    }

    /// Caller-supplied IDs must exist in the tokenizer and fit the model's embedding table.
    pub(crate) fn validate_ids(&self, ids: &[u32], vocab_size: usize) -> Result<()> {
        if ids.is_empty() {
            bail!("empty token input");
        }
        for &id in ids {
            if id as usize >= vocab_size || self.token_str(id).is_none() {
                bail!("unknown token id {id}");
            }
        }
        Ok(())
    }

    /// The vocabulary size: the model's, plus the added tokens it does not already contain.
    pub fn get_vocab_size(&self, with_added_tokens: bool) -> usize {
        let base = self.model.vocab_size();
        if !with_added_tokens {
            return base;
        }
        base + self.added_ids.keys().filter(|t| self.model.token_to_id(t).is_none()).count()
    }

    /// The added tokens by id.
    pub fn get_added_tokens_decoder(&self) -> HashMap<u32, AddedToken> {
        self.added.clone()
    }

    /// Splits `p` at the added tokens `m` finds (honoring single_word / lstrip / rstrip).
    /// `literal`: no added token is looked for.
    fn split_added(&self, p: Piece, m: &Matcher, literal: bool, out: &mut Vec<Seg>) {
        if literal || m.is_empty() {
            out.push(Seg::Text(p));
            return;
        }
        let s = p.s.as_str();
        let b = s.as_bytes();
        let mut done = 0;
        let mut pos = 0;
        while let Some((mut start, mut stop, id)) = m.find(b, pos) {
            pos = stop;
            let a = &self.added[&id];
            if self.encode_special_tokens && a.special {
                continue;
            }
            if a.single_word {
                let start_ok = start == 0 || !s[..start].chars().next_back().is_some_and(unicode::is_word_char);
                let stop_ok = stop == s.len() || !s[stop..].chars().next().is_some_and(unicode::is_word_char);
                if !start_ok || !stop_ok {
                    continue;
                }
            }
            if a.lstrip {
                let ws = s[..start].trim_end_matches(char::is_whitespace).len();
                start = ws.max(done);
            }
            if a.rstrip {
                // The search resumes at the token's own end, as in the reference implementation.
                stop = s.len() - s[stop..].trim_start_matches(char::is_whitespace).len();
            }
            if done < start {
                out.push(Seg::Text(p.slice(done, start)));
            }
            out.push(Seg::Token(id));
            done = stop;
        }
        if done < s.len() || s.is_empty() {
            out.push(Seg::Text(p.slice(done, s.len())));
        }
    }

    /// The pieces of one text, in order: added tokens and pre-tokenized text. `literal`: the
    /// text holds no added token (their spellings are text).
    fn splits(&self, text: &str, literal: bool, pre: Option<&PreTokenizer>, out: &mut Vec<Seg>) {
        let mut raw = Vec::new();
        self.split_added(Piece::segment(text.to_string(), 0), &self.raw_matcher, literal, &mut raw);
        for seg in raw {
            match seg {
                Seg::Token(id) => out.push(Seg::Token(id)),
                Seg::Text(p) => {
                    let p = match &self.normalizer {
                        Some(n) if self.track_start => {
                            let (s, zero) = n.normalize_tracked(p.s, p.shift0, p.zero);
                            Piece { s, zero, ..p }
                        }
                        // Untracked: nothing reads where the start went, but the old count
                        // would not even fall on a char boundary of the new text.
                        Some(n) => Piece {
                            s: n.normalize(p.s),
                            zero: 0,
                            ..p
                        },
                        None => p,
                    };
                    let mut segs = Vec::new();
                    // The reference re-slices the normalized text here, matches or not.
                    let p = if p.s.is_empty() { p } else { p.slice(0, p.s.len()) };
                    self.split_added(p, &self.norm_matcher, literal, &mut segs);
                    for seg in segs {
                        match seg {
                            Seg::Token(id) => out.push(Seg::Token(id)),
                            Seg::Text(p) => {
                                if p.s.is_empty() {
                                    continue;
                                }
                                match pre {
                                    Some(t) => out.extend(t.apply(vec![p]).into_iter().map(Seg::Text)),
                                    None => out.push(Seg::Text(p)),
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// A long prompt can reuse deterministic BPE results within the
    /// call. ByteLevel maps each input byte to exactly one character, so
    /// equal input ranges can share a result even before conversion.
    fn tokenize_pieces<'a>(&self, segs: &'a [Seg], re: Option<&regex::Regex>, ids: &mut Vec<u32>) -> Result<()> {
        const MAX_PIECES: usize = 4096;
        let reusable = self.model.cache_pieces(re.is_some());
        let mut seen = HashMap::new();
        let mut scratch = String::new();
        let mut piece = |word: &'a str, cache: bool, ids: &mut Vec<u32>| -> Result<()> {
            if word.is_empty() {
                return Ok(());
            }
            if cache && let Some(&(start, end)) = seen.get(word) {
                ids.extend_from_within(start..end);
                return Ok(());
            }
            let start = ids.len();
            let input = if re.is_some() && !word.as_bytes().iter().all(u8::is_ascii_graphic) {
                let alphabet = pretok::bytes_char();
                scratch.clear();
                scratch.extend(word.bytes().map(|b| alphabet[b as usize]));
                scratch.as_str()
            } else {
                word
            };
            self.model.tokenize(input, ids)?;
            if cache && seen.len() < MAX_PIECES {
                seen.insert(word, (start, ids.len()));
            }
            Ok(())
        };
        for seg in segs {
            match seg {
                Seg::Token(id) => ids.push(*id),
                Seg::Text(p) => match re {
                    None => piece(&p.s, reusable && segs.len() >= 64, ids)?,
                    Some(re) => {
                        let hits = re.find_iter(&p.s);
                        let cache = reusable && (segs.len() >= 64 || hits.len() >= 64);
                        let mut last = 0;
                        for (a, b) in hits {
                            if last < a {
                                piece(&p.s[last..a], cache, ids)?;
                            }
                            piece(&p.s[a..b], cache, ids)?;
                            last = b;
                        }
                        piece(&p.s[last..], cache, ids)?;
                    }
                },
            }
        }
        Ok(())
    }

    /// The ids of one text (added tokens, normalizer, pre-tokenizer, model). With `limit`, the
    /// pieces are tokenized from the truncated end only until that many ids are reached (the
    /// reference's early truncation: later pieces are dropped).
    fn tokenize(&self, text: &str, literal: bool, limit: Option<(usize, Direction)>, ids: &mut Vec<u32>) -> Result<()> {
        let mut segs = Vec::new();
        // Early truncation needs access to both ends of the list of pieces.
        let pre = self.pre_tokenizer.as_ref();
        let re = if limit.is_none() {
            pre.and_then(PreTokenizer::byte_level_split)
        } else {
            None
        };
        self.splits(text, literal, pre.filter(|_| re.is_none()), &mut segs);
        let Some((max, dir)) = limit else {
            return self.tokenize_pieces(&segs, re, ids);
        };
        let mut parts: Vec<Vec<u32>> = Vec::new();
        let mut total = 0;
        let order: Box<dyn Iterator<Item = Seg>> = match dir {
            Direction::Right => Box::new(segs.into_iter()),
            Direction::Left => Box::new(segs.into_iter().rev()),
        };
        for seg in order {
            match seg {
                Seg::Token(id) => {
                    total += 1;
                    parts.push(vec![id]);
                }
                Seg::Text(p) => {
                    let mut v = Vec::new();
                    self.model.tokenize(&p.s, &mut v)?;
                    total += v.len();
                    parts.push(v);
                    if total >= max {
                        break;
                    }
                }
            }
        }
        if dir == Direction::Left {
            parts.reverse();
        }
        ids.extend(parts.into_iter().flatten());
        Ok(())
    }

    /// The ids of `text` taken as text only: no added token is matched in it (the spelling of a
    /// special token becomes the ordinary tokens of its characters), and neither the
    /// post-processor nor truncation or padding applies. What the reference gives with a copy of
    /// the tokenizer whose `added_tokens` are removed; for text a chat template must not read as
    /// markup (see [`crate::chat::Prompt`]).
    pub fn encode_literal(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 4);
        self.tokenize(text, true, None, &mut ids)?;
        self.check_limit(&ids)?;
        Ok(ids)
    }

    /// Fill-in-the-middle input for tokenizers with Qwen or StarCoder
    /// prefix, suffix and middle markers. Treat code on either side
    /// literally, even when it spells one of the control tokens.
    pub fn encode_infill(&self, prefix: &str, suffix: &str) -> Result<Vec<u32>> {
        self.encode_infill_ids(&self.encode_literal(prefix)?, suffix)
    }

    /// As [`Self::encode_infill`], preserving the prefix's exact token IDs.
    pub fn encode_infill_ids(&self, prefix: &[u32], suffix: &str) -> Result<Vec<u32>> {
        let markers = [
            ["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"],
            ["<fim_prefix>", "<fim_suffix>", "<fim_middle>"],
        ];
        let [pre, suf, mid] = markers
            .into_iter()
            .find_map(|set| {
                let [a, b, c] = set.map(|token| self.added_token_to_id(token));
                let (a, b, c) = (a?, b?, c?);
                (a != b && b != c && a != c).then_some([a, b, c])
            })
            .context("this tokenizer has no supported fill-in-the-middle markers")?;
        if !prefix.is_empty() {
            self.validate_ids(prefix, usize::MAX)?;
            self.check_limit(prefix)?;
        }
        let tail = self.encode_literal(suffix)?;
        let mut ids = Vec::with_capacity(3 + prefix.len() + tail.len());
        ids.push(pre);
        ids.extend_from_slice(prefix);
        ids.push(suf);
        ids.extend_from_slice(&tail);
        ids.push(mid);
        Ok(ids)
    }

    /// Makes encoding refuse an id at or past `n` (None: any id): the rows of the embedding
    /// table the ids index, so that a vocabulary whose ids go past the model's (a damaged or
    /// mismatched `tokenizer.json`) gives an error instead of an index past the table.
    pub fn set_id_limit(&mut self, n: Option<usize>) {
        self.id_limit = n.map(|n| n.min(u32::MAX as usize) as u32);
    }

    /// The limit [`Tokenizer::set_id_limit`] set.
    pub fn id_limit(&self) -> Option<usize> {
        self.id_limit.map(|n| n as usize)
    }

    fn check_limit(&self, ids: &[u32]) -> Result<()> {
        if let Some(n) = self.id_limit
            && let Some(&bad) = ids.iter().find(|&&id| id >= n)
        {
            let t = self.token_str(bad).map(|t| format!(" ({t:?})")).unwrap_or_default();
            bail!("token id {bad}{t} is past the model's vocabulary of {n}");
        }
        Ok(())
    }

    /// The id of an added token (`<|im_end|>`, ...) by its content; None for a token of the
    /// model's vocabulary only and for text that is no token.
    pub fn added_token_to_id(&self, token: &str) -> Option<u32> {
        self.added_ids
            .get(token)
            .copied()
            .filter(|&id| self.id_limit.is_none_or(|n| id < n))
    }

    fn encode_sequence(&self, seq: &InputSequence, type_id: u32) -> Result<Encoding> {
        let mut ids = Vec::new();
        // Early truncation (not for the first sequence when only the second is truncated).
        let limit = self
            .truncation
            .as_ref()
            .filter(|t| t.strategy != TruncationStrategy::OnlySecond || type_id != 0)
            .map(|t| (t.max_length, t.direction));
        match seq {
            InputSequence::Raw(s) => {
                ids.reserve(s.len() / 3 + 4);
                self.tokenize(s, false, limit, &mut ids)?;
            }
            InputSequence::PreTokenized(words) => {
                for w in words {
                    self.tokenize(w, false, limit, &mut ids)?;
                }
            }
        }
        Ok(Encoding::new(ids, type_id))
    }

    /// Encodes a text, a pre-tokenized text (a list of words) or a pair of them (`(a, b)`);
    /// `add_special_tokens` lets the post-processor add its tokens (BOS, `[CLS]`, ...). Then
    /// truncation and padding apply, when set.
    pub fn encode<'s>(&self, input: impl Into<EncodeInput<'s>>, add_special_tokens: bool) -> Result<Encoding> {
        let (a, b) = match input.into() {
            EncodeInput::Single(a) => (a, None),
            EncodeInput::Dual(a, b) => (a, Some(b)),
        };
        let encoding = self.encode_sequence(&a, 0)?;
        let pair = b.map(|b| self.encode_sequence(&b, 1)).transpose()?;
        self.finish_encoding(encoding, pair, add_special_tokens)
    }

    /// Apply the model's template, truncation and padding to an already tokenized sequence.
    pub(crate) fn encode_ids(&self, ids: Vec<u32>) -> Result<Encoding> {
        self.finish_encoding(Encoding::new(ids, 0), None, true)
    }

    fn finish_encoding(&self, mut encoding: Encoding, mut pair: Option<Encoding>, add_special_tokens: bool) -> Result<Encoding> {
        if let Some(t) = &self.truncation {
            let added = match &self.post_processor {
                Some(p) if add_special_tokens => p.added_tokens(pair.is_some()),
                _ => 0,
            };
            let mut t = t.clone();
            if added > 0 {
                t.max_length = t
                    .max_length
                    .checked_sub(added)
                    .ok_or_else(|| anyhow!("truncation max_length {} is below the {added} special tokens", t.max_length))?;
            }
            truncate_encodings(&mut encoding, pair.as_mut(), &t)?;
        }
        let mut encoding = match &self.post_processor {
            Some(p) => p.process(encoding, pair, add_special_tokens)?,
            None => Encoding::merge(std::iter::once(encoding).chain(pair)),
        };
        if let Some(p) = &self.padding {
            pad_encodings(std::slice::from_mut(&mut encoding), p);
        }
        self.check_limit(&encoding.ids)?;
        for o in &encoding.overflowing {
            self.check_limit(&o.ids)?;
        }
        Ok(encoding)
    }

    /// Encodes several inputs (in parallel); with padding to the longest, they all get the
    /// length of the longest.
    pub fn encode_batch<'s, E: Into<EncodeInput<'s>> + Send>(&self, inputs: Vec<E>, add_special_tokens: bool) -> Result<Vec<Encoding>> {
        let inputs: Vec<EncodeInput<'s>> = inputs.into_iter().map(Into::into).collect();
        let threads = if cfg!(target_arch = "wasm32") {
            1
        } else {
            std::thread::available_parallelism().map_or(1, |n| n.get()).min(inputs.len())
        };
        let mut out: Vec<Encoding> = if threads <= 1 {
            inputs
                .into_iter()
                .map(|i| self.encode(i, add_special_tokens))
                .collect::<Result<_>>()?
        } else {
            let mut slots: Vec<Option<EncodeInput<'s>>> = inputs.into_iter().map(Some).collect();
            let chunk = slots.len().div_ceil(threads);
            let parts: Vec<Result<Vec<Encoding>>> = std::thread::scope(|sc| {
                let handles: Vec<_> = slots
                    .chunks_mut(chunk)
                    .map(|c| {
                        sc.spawn(move || {
                            c.iter_mut()
                                .map(|i| self.encode(i.take().unwrap(), add_special_tokens))
                                .collect::<Result<Vec<_>>>()
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().expect("tokenizer thread panicked")).collect()
            });
            let mut out = Vec::new();
            for p in parts {
                out.extend(p?);
            }
            out
        };
        if let Some(p) = &self.padding {
            pad_encodings(&mut out, p);
            for e in &out {
                self.check_limit(&e.ids)?;
            }
        }
        Ok(out)
    }

    /// Decodes ids to text; `skip_special_tokens` drops the special added tokens.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let tokens = ids
            .iter()
            .filter_map(|&id| self.token_str(id))
            .filter(|t| !skip_special_tokens || !self.special.contains(*t));
        if matches!(self.decoder, Some(Decoder::ByteLevel)) {
            return Ok(decode::byte_level(tokens));
        }
        let tokens: Vec<String> = tokens.map(str::to_string).collect();
        Ok(match &self.decoder {
            Some(d) => d.decode(tokens),
            None => tokens.join(" "),
        })
    }
}

impl Tokenizer {
    /// Decodes several id sequences.
    pub fn decode_batch(&self, sentences: &[&[u32]], skip_special_tokens: bool) -> Result<Vec<String>> {
        sentences.iter().map(|ids| self.decode(ids, skip_special_tokens)).collect()
    }

    /// A streaming decoder: feed ids one by one, get the text they complete.
    pub fn decode_stream(&self, skip_special_tokens: bool) -> DecodeStream<'_> {
        DecodeStream {
            tokenizer: self,
            skip_special_tokens,
            ids: Vec::new(),
            prefix: String::new(),
            prefix_index: 0,
        }
    }
}

/// Incremental decoding (see [`Tokenizer::decode_stream`]): each [`step`](Self::step) returns
/// the new text the id completes, or None while it is pending (an incomplete UTF-8 sequence,
/// a token that only changes how the previous ones decode).
pub struct DecodeStream<'t> {
    tokenizer: &'t Tokenizer,
    skip_special_tokens: bool,
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
}

impl DecodeStream<'_> {
    pub fn step(&mut self, id: u32) -> Result<Option<String>> {
        let t = self.tokenizer;
        let skip = self.skip_special_tokens;
        if self.prefix.is_empty() && !self.ids.is_empty() {
            let p = t.decode(&self.ids, skip)?;
            if !p.ends_with('\u{fffd}') {
                self.prefix = p;
                self.prefix_index = self.ids.len();
            }
        }
        self.ids.push(id);
        let s = t.decode(&self.ids, skip)?;
        if s.len() > self.prefix.len() && !s.ends_with('\u{fffd}') {
            if !s.starts_with(&self.prefix) {
                bail!(
                    "decode stream: token {id} changed the text already returned ({:?} is not a prefix of {s:?})",
                    self.prefix
                );
            }
            let new = s[self.prefix.len()..].to_string();
            let new_index = self.ids.len() - self.prefix_index;
            self.ids.drain(..self.prefix_index);
            self.prefix = t.decode(&self.ids, skip)?;
            self.prefix_index = new_index;
            Ok(Some(new))
        } else {
            Ok(None)
        }
    }
}

impl std::str::FromStr for Tokenizer {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Tokenizer> {
        Tokenizer::from_bytes(s.as_bytes())
    }
}

/// Refuses ids at or past `vocab`, the rows of the embedding table of `what` (a text encoder)
/// they are to index: a damaged or mismatched tokenizer's ids give an error, not a read past
/// the table.
pub fn check_ids(ids: &[u32], vocab: usize, what: &str) -> Result<()> {
    if let Some(&bad) = ids.iter().find(|&&id| id as usize >= vocab) {
        bail!("token id {bad} is past the vocabulary of {what} ({vocab})");
    }
    Ok(())
}

/// Builds a tokenizer from a JSON value (as the GGUF and vocabulary converters produce).
pub fn from_value(v: &Value) -> Result<Tokenizer> {
    Tokenizer::from_parts(FileJson::deserialize(v).context("tokenizer.json")?, Model::from_json)
}

#[cfg(test)]
mod tests;
