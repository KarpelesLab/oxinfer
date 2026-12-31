//! Tokenization models: BPE, Unigram, WordPiece and WordLevel.

use anyhow::{Result, anyhow, bail};
use serde::Deserialize;
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use std::borrow::Cow;
use std::collections::{BinaryHeap, HashMap};
use std::fmt;

/// A model vocabulary as it appears in `tokenizer.json`: a token -> id map (BPE, WordPiece,
/// WordLevel) or a list of (token, score) (Unigram).
pub enum VocabJson {
    Map(Vec<(String, u32)>),
    List(Vec<(String, f64)>),
}

impl<'de> Deserialize<'de> for VocabJson {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = VocabJson;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a vocabulary map or list")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> std::result::Result<VocabJson, A::Error> {
                let mut v = Vec::with_capacity(m.size_hint().unwrap_or(0));
                while let Some((k, id)) = m.next_entry::<String, u32>()? {
                    v.push((k, id));
                }
                Ok(VocabJson::Map(v))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut s: A) -> std::result::Result<VocabJson, A::Error> {
                let mut v = Vec::with_capacity(s.size_hint().unwrap_or(0));
                while let Some(e) = s.next_element::<(String, f64)>()? {
                    v.push(e);
                }
                Ok(VocabJson::List(v))
            }
        }
        d.deserialize_any(V)
    }
}

/// A BPE merge: `"a b"` (legacy) or `["a", "b"]`. The spellings are
/// only needed while building the merge table. Borrow them from the JSON
/// whenever possible and keep owned text for escaped strings.
pub struct MergeJson<'a>(pub Cow<'a, str>, pub Cow<'a, str>);

fn merge_pair(s: &str) -> Option<(&str, &str)> {
    let (a, b) = s.split_once(' ')?;
    (!b.contains(' ')).then_some((a, b))
}

impl<'de: 'a, 'a> Deserialize<'de> for MergeJson<'a> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = MergeJson<'de>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a merge (\"a b\" or [\"a\", \"b\"])")
            }
            fn visit_borrowed_str<E: de::Error>(self, s: &'de str) -> std::result::Result<Self::Value, E> {
                merge_pair(s)
                    .map(|(a, b)| MergeJson(a.into(), b.into()))
                    .ok_or_else(|| E::custom(format!("bad merge {s:?}")))
            }
            fn visit_str<E: de::Error>(self, s: &str) -> std::result::Result<Self::Value, E> {
                merge_pair(s)
                    .map(|(a, b)| MergeJson(a.to_owned().into(), b.to_owned().into()))
                    .ok_or_else(|| E::custom(format!("bad merge {s:?}")))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut s: A) -> std::result::Result<Self::Value, A::Error> {
                #[derive(Deserialize)]
                struct Part<'a>(#[serde(borrow)] Cow<'a, str>);
                let Part(a) = s.next_element()?.ok_or_else(|| de::Error::custom("empty merge"))?;
                let Part(b) = s.next_element()?.ok_or_else(|| de::Error::custom("merge with one part"))?;
                Ok(MergeJson(a, b))
            }
        }
        d.deserialize_any(V)
    }
}

/// The `model` object of `tokenizer.json`.
#[derive(Deserialize)]
pub struct ModelJson<'a> {
    #[serde(rename = "type")]
    ty: Option<String>,
    vocab: Option<VocabJson>,
    #[serde(default, borrow)]
    merges: Option<Vec<MergeJson<'a>>>,
    #[serde(default)]
    unk_token: Option<String>,
    #[serde(default)]
    unk_id: Option<usize>,
    #[serde(default)]
    continuing_subword_prefix: Option<String>,
    #[serde(default)]
    end_of_word_suffix: Option<String>,
    #[serde(default)]
    fuse_unk: Option<bool>,
    #[serde(default)]
    byte_fallback: Option<bool>,
    #[serde(default)]
    ignore_merges: Option<bool>,
    /// Not a `tokenizer.json` key: a merge ranks by the id of the token it makes instead of by
    /// its place in the list (tiktoken vocabularies, see `crate::kimi::ranked_bpe`).
    #[serde(default)]
    rank_by_id: Option<bool>,
    #[serde(default)]
    max_input_chars_per_word: Option<usize>,
    #[serde(default)]
    dropout: Option<f32>,
}

#[derive(Clone)]
pub enum Model {
    Bpe(Bpe),
    Unigram(Unigram),
    WordPiece(WordPiece),
    WordLevel(WordLevel),
}

impl ModelJson<'_> {
    fn bpe_options(self) -> BpeOptions {
        BpeOptions {
            unk_token: self.unk_token,
            prefix: self.continuing_subword_prefix.filter(|p| !p.is_empty()),
            suffix: self.end_of_word_suffix.filter(|p| !p.is_empty()),
            fuse_unk: self.fuse_unk.unwrap_or(false),
            byte_fallback: self.byte_fallback.unwrap_or(false),
            ignore_merges: self.ignore_merges.unwrap_or(false),
            rank_by_id: self.rank_by_id.unwrap_or(false),
            dropout: self.dropout.filter(|&p| p > 0.0),
        }
    }
}

impl Model {
    pub fn from_json(mut m: ModelJson<'_>) -> Result<Model> {
        let ty = match m.ty.as_deref() {
            Some(t) => t.to_string(),
            None => match (&m.vocab, &m.merges) {
                (Some(VocabJson::List(_)), _) => "Unigram".into(),
                (_, Some(_)) => "BPE".into(),
                _ if m.continuing_subword_prefix.is_some() => "WordPiece".into(),
                _ => "WordLevel".into(),
            },
        };
        let vocab = m.vocab.take().ok_or_else(|| anyhow!("model without a vocabulary"))?;
        let map = |v: VocabJson| -> Result<Vec<(String, u32)>> {
            match v {
                VocabJson::Map(v) => Ok(v),
                VocabJson::List(_) => bail!("{ty} model with a list vocabulary"),
            }
        };
        if let Some(p) = m.dropout
            && !(0.0..=1.0).contains(&p)
        {
            bail!("BPE dropout {p} is not in [0, 1]");
        }
        Ok(match ty.as_str() {
            "BPE" => {
                let merges = m.merges.take().unwrap_or_default();
                Model::Bpe(Bpe::new(
                    Vocab::new(map(vocab)?),
                    merges.len(),
                    |i| {
                        let MergeJson(a, b) = &merges[i];
                        Ok((a, b))
                    },
                    m.bpe_options(),
                )?)
            }
            "Unigram" => match vocab {
                VocabJson::List(v) => Model::Unigram(Unigram::new(v, m.unk_id, m.byte_fallback.unwrap_or(false))?),
                VocabJson::Map(_) => bail!("Unigram model with a map vocabulary"),
            },
            "WordPiece" => Model::WordPiece(WordPiece {
                vocab: Vocab::new(map(vocab)?),
                unk_token: m.unk_token.unwrap_or_else(|| "[UNK]".into()),
                prefix: m.continuing_subword_prefix.unwrap_or_else(|| "##".into()),
                max_chars: m.max_input_chars_per_word.unwrap_or(100),
            }),
            "WordLevel" => Model::WordLevel(WordLevel {
                vocab: Vocab::new(map(vocab)?),
                unk_token: m.unk_token.unwrap_or_else(|| "<unk>".into()),
            }),
            t => bail!("unsupported model {t}"),
        })
    }

    /// The tables come from the checkpoint. The settings are the same as in its JSON export.
    pub(super) fn from_bpe(m: ModelJson<'_>, ids: HashMap<String, u32>, merges: super::BpeMerges<'_>) -> Result<Model> {
        let (tokens, unique) = TokenTable::new(ids.iter().map(|(s, &id)| (s.as_str(), id)));
        // GGUF and Tekken assign unique ids. A malformed tiktoken.model can
        // give two strings the same rank, leaving decoding order-dependent.
        if !unique {
            bail!("duplicate BPE token id");
        }
        let vocab = Vocab { ids, tokens };
        let opts = m.bpe_options();
        Ok(Model::Bpe(match merges {
            super::BpeMerges::Text(m) => Bpe::new(
                vocab,
                m.len(),
                |i| {
                    let s = m[i];
                    merge_pair(s).ok_or_else(|| anyhow!("bad merge {s:?}"))
                },
                opts,
            )?,
            super::BpeMerges::Pairs(m) => Bpe::new(vocab, m.len(), |i| Ok(m[i]), opts)?,
            super::BpeMerges::Ranked(ids) => {
                let merges = Merges::ranked(&vocab, ids);
                Bpe::from_table(vocab, merges, opts)
            }
            super::BpeMerges::Cows(m) => Bpe::new(vocab, m.len(), |i| Ok((&m[i].0, &m[i].1)), opts)?,
        }))
    }

    pub(super) fn cache_pieces(&self, before_byte_level: bool) -> bool {
        // For a model with whole-word lookup, a hit in this cache also
        // saves the byte conversion when we still have the raw ranges.
        matches!(self, Model::Bpe(b) if b.o.dropout.is_none() && (before_byte_level || !b.o.ignore_merges))
    }

    /// Appends the ids of `word` (one pre-tokenized piece) to `out`.
    pub fn tokenize(&self, word: &str, out: &mut Vec<u32>) -> Result<()> {
        if word.is_empty() {
            return Ok(());
        }
        match self {
            Model::Bpe(m) => m.tokenize(word, out),
            Model::Unigram(m) => m.tokenize(word, out),
            Model::WordPiece(m) => m.tokenize(word, out),
            Model::WordLevel(m) => m.tokenize(word, out),
        }
    }

    pub fn token_to_id(&self, t: &str) -> Option<u32> {
        match self {
            Model::Bpe(m) => m.vocab.id(t),
            Model::Unigram(m) => m.ids.get(t).copied(),
            Model::WordPiece(m) => m.vocab.id(t),
            Model::WordLevel(m) => m.vocab.id(t),
        }
    }

    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        match self {
            Model::Bpe(m) => m.vocab.token(id),
            Model::Unigram(m) => m.pieces.get(id as usize).map(|(t, _)| t.as_str()),
            Model::WordPiece(m) => m.vocab.token(id),
            Model::WordLevel(m) => m.vocab.token(id),
        }
    }

    pub fn vocab(&self) -> &HashMap<String, u32> {
        match self {
            Model::Bpe(m) => &m.vocab.ids,
            Model::Unigram(m) => &m.ids,
            Model::WordPiece(m) => &m.vocab.ids,
            Model::WordLevel(m) => &m.vocab.ids,
        }
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            Model::Bpe(m) => m.vocab.len(),
            Model::Unigram(m) => m.pieces.len(),
            Model::WordPiece(m) => m.vocab.len(),
            Model::WordLevel(m) => m.vocab.len(),
        }
    }
}

/// A token <-> id map.
#[derive(Clone)]
pub struct Vocab {
    ids: HashMap<String, u32>,
    tokens: TokenTable,
}

/// Reverse lookup. Most vocabularies have consecutive ids. A shared string
/// and an offset pair per id save a hash and an allocation per token. Keep
/// a sparse table for files with large gaps or more than 4 GiB of text.
#[derive(Clone)]
enum TokenTable {
    Dense { text: String, spans: Vec<(u32, u32)> },
    Sparse(HashMap<u32, String>),
}

impl TokenTable {
    fn new<'a>(entries: impl ExactSizeIterator<Item = (&'a str, u32)> + Clone) -> (Self, bool) {
        let n = entries.len();
        let (max, bytes) = entries.clone().fold((0, 0usize), |(max, bytes), (s, id)| {
            (max.max(id as usize), bytes.saturating_add(s.len()))
        });
        if max >= n.saturating_mul(2) || bytes >= u32::MAX as usize {
            let map: HashMap<_, _> = entries.map(|(s, id)| (id, s.to_owned())).collect();
            let unique = map.len() == n;
            return (Self::Sparse(map), unique);
        }
        let mut text = String::with_capacity(bytes);
        // An inverted span returns None, distinct from an empty token.
        let mut spans = vec![(1, 0); max + 1];
        let mut unique = true;
        for (s, id) in entries {
            let span = &mut spans[id as usize];
            unique &= span.0 > span.1;
            let start = text.len();
            text.push_str(s);
            *span = (start as u32, text.len() as u32);
        }
        (Self::Dense { text, spans }, unique)
    }

    fn get(&self, id: u32) -> Option<&str> {
        match self {
            Self::Dense { text, spans } => {
                let &(start, end) = spans.get(id as usize)?;
                text.get(start as usize..end as usize)
            }
            Self::Sparse(map) => map.get(&id).map(String::as_str),
        }
    }
}

impl Vocab {
    fn new(v: Vec<(String, u32)>) -> Vocab {
        let (tokens, _) = TokenTable::new(v.iter().map(|(s, id)| (s.as_str(), *id)));
        let ids = v.into_iter().collect();
        Vocab { ids, tokens }
    }

    fn id(&self, t: &str) -> Option<u32> {
        self.ids.get(t).copied()
    }

    fn token(&self, id: u32) -> Option<&str> {
        self.tokens.get(id)
    }

    fn len(&self) -> usize {
        self.ids.len()
    }
}

#[derive(Clone)]
pub struct BpeOptions {
    unk_token: Option<String>,
    prefix: Option<String>,
    suffix: Option<String>,
    fuse_unk: bool,
    byte_fallback: bool,
    ignore_merges: bool,
    /// Merges rank by the merged token's id (ties: the leftmost pair), as tiktoken merges.
    rank_by_id: bool,
    /// Merge dropout probability (BPE-dropout regularization); None or 0 is deterministic.
    dropout: Option<f32>,
}

/// A uniform f32 in [0, 1) from a per-thread xorshift generator.
fn random_f32() -> f32 {
    use std::cell::Cell;
    thread_local! {
        static STATE: Cell<u64> = Cell::new({
            let t = crate::clock::unix_time().as_nanos() as u64;
            let local = 0u8;
            (t ^ (&local as *const u8 as u64).rotate_left(32)) | 1
        });
    }
    STATE.with(|s| {
        let mut x = s.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s.set(x);
        (x >> 40) as f32 / (1u64 << 24) as f32
    })
}

// The ByteLevel alphabet ends at U+0143.
const LETTERS: usize = 324;

/// A tiktoken vocabulary implicitly contains every pair of ordinary
/// tokens whose concatenation is an ordinary token. The result's id
/// is the merge rank. Keep the initial character pairs in a small
/// table and resolve the rest through the vocabulary as needed.
#[derive(Clone)]
enum Merges {
    /// (left, right) -> (rank, merged id).
    Explicit(HashMap<(u32, u32), (u32, u32)>),
    Ranked {
        ids: std::ops::RangeInclusive<u32>,
        initial: Vec<Option<u32>>,
    },
    Sparse(std::collections::HashSet<u32>),
}

impl Merges {
    fn ranked(vocab: &Vocab, normal: Vec<u32>) -> Self {
        // Gaps and reordered ids can occur when added tokens also have
        // ordinary spellings. Avoid a fixed-size table for tiny files.
        if normal.len() < 1024 || !normal.windows(2).all(|w| w[0].checked_add(1) == Some(w[1])) {
            return Self::Sparse(normal.into_iter().collect());
        }
        let ids = normal[0]..=normal[normal.len() - 1];
        let mut initial = vec![None; LETTERS * LETTERS];
        // Two ByteLevel characters occupy at most four UTF-8 bytes.
        for (s, &id) in &vocab.ids {
            if s.len() <= 4 && ids.contains(&id) {
                let mut chars = s.chars();
                if let (Some(a), Some(b), None) = (chars.next(), chars.next(), chars.next())
                    && (a as usize) < LETTERS
                    && (b as usize) < LETTERS
                {
                    initial[a as usize * LETTERS + b as usize] = Some(id);
                }
            }
        }
        Self::Ranked { ids, initial }
    }
}

#[derive(Clone)]
pub struct Bpe {
    vocab: Vocab,
    merges: Merges,
    o: BpeOptions,
    /// `<0xXX>` byte tokens (byte fallback).
    bytes: Box<[Option<u32>; 256]>,
    /// Character ids through U+0143, the end of the ByteLevel alphabet.
    letters: Box<[Option<u32>; LETTERS]>,
}

impl Bpe {
    fn new<'a>(vocab: Vocab, count: usize, entry: impl Fn(usize) -> Result<(&'a str, &'a str)> + Sync, o: BpeOptions) -> Result<Bpe> {
        let plen = o.prefix.as_ref().map_or(0, String::len);
        let resolve = |i: usize, merged: &mut String| {
            let (a, b) = entry(i)?;
            let ia = vocab.id(a).ok_or_else(|| anyhow!("merge token {a:?} is not in the vocabulary"))?;
            let ib = vocab.id(b).ok_or_else(|| anyhow!("merge token {b:?} is not in the vocabulary"))?;
            merged.clear();
            merged.push_str(a);
            merged.push_str(b.get(plen..).unwrap_or(""));
            let im = vocab
                .id(merged)
                .ok_or_else(|| anyhow!("merged token {merged:?} is not in the vocabulary"))?;
            Ok::<_, anyhow::Error>((ia, ib, im))
        };
        let mut map = HashMap::with_capacity(count);
        let mut insert = |rank, (a, b, id)| {
            map.insert((a, b), (if o.rank_by_id { id } else { rank as u32 }, id));
        };
        // Large merge lists need three independent vocabulary lookups per
        // pair. Resolve batches on the existing workers, then commit in
        // source order so duplicate ranks and the first error are stable.
        const BATCH: usize = 8192;
        if count >= 4 * BATCH
            && let Some(pool) = crate::pool::current().filter(|p| p.threads() > 1)
        {
            use std::sync::OnceLock;
            let batches: Vec<_> = (0..count.div_ceil(BATCH)).map(|_| OnceLock::new()).collect();
            pool.run(batches.len(), &|i| {
                let mut merged = String::new();
                let start = i * BATCH;
                let rows = (start..count.min(start + BATCH))
                    .map(|rank| resolve(rank, &mut merged))
                    .collect::<Result<Vec<_>>>();
                let _ = batches[i].set(rows);
            });
            for (i, batch) in batches.into_iter().enumerate() {
                for (j, triple) in batch.into_inner().unwrap()?.into_iter().enumerate() {
                    insert(i * BATCH + j, triple);
                }
            }
        } else {
            let mut merged = String::new();
            for i in 0..count {
                insert(i, resolve(i, &mut merged)?);
            }
        }
        Ok(Self::from_table(vocab, Merges::Explicit(map), o))
    }

    fn from_table(vocab: Vocab, map: Merges, o: BpeOptions) -> Bpe {
        let mut bytes = Box::new([None; 256]);
        for (b, slot) in bytes.iter_mut().enumerate() {
            *slot = vocab.id(&format!("<0x{b:02X}>"));
        }
        let letters = Box::new(std::array::from_fn(|i| {
            vocab.id(char::from_u32(i as u32).unwrap().encode_utf8(&mut [0; 4]))
        }));
        Bpe {
            vocab,
            merges: map,
            o,
            bytes,
            letters,
        }
    }

    /// Short deterministic pieces can merge in a small array. Return to
    /// the general algorithm for unknown characters or longer pieces.
    fn short(&self, word: &str, out: &mut Vec<u32>) -> bool {
        const N: usize = 12;
        if word.is_empty() || self.o.prefix.is_some() || self.o.suffix.is_some() || self.o.dropout.is_some() {
            return false;
        }
        let map = match &self.merges {
            Merges::Explicit(map) => map,
            Merges::Ranked { ids, initial } => return self.short_ranked(word, out, ids, initial),
            Merges::Sparse(_) => return false,
        };
        if word.len() > N {
            return false;
        }
        let mut symbols = [0; N];
        let mut len = 0;
        for c in word.chars() {
            let Some(&Some(id)) = self.letters.get(c as usize) else {
                return false;
            };
            symbols[len] = id;
            len += 1;
        }
        let mut pairs = [None; N - 1];
        let lookup = |a, b| map.get(&(a, b)).copied();
        for i in 0..len - 1 {
            pairs[i] = lookup(symbols[i], symbols[i + 1]);
        }
        while len > 1 {
            let best = pairs[..len - 1]
                .iter()
                .enumerate()
                .filter_map(|(i, p)| p.map(|(rank, id)| (rank, i, id)))
                .min();
            let Some((_, i, id)) = best else { break };
            symbols[i] = id;
            symbols.copy_within(i + 2..len, i + 1);
            pairs.copy_within(i + 1..len - 1, i);
            len -= 1;
            if i > 0 {
                pairs[i - 1] = lookup(symbols[i - 1], id);
            }
            if i + 1 < len {
                pairs[i] = lookup(id, symbols[i + 1]);
            }
        }
        out.extend_from_slice(&symbols[..len]);
        true
    }

    /// Each merged token is a slice of the original word. Use its byte
    /// offsets to look up the next candidate without copying the text.
    fn short_ranked(&self, word: &str, out: &mut Vec<u32>, ids: &std::ops::RangeInclusive<u32>, initial: &[Option<u32>]) -> bool {
        const N: usize = 36;
        if word.len() > N {
            return false;
        }
        let mut symbols = [0u32; N];
        let mut offsets = [0u8; N + 1];
        let mut pairs = [None; N - 1];
        let mut prev = 0usize;
        let mut len = 0usize;
        for (pos, c) in word.char_indices() {
            let Some(&Some(id)) = self.letters.get(c as usize) else {
                return false;
            };
            if !ids.contains(&id) {
                return false;
            }
            if len > 0 {
                pairs[len - 1] = initial[prev * LETTERS + c as usize];
            }
            offsets[len] = pos as u8;
            symbols[len] = id;
            len += 1;
            prev = c as usize;
        }
        offsets[len] = word.len() as u8;
        let lookup = |a: u8, b: u8| self.vocab.id(&word[a as usize..b as usize]).filter(|id| ids.contains(id));
        while len > 1 {
            let best = pairs[..len - 1].iter().enumerate().filter_map(|(i, p)| p.map(|id| (id, i))).min();
            let Some((id, i)) = best else {
                break;
            };
            symbols[i] = id;
            symbols.copy_within(i + 2..len, i + 1);
            offsets.copy_within(i + 2..=len, i + 1);
            pairs.copy_within(i + 1..len - 1, i);
            len -= 1;
            if i > 0 {
                pairs[i - 1] = lookup(offsets[i - 1], offsets[i + 1]);
            }
            if i + 1 < len {
                pairs[i] = lookup(offsets[i], offsets[i + 2]);
            }
        }
        out.extend_from_slice(&symbols[..len]);
        true
    }

    fn tokenize(&self, word: &str, out: &mut Vec<u32>) -> Result<()> {
        // (With dropout the reference skips the whole-word lookup.)
        if self.o.ignore_merges
            && self.o.dropout.is_none()
            && let Some(id) = self.vocab.id(word)
        {
            out.push(id);
            return Ok(());
        }
        if self.short(word, out) {
            return Ok(());
        }
        // Initial symbols: one per char (prefixed / suffixed as configured), byte fallback or
        // unknown tokens for the rest.
        let mut syms: Vec<u32> = Vec::with_capacity(word.len());
        let mut unk: Option<u32> = None;
        let unk_id = || -> Result<u32> {
            let t = self.o.unk_token.as_deref().unwrap_or_default();
            self.vocab
                .id(t)
                .ok_or_else(|| anyhow!("unknown token {t:?} is not in the vocabulary"))
        };
        let mut buf = String::new();
        let mut it = word.char_indices().peekable();
        while let Some((i, c)) = it.next() {
            let is_last = it.peek().is_none();
            let s = &word[i..i + c.len_utf8()];
            let key: &str = if (i > 0 && self.o.prefix.is_some()) || (is_last && self.o.suffix.is_some()) {
                buf.clear();
                if i > 0
                    && let Some(p) = &self.o.prefix
                {
                    buf.push_str(p);
                }
                buf.push_str(s);
                if is_last && let Some(sf) = &self.o.suffix {
                    buf.push_str(sf);
                }
                &buf
            } else {
                s
            };
            if let Some(id) = self.vocab.id(key) {
                if let Some(u) = unk.take() {
                    syms.push(u);
                }
                syms.push(id);
                continue;
            }
            if self.o.byte_fallback {
                let ids: Option<Vec<u32>> = key.bytes().map(|b| self.bytes[b as usize]).collect();
                if let Some(ids) = ids {
                    // The reference implementation leaves a pending unknown token in place here.
                    syms.extend(ids);
                    continue;
                }
            }
            if self.o.unk_token.is_some() {
                match (unk, self.o.fuse_unk) {
                    (Some(_), true) => {}
                    (Some(u), false) => {
                        syms.push(u);
                        unk = Some(unk_id()?);
                    }
                    (None, _) => unk = Some(unk_id()?),
                }
            }
        }
        if let Some(u) = unk {
            syms.push(u);
        }
        self.merge(&mut syms);
        out.extend_from_slice(&syms);
        Ok(())
    }

    /// Applies merges by rank (lowest first, leftmost on ties) until none applies; with
    /// dropout, each candidate merge is skipped with that probability (skipped candidates come
    /// back once a merge is done).
    fn merge(&self, syms: &mut Vec<u32>) {
        if let Merges::Explicit(map) = &self.merges {
            return self.merge_with(syms, |a, b| map.get(&(a, b)).copied());
        }
        let normal = |id| match &self.merges {
            Merges::Ranked { ids, .. } => ids.contains(&id),
            Merges::Sparse(ids) => ids.contains(&id),
            Merges::Explicit(_) => false,
        };
        // Long pieces, or some characters fell back or were dropped.
        // Assemble only the current pair and reuse the scratch space.
        let mut key = String::new();
        self.merge_with(syms, |a, b| {
            if !normal(a) || !normal(b) {
                return None;
            }
            key.clear();
            key.push_str(self.vocab.token(a)?);
            key.push_str(self.vocab.token(b)?);
            let id = self.vocab.id(&key)?;
            normal(id).then_some((id, id))
        })
    }

    fn merge_with(&self, syms: &mut Vec<u32>, mut lookup: impl FnMut(u32, u32) -> Option<(u32, u32)>) {
        let n = syms.len();
        if n < 2 {
            return;
        }
        let mut prev: Vec<isize> = (0..n as isize).map(|i| i - 1).collect();
        let mut next: Vec<isize> = (0..n as isize).map(|i| if i + 1 < n as isize { i + 1 } else { -1 }).collect();
        let mut alive = vec![true; n];
        let mut heap: BinaryHeap<std::cmp::Reverse<(u32, usize, u32)>> = BinaryHeap::new();

        for i in 0..n - 1 {
            if let Some((rank, id)) = lookup(syms[i], syms[i + 1]) {
                heap.push(std::cmp::Reverse((rank, i, id)));
            }
        }
        let mut skipped = Vec::new();
        while let Some(top) = heap.pop() {
            if let Some(p) = self.o.dropout {
                if random_f32() < p {
                    skipped.push(top);
                    continue;
                }
                heap.extend(skipped.drain(..));
            }
            let std::cmp::Reverse((rank, pos, new_id)) = top;
            if !alive[pos] || next[pos] < 0 {
                continue;
            }
            let right = next[pos] as usize;
            match lookup(syms[pos], syms[right]) {
                Some((r, id)) if id == new_id && r == rank => {}
                _ => continue,
            }
            syms[pos] = new_id;
            alive[right] = false;
            next[pos] = next[right];
            if next[right] >= 0 {
                prev[next[right] as usize] = pos as isize;
            }
            if prev[pos] >= 0 {
                let p = prev[pos] as usize;
                if let Some((r, id)) = lookup(syms[p], syms[pos]) {
                    heap.push(std::cmp::Reverse((r, p, id)));
                }
            }
            if next[pos] >= 0 {
                let q = next[pos] as usize;
                if let Some((r, id)) = lookup(syms[pos], syms[q]) {
                    heap.push(std::cmp::Reverse((r, pos, id)));
                }
            }
        }
        let mut k = 0;
        for i in 0..n {
            if alive[i] {
                syms[k] = syms[i];
                k += 1;
            }
        }
        syms.truncate(k);
    }
}

#[derive(Clone)]
pub struct WordPiece {
    vocab: Vocab,
    unk_token: String,
    prefix: String,
    max_chars: usize,
}

impl WordPiece {
    fn tokenize(&self, word: &str, out: &mut Vec<u32>) -> Result<()> {
        let unk = || {
            self.vocab
                .id(&self.unk_token)
                .ok_or_else(|| anyhow!("unknown token {:?} is not in the vocabulary", self.unk_token))
        };
        if word.chars().count() > self.max_chars {
            out.push(unk()?);
            return Ok(());
        }
        let mut subs = Vec::new();
        let mut start = 0;
        let mut buf = String::new();
        while start < word.len() {
            let mut end = word.len();
            let mut found = None;
            while start < end {
                let sub = &word[start..end];
                let key = if start > 0 {
                    buf.clear();
                    buf.push_str(&self.prefix);
                    buf.push_str(sub);
                    buf.as_str()
                } else {
                    sub
                };
                if let Some(id) = self.vocab.id(key) {
                    found = Some(id);
                    break;
                }
                end -= sub.chars().next_back().map_or(1, char::len_utf8);
            }
            match found {
                Some(id) => subs.push(id),
                None => {
                    out.push(unk()?);
                    return Ok(());
                }
            }
            start = end;
        }
        out.extend(subs);
        Ok(())
    }
}

#[derive(Clone)]
pub struct WordLevel {
    vocab: Vocab,
    unk_token: String,
}

impl WordLevel {
    fn tokenize(&self, word: &str, out: &mut Vec<u32>) -> Result<()> {
        match self.vocab.id(word).or_else(|| self.vocab.id(&self.unk_token)) {
            Some(id) => {
                out.push(id);
                Ok(())
            }
            None => bail!("unknown token {:?} is not in the vocabulary", self.unk_token),
        }
    }
}

#[derive(Clone)]
pub struct Unigram {
    pieces: Vec<(String, f64)>,
    ids: HashMap<String, u32>,
    /// Distinct pieces sorted by bytes, with the id the piece maps to (the last duplicate).
    sorted: Vec<u32>,
    /// The range of `sorted` whose pieces start with each byte.
    first: Box<[(u32, u32); 256]>,
    unk_id: Option<usize>,
    byte_fallback: bool,
    min_score: f64,
}

const UNK_PENALTY: f64 = 10.0;

impl Unigram {
    fn new(pieces: Vec<(String, f64)>, unk_id: Option<usize>, byte_fallback: bool) -> Result<Unigram> {
        if let Some(u) = unk_id
            && u >= pieces.len()
        {
            bail!("Unigram unk_id {u} is out of the vocabulary");
        }
        let mut ids = HashMap::with_capacity(pieces.len());
        let mut min_score = f64::INFINITY;
        for (i, (t, s)) in pieces.iter().enumerate() {
            ids.insert(t.clone(), i as u32);
            min_score = min_score.min(*s);
        }
        let mut sorted: Vec<u32> = ids.values().copied().collect();
        sorted.sort_unstable_by(|&a, &b| pieces[a as usize].0.as_bytes().cmp(pieces[b as usize].0.as_bytes()));
        let mut first = Box::new([(0u32, 0u32); 256]);
        for (i, &id) in sorted.iter().enumerate() {
            if let Some(&b) = pieces[id as usize].0.as_bytes().first() {
                let r = &mut first[b as usize];
                if r.1 == 0 {
                    r.0 = i as u32;
                }
                r.1 = i as u32 + 1;
            }
        }
        Ok(Unigram {
            pieces,
            ids,
            sorted,
            first,
            unk_id,
            byte_fallback,
            min_score,
        })
    }

    fn key(&self, i: usize) -> &[u8] {
        self.pieces[self.sorted[i] as usize].0.as_bytes()
    }

    /// Calls `f(len, id)` for every vocabulary piece that is a prefix of `s`, shortest first.
    fn prefixes(&self, s: &[u8], mut f: impl FnMut(usize, u32)) {
        let Some(&c0) = s.first() else { return };
        let (lo0, hi0) = self.first[c0 as usize];
        if lo0 == hi0 {
            return;
        }
        let (mut lo, mut hi) = (lo0 as usize, hi0 as usize);
        if self.key(lo).len() == 1 {
            f(1, self.sorted[lo]);
        }
        for (d, &c) in s.iter().enumerate().skip(1) {
            // Keys in [lo, hi) share the prefix s[..d]; a key of length d sorts first.
            let start = lo
                + self.sorted[lo..hi].partition_point(|&id| {
                    let k = self.pieces[id as usize].0.as_bytes();
                    k.len() <= d || k[d] < c
                });
            let end = start + self.sorted[start..hi].partition_point(|&id| self.pieces[id as usize].0.as_bytes()[d] <= c);
            if start == end {
                return;
            }
            lo = start;
            hi = end;
            if self.key(lo).len() == d + 1 {
                f(d + 1, self.sorted[lo]);
            }
        }
    }

    fn tokenize(&self, s: &str, out: &mut Vec<u32>) -> Result<()> {
        #[derive(Clone, Copy)]
        struct Node {
            id: usize,
            score: f64,
            start: Option<usize>,
        }
        let n = s.len();
        let unk_score = self.min_score - UNK_PENALTY;
        let mut best = vec![
            Node {
                id: 0,
                score: 0.0,
                start: None
            };
            n + 1
        ];
        let b = s.as_bytes();
        let mut at = 0;
        while at < n {
            let base = best[at].score;
            let mblen = s[at..].chars().next().map_or(1, char::len_utf8);
            let mut single = false;
            self.prefixes(&b[at..], |len, id| {
                let t = &mut best[at + len];
                let cand = self.pieces[id as usize].1 + base;
                if t.start.is_none() || cand > t.score {
                    *t = Node {
                        id: id as usize,
                        score: cand,
                        start: Some(at),
                    };
                }
                if len == mblen {
                    single = true;
                }
            });
            if !single {
                let t = &mut best[at + mblen];
                let cand = unk_score + base;
                if t.start.is_none() || cand > t.score {
                    let unk = self.unk_id.ok_or_else(|| anyhow!("Unigram model without an unknown token"))?;
                    *t = Node {
                        id: unk,
                        score: cand,
                        start: Some(at),
                    };
                }
            }
            at += mblen;
        }
        // Back-track, fusing consecutive unknown pieces.
        let mut pieces: Vec<(usize, usize)> = Vec::new();
        let mut end = n;
        let mut unk_end: Option<usize> = None;
        while end > 0 {
            let node = best[end];
            let start = node.start.unwrap();
            if Some(node.id) == self.unk_id {
                unk_end.get_or_insert(end);
            } else {
                if let Some(ue) = unk_end.take() {
                    pieces.push((end, ue));
                }
                pieces.push((start, end));
            }
            end = start;
        }
        if let Some(ue) = unk_end {
            pieces.push((0, ue));
        }
        for &(a, e) in pieces.iter().rev() {
            let t = &s[a..e];
            if let Some(&id) = self.ids.get(t) {
                out.push(id);
                continue;
            }
            if self.byte_fallback {
                let ids: Option<Vec<u32>> = t.bytes().map(|b| self.ids.get(&format!("<0x{b:02X}>")).copied()).collect();
                if let Some(ids) = ids {
                    out.extend(ids);
                    continue;
                }
            }
            out.push(self.unk_id.ok_or_else(|| anyhow!("Unigram model without an unknown token"))? as u32);
        }
        Ok(())
    }
}
