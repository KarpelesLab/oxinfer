//! Session snapshots: a model's decoding state (KV caches, Gated DeltaNet recurrent states,
//! positions, speculative decoders' caches) and the tokens it holds, written to a file and read
//! back bit for bit, so that a conversation (or a shared prompt prefix) restored later continues
//! exactly as if it had been recomputed ([`crate::engine::Engine::save_session`]); and
//! [`PromptCache`], a size-capped least-recently-used directory of such snapshots keyed by model
//! and token prefix, which [`crate::engine::Engine::chat`] restores from when a prompt starts with
//! a stored prefix.
//!
//! File layout (little-endian): the magic `OXISNAP1`, the sections' raw data one after the
//! other, a JSON footer (format version, the model fingerprint, the token count, metadata, and
//! each section's name, element type, offset and element count), the footer's length (u64), a
//! checksum of everything before it (u64) and the magic again. Readers take the sections in file
//! order and check every length against what the model expects before allocating, and the
//! checksum before the state is used.
//!
//! The cache directory is private: created with mode 0700 (an existing one is set to 0700, which
//! fails unless it is ours), files are written 0600 under a temporary name and renamed into
//! place, and symbolic links are not followed. The default directory is `prompt-cache` beside
//! the download cache ([`default_dir`]); on Linux a directory on a tmpfs gives memory-speed
//! restores.

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const MAGIC: &[u8; 8] = b"OXISNAP1";
const VERSION: u64 = 1;
/// Snapshot files in a cache directory end with this.
pub const EXT: &str = "oxsnap";
/// Largest footer accepted, including optional prefix indexes and chat messages.
const MAX_FOOTER: u64 = 16 << 20;

/// Optional checkpoints of the running checksum, keyed by section number.
/// The interval is part of the footer field name. Older readers ignore it.
const PAGE: usize = 256 << 10;
const INDEX: &str = "prefix_256k";

/// A checksum over 8-byte words in four independent lanes (fast enough not to slow a read from
/// memory; it detects torn or corrupted files, it is not a cryptographic hash).
#[derive(Clone)]
struct Checksum {
    lanes: [u64; 4],
    // Bytes at the end of the input that do not fill a block (len % 32).
    tail: [u8; 32],
    len: u64,
}

impl Checksum {
    fn new() -> Self {
        Self {
            lanes: [
                0x9e37_79b9_7f4a_7c15,
                0xc2b2_ae3d_27d4_eb4f,
                0x1656_67b1_9e37_79f9,
                0x85eb_ca77_c2b2_ae63,
            ],
            tail: [0; 32],
            len: 0,
        }
    }

    #[inline(always)]
    fn mix(l: u64, w: u64) -> u64 {
        (l ^ w).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29)
    }

    fn update(&mut self, mut b: &[u8]) {
        let filled = self.len as usize % 32;
        self.len += b.len() as u64;
        if filled > 0 {
            let take = (32 - filled).min(b.len());
            self.tail[filled..filled + take].copy_from_slice(&b[..take]);
            if filled + take < 32 {
                return;
            }
            let block = self.tail;
            self.block(&block);
            b = &b[take..];
        }
        let (chunks, rest) = b.as_chunks::<32>();
        for c in chunks {
            self.block(c);
        }
        self.tail[..rest.len()].copy_from_slice(rest);
    }

    #[inline(always)]
    fn block(&mut self, c: &[u8]) {
        for (i, l) in self.lanes.iter_mut().enumerate() {
            let w = u64::from_le_bytes(c[i * 8..i * 8 + 8].try_into().unwrap());
            *l = Self::mix(*l, w);
        }
    }

    fn finish(&self) -> u64 {
        let mut h = self.len.wrapping_mul(0xff51_afd7_ed55_8ccd);
        for &l in &self.lanes {
            h = Self::mix(h, l);
        }
        for c in self.tail[..self.len as usize % 32].chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            h = Self::mix(h, u64::from_le_bytes(w));
        }
        h ^ (h >> 31)
    }
}

/// A fast 64-bit hash of `bytes` (the snapshots' checksum; not cryptographic): what tells
/// attachments' soft tokens apart ([`MediaMarks`]).
pub fn hash_fast(bytes: &[u8]) -> u64 {
    let mut c = Checksum::new();
    c.update(bytes);
    c.finish()
}

/// The checksum of two consecutive slices, without copying them into one buffer.
pub(crate) fn hash_pair(first: &[u8], second: &[u8]) -> u64 {
    let mut c = Checksum::new();
    c.update(first);
    c.update(second);
    c.finish()
}

/// The soft tokens a cache holds, or a prompt feeds: `(position, identity)` of each, in position
/// order. The identity is a hash of the attachment's embeddings and the row's index in them
/// ([`crate::mm::soft_token_marks`]), so that a cache whose tokens match a prompt's is only
/// reused as far as the attachments in it are the same ones ([`media_agree`]): placeholder tokens
/// alone are the same for every image.
pub type MediaMarks = Vec<(usize, u64)>;

/// Where the prompt passes behind a snapshot's first entries ended, from its footer's `passes`
/// (ascending positions up to its `n` tokens; empty when the footer has none or they are not
/// that): the engine keeps a snapshot's entries only up to a place its prompt is cut at too
/// ([`crate::engine::EngineOptions::prompt_reuse_exact`]).
pub fn passes_from_meta(meta: &Value, n: usize) -> Vec<usize> {
    let Some(a) = meta["passes"].as_array() else { return Vec::new() };
    let v: Vec<usize> = a.iter().filter_map(|p| p.as_u64().map(|p| p as usize)).collect();
    // (`[0]` alone: a prompt read whole, without a cut.)
    let ok = v.len() == a.len()
        && v.windows(2).all(|w| w[0] < w[1])
        && v.first().is_none_or(|&p| p > 0 || v.len() == 1)
        && v.last().is_none_or(|&p| p <= n);
    if ok { v } else { Vec::new() }
}

/// The footer's `pass_keys` for the keys of some of a snapshot's pass ends (`(end, key)`,
/// see `Engine::pass_keys`): pairs of the end and the key in hexadecimal (a JSON number does
/// not hold 64 bits).
pub fn pass_keys_meta(keys: &[(usize, u64)]) -> Value {
    Value::Array(keys.iter().map(|&(p, k)| serde_json::json!([p, format!("{k:016x}")])).collect())
}

/// The keys of a snapshot's pass ends from its footer's `pass_keys` ([`pass_keys_meta`]):
/// those of ends among `passes`; none in older snapshots.
pub fn pass_keys_from_meta(meta: &Value, passes: &[usize]) -> Vec<(usize, u64)> {
    let Some(a) = meta["pass_keys"].as_array() else { return Vec::new() };
    a.iter()
        .filter_map(|e| {
            let p = e[0].as_u64()? as usize;
            let k = u64::from_str_radix(e[1].as_str()?, 16).ok()?;
            (k != 0 && passes.binary_search(&p).is_ok()).then_some((p, k))
        })
        .collect()
}

/// How much of the first `n` positions two token sequences that are equal there (a cache's and
/// a prompt's) share once their soft tokens are compared too: `n`, or the first position where
/// one has a soft token the other has not, or another one.
pub fn media_agree(a: &[(usize, u64)], b: &[(usize, u64)], n: usize) -> usize {
    let (mut i, mut j) = (0, 0);
    loop {
        let pa = a.get(i).map_or(usize::MAX, |m| m.0);
        let pb = b.get(j).map_or(usize::MAX, |m| m.0);
        let p = pa.min(pb);
        if p >= n {
            return n;
        }
        if pa != pb || a[i].1 != b[j].1 {
            return p;
        }
        i += 1;
        j += 1;
    }
}

/// `media` as a snapshot footer's `media` value: `[position, identity]` pairs (the identity as a
/// hexadecimal string: JSON readers may not keep 64-bit integers exact).
pub fn media_meta(media: &[(usize, u64)]) -> Value {
    Value::Array(media.iter().map(|&(p, h)| json!([p, format!("{h:016x}")])).collect())
}

/// The soft tokens a snapshot footer lists ([`media_meta`]; none when it has no `media`).
pub fn media_from_meta(meta: &Value) -> MediaMarks {
    meta["media"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|m| Some((m[0].as_u64()? as usize, u64::from_str_radix(m[1].as_str()?, 16).ok()?)))
                .collect()
        })
        .unwrap_or_default()
}

/// A stable 64-bit FNV-1a hash (model fingerprints, token lists, file names).
pub fn hash64(parts: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for p in parts {
        for &b in *p {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The length of the common token prefix. Call [`media_agree`] as well
/// before reusing entries that may contain image or audio placeholders.
pub fn common_tokens(a: &[u32], b: &[u32]) -> usize {
    common_prefix(a, b)
}

/// Slice equality lets the platform compare entire blocks at a time.
/// Locate the exact first difference only in the mismatching block
/// or the short tail. Also used for partial messages in the pool.
pub(crate) fn common_prefix<T: Eq>(a: &[T], b: &[T]) -> usize {
    const BLOCK: usize = 64;
    let mut n = 0;
    for (left, right) in a.as_chunks::<BLOCK>().0.iter().zip(b.as_chunks::<BLOCK>().0) {
        if left != right {
            break;
        }
        n += BLOCK;
    }
    n + a[n..].iter().zip(&b[n..]).take_while(|(l, r)| l == r).count()
}

/// Element types of sections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    F32,
    U32,
    U64,
    U16,
    I8,
}

impl Kind {
    fn size(self) -> u64 {
        match self {
            Kind::F32 | Kind::U32 => 4,
            Kind::U64 => 8,
            Kind::U16 => 2,
            Kind::I8 => 1,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Kind::F32 => "f32",
            Kind::U32 => "u32",
            Kind::U64 => "u64",
            Kind::U16 => "u16",
            Kind::I8 => "i8",
        }
    }
    fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "f32" => Kind::F32,
            "u32" => Kind::U32,
            "u64" => Kind::U64,
            "u16" => Kind::U16,
            "i8" => Kind::I8,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug)]
struct Section {
    name: String,
    kind: Kind,
    offset: u64,
    count: u64,
}

/// The bytes of a slice of plain numbers, as stored (little-endian).
fn as_bytes<T: Copy>(v: &[T]) -> std::borrow::Cow<'_, [u8]> {
    let n = std::mem::size_of_val(v);
    // SAFETY: f32 / u32 / u64 have no padding and every bit pattern is a valid byte.
    let raw = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, n) };
    if cfg!(target_endian = "little") {
        std::borrow::Cow::Borrowed(raw)
    } else {
        let s = std::mem::size_of::<T>();
        std::borrow::Cow::Owned(raw.chunks(s).flat_map(|c| c.iter().rev().copied()).collect())
    }
}

/// Hash the loaded LoRA factors in their stable little-endian representation.
pub(crate) fn hash_f32(v: &[f32]) -> u64 {
    hash_fast(&as_bytes(v))
}

/// Writes a snapshot file section by section.
pub struct SnapWriter<W: Write> {
    w: W,
    off: u64,
    /// The sizing pass for a shared in-memory state counts section
    /// bytes and constructs the footer without reading the arrays.
    sizing: bool,
    sum: Checksum,
    sections: Vec<Section>,
    /// For each large section, the checksum after each full page
    /// and the four lanes after the entire section. The ordinary file
    /// checksum covers this table along with the rest of the footer.
    index: Option<std::collections::BTreeMap<usize, Vec<u64>>>,
    /// KV caches written by [`write_kv`]: half ones, f32 ones, q8 ones (the footer's `kv`).
    kv: (usize, usize, usize),
}

impl SnapWriter<std::io::Sink> {
    /// Size an unindexed snapshot before reserving shared memory.
    pub(crate) fn measure() -> Result<Self> {
        let mut w = Self::new(std::io::sink())?;
        w.sizing = true;
        Ok(w)
    }
}

impl<W: Write> SnapWriter<W> {
    pub fn new(mut w: W) -> Result<Self> {
        w.write_all(MAGIC)?;
        let mut sum = Checksum::new();
        sum.update(MAGIC);
        Ok(Self {
            w,
            off: MAGIC.len() as u64,
            sum,
            sections: Vec::new(),
            kv: (0, 0, 0),
            sizing: false,
            index: None,
        })
    }

    /// Permit prompt-cache readers to seek over unused KV rows.
    pub(crate) fn index_prefixes(&mut self) {
        self.index = Some(Default::default());
    }

    fn put<T: Copy>(&mut self, name: &str, kind: Kind, v: &[T]) -> Result<()> {
        if self.sections.iter().any(|s| s.name == name) {
            bail!("snapshot: section {name} written twice");
        }
        if !self.sizing {
            let b = as_bytes(v);
            if let Some(index) = &mut self.index
                && b.len() > PAGE
                && matches!(kind, Kind::F32 | Kind::U16 | Kind::I8)
            {
                let mut marks = Vec::with_capacity(b.len() / PAGE + 4);
                let (pages, tail) = b.as_chunks::<PAGE>();
                for page in pages {
                    self.sum.update(page);
                    marks.push(self.sum.finish());
                }
                self.sum.update(tail);
                marks.extend(self.sum.lanes);
                index.insert(self.sections.len(), marks);
            } else {
                self.sum.update(&b);
            }
            self.w.write_all(&b)?;
        }
        self.sections.push(Section {
            name: name.to_string(),
            kind,
            offset: self.off,
            count: v.len() as u64,
        });
        self.off += std::mem::size_of_val(v) as u64;
        Ok(())
    }

    pub fn f32s(&mut self, name: &str, v: &[f32]) -> Result<()> {
        self.put(name, Kind::F32, v)
    }
    pub fn u32s(&mut self, name: &str, v: &[u32]) -> Result<()> {
        self.put(name, Kind::U32, v)
    }
    pub fn u64s(&mut self, name: &str, v: &[u64]) -> Result<()> {
        self.put(name, Kind::U64, v)
    }
    pub fn u16s(&mut self, name: &str, v: &[u16]) -> Result<()> {
        self.put(name, Kind::U16, v)
    }
    pub fn i8s(&mut self, name: &str, v: &[i8]) -> Result<()> {
        self.put(name, Kind::I8, v)
    }
    /// An attention cache kept as plain f32 rows rather than a [`crate::model::LayerCache`]
    /// (GLM's latent caches): written as [`Self::f32s`] and counted in the footer's `kv` as an
    /// f32 cache.
    pub(crate) fn kv_f32s(&mut self, name: &str, v: &[f32]) -> Result<()> {
        self.kv.1 += 1;
        self.f32s(name, v)
    }

    /// Writes the footer with `meta` (an object; the section table is added) and returns the
    /// writer and the file size.
    pub fn finish(mut self, mut meta: Value) -> Result<(W, u64)> {
        let secs: Vec<Value> = self
            .sections
            .iter()
            .map(|s| json!([s.name, s.kind.name(), s.offset, s.count]))
            .collect();
        meta["sections"] = Value::Array(secs);
        meta["version"] = json!(VERSION);
        // The precision of the KV caches' rows ([`write_kv`]; each cache's sections name theirs).
        if let Some(kv) = kv_precision(self.kv) {
            meta["kv"] = json!(kv);
        }
        if let Some(index) = self.index.filter(|i| !i.is_empty()) {
            meta[INDEX] = json!(index);
        }
        let mut footer = serde_json::to_vec(&meta)?;
        if footer.len() as u64 > MAX_FOOTER {
            if let Some(obj) = meta.as_object_mut() {
                obj.remove(INDEX);
            }
            footer = serde_json::to_vec(&meta)?;
            if footer.len() as u64 > MAX_FOOTER {
                bail!("snapshot: footer too large");
            }
        }
        self.sum.update(&footer);
        let len = footer.len() as u64;
        self.sum.update(&len.to_le_bytes());
        let sum = self.sum.finish();
        self.w.write_all(&footer)?;
        self.w.write_all(&len.to_le_bytes())?;
        self.w.write_all(&sum.to_le_bytes())?;
        self.w.write_all(MAGIC)?;
        self.w.flush()?;
        Ok((self.w, self.off + len + 24))
    }
}

/// Where a snapshot is read from: a file, or bytes in memory.
trait Source: Read + Seek + Send {}
impl<T: Read + Seek + Send> Source for T {}

/// Reads a snapshot file: its footer first, then the sections in file order.
pub struct SnapReader {
    f: Box<dyn Source>,
    meta: Value,
    sections: Vec<Section>,
    next: usize,
    sum: Checksum,
    footer: Vec<u8>,
    expect: u64,
    data_end: u64,
    /// Only the prompt cache sets this, for sessions it can truncate.
    keep: Option<usize>,
    scratch: Vec<u8>,
    /// KV caches [`read_kv`] widened (half rows into an f32 cache).
    widened: usize,
}

impl SnapReader {
    /// Opens a snapshot and reads its footer (the sections are read on demand).
    pub fn open(path: &Path) -> Result<Self> {
        let md = std::fs::symlink_metadata(path).with_context(|| format!("snapshot {}", path.display()))?;
        if !md.file_type().is_file() {
            bail!("snapshot {}: not a regular file", path.display());
        }
        let f = File::open(path).with_context(|| format!("snapshot {}", path.display()))?;
        let size = f.metadata()?.len();
        Self::from_source(Box::new(f), size, &path.display().to_string())
    }

    /// A snapshot held in memory ([`SnapWriter`] over a vector), read as [`SnapReader::open`]
    /// reads a file.
    pub fn from_bytes(bytes: std::sync::Arc<[u8]>) -> Result<Self> {
        let size = bytes.len() as u64;
        Self::from_source(Box::new(std::io::Cursor::new(bytes)), size, "in memory")
    }

    fn from_source(mut f: Box<dyn Source>, size: u64, from: &str) -> Result<Self> {
        if size < 8 + 24 {
            bail!("snapshot {from}: truncated");
        }
        let mut head = [0u8; 8];
        f.read_exact(&mut head)?;
        let mut tail = [0u8; 24];
        f.seek(SeekFrom::End(-24))?;
        f.read_exact(&mut tail)?;
        if &head != MAGIC || &tail[16..] != MAGIC {
            bail!("snapshot {from}: not an oxinfer session snapshot (or another version)");
        }
        let flen = u64::from_le_bytes(tail[..8].try_into().unwrap());
        let expect = u64::from_le_bytes(tail[8..16].try_into().unwrap());
        if flen > MAX_FOOTER || flen + 24 + 8 > size {
            bail!("snapshot {from}: bad footer");
        }
        let data_end = size - 24 - flen;
        f.seek(SeekFrom::Start(data_end))?;
        let mut footer = vec![0u8; flen as usize];
        f.read_exact(&mut footer)?;
        let meta: Value = serde_json::from_slice(&footer).with_context(|| format!("snapshot {from}: footer"))?;
        if meta.get("version").and_then(Value::as_u64) != Some(VERSION) {
            bail!("snapshot {from}: unsupported format version");
        }
        let mut sections = Vec::new();
        let mut off = 8u64;
        for s in meta
            .get("sections")
            .and_then(Value::as_array)
            .context("snapshot: no section table")?
        {
            let a = s.as_array().filter(|a| a.len() == 4).context("snapshot: bad section entry")?;
            let name = a[0].as_str().context("snapshot: section name")?.to_string();
            let kind = a[1].as_str().and_then(Kind::parse).context("snapshot: section type")?;
            let (offset, count) = (a[2].as_u64().context("offset")?, a[3].as_u64().context("count")?);
            let bytes = count.checked_mul(kind.size()).context("snapshot: section size")?;
            if offset != off || offset.checked_add(bytes).is_none_or(|e| e > data_end) {
                bail!("snapshot {from}: section {name} out of place");
            }
            off += bytes;
            sections.push(Section { name, kind, offset, count });
        }
        if off != data_end {
            bail!("snapshot {from}: sections do not cover the data");
        }
        f.seek(SeekFrom::Start(8))?;
        let mut sum = Checksum::new();
        sum.update(MAGIC);
        Ok(Self {
            f,
            meta,
            sections,
            next: 0,
            sum,
            footer,
            expect,
            data_end,
            widened: 0,
            keep: None,
            scratch: Vec::new(),
        })
    }

    /// The precision of the KV caches' rows the snapshot holds: `"f16"`, `"f32"`, `"q8"` or `"mixed"`
    /// (from the footer's `kv`, or before it was written the sections' names); None without
    /// KV caches.
    pub fn kv_precision(&self) -> Option<&str> {
        if let Some(kv) = self.meta.get("kv").and_then(Value::as_str) {
            return Some(kv);
        }
        let has = |suffix: &str| self.sections.iter().filter(|s| s.name.ends_with(suffix)).count();
        kv_precision((has(".kh"), has(".k"), has(".kq")))
    }

    /// KV caches read so far whose rows are not the ones a session of their caches' kind computes
    /// ([`read_kv`]: half or q8 rows widened into f32 caches, half rows rounded into q8 ones, q8
    /// rows widened into half ones).
    pub(crate) fn kv_widened(&self) -> usize {
        self.widened
    }

    /// The footer's metadata.
    pub fn meta(&self) -> &Value {
        &self.meta
    }

    /// Bytes of section data.
    pub fn data_bytes(&self) -> u64 {
        self.data_end - 8
    }

    /// Whether the next section is `name`.
    pub fn next_is(&self, name: &str) -> bool {
        self.sections.get(self.next).is_some_and(|s| s.name == name)
    }

    fn check(&self, index: usize, name: &str, kind: Kind, count: Option<u64>, max: u64) -> Result<usize> {
        let s = self
            .sections
            .get(index)
            .with_context(|| format!("snapshot: missing section {name}"))?;
        if s.name != name || s.kind != kind {
            bail!(
                "snapshot: expected section {name} ({}), found {} ({})",
                kind.name(),
                s.name,
                s.kind.name()
            );
        }
        match count {
            Some(c) if c != s.count => bail!("snapshot: section {name} has {} elements, the model expects {c}", s.count),
            None if s.count > max => bail!("snapshot: section {name} too large ({} elements)", s.count),
            _ => {}
        }
        usize::try_from(s.count).context("snapshot: section size")
    }

    /// Read at most this many rows from position-indexed sections.
    /// The caller truncates the model's position and all other state
    /// to the same length before using the session.
    pub(crate) fn keep_prefix(&mut self, len: usize) {
        self.keep = Some(len);
    }

    fn retained(&self, rows: usize) -> usize {
        self.keep.map_or(rows, |n| n.min(rows))
    }

    /// Consume unneeded bytes of a section after reading its prefix.
    /// Check the prefix through the next complete page before seeking.
    /// The four saved lanes cover complete 32-byte blocks of the file.
    /// Read its partial last block normally to start the next section
    /// with the same checksum state as a full restore.
    fn skip_suffix(&mut self, section: usize, used: usize, bytes: u64) -> Result<()> {
        let used = used as u64;
        let page = PAGE as u64;
        let pages = used.div_ceil(page);
        let boundary = pages * page;
        let marks = self
            .meta
            .get(INDEX)
            .and_then(|index| index.get(section.to_string()))
            .and_then(Value::as_array);
        if used > 0
            && bytes.saturating_sub(boundary) >= 32
            && let Some(marks) = marks
        {
            let n = usize::try_from(bytes / page)?;
            if marks.len() != n + 4 {
                bail!("snapshot: invalid prefix index");
            }
            let mut lanes = [0u64; 4];
            for (lane, mark) in lanes.iter_mut().zip(&marks[n..]) {
                *lane = mark.as_u64().context("snapshot: invalid checksum lane")?;
            }
            let expected = marks[pages as usize - 1].as_u64().context("snapshot: invalid prefix checksum")?;
            self.consume(boundary - used)?;
            if self.sum.finish() != expected {
                bail!("snapshot: prefix checksum mismatch (corrupted file)");
            }
            let end = self.sections[section].offset + bytes;
            let aligned = end & !31;
            self.f.seek(SeekFrom::Start(aligned))?;
            self.sum.lanes = lanes;
            self.sum.len = aligned;
            self.consume(end - aligned)
        } else {
            // Legacy snapshots retain full checksum validation. Use only
            // one page of temporary memory even for a very long suffix.
            self.consume(bytes - used)
        }
    }

    fn consume(&mut self, mut bytes: u64) -> Result<()> {
        while bytes != 0 {
            let len = bytes.min(PAGE as u64) as usize;
            if self.scratch.len() < len {
                self.scratch.resize(len, 0);
            }
            self.f.read_exact(&mut self.scratch[..len])?;
            self.sum.update(&self.scratch[..len]);
            bytes -= len as u64;
        }
        Ok(())
    }

    /// Read a checked section straight into the session's storage. Verify its checksum
    /// over the stored bytes, before any byte swaps.
    fn read_values<T: Copy>(&mut self, name: &str, out: &mut [T]) -> Result<()> {
        let section = self.next;
        let s = &self.sections[section];
        let bytes = s.count * s.kind.size();
        if std::mem::size_of_val(out) as u64 > bytes {
            bail!("snapshot: output larger than section {name}");
        }
        self.next += 1;
        // SAFETY: only plain numeric slices, without padding and with every bit pattern valid.
        let raw = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, std::mem::size_of_val(out)) };
        self.f.read_exact(raw).with_context(|| format!("snapshot: section {name}"))?;
        self.sum.update(raw);
        if (raw.len() as u64) < bytes {
            self.skip_suffix(section, raw.len(), bytes)?;
        }
        if cfg!(target_endian = "big") {
            let sz = std::mem::size_of::<T>();
            for c in raw.chunks_mut(sz) {
                c.reverse();
            }
        }
        Ok(())
    }

    fn take<T: Copy + Default>(&mut self, name: &str, kind: Kind, count: Option<u64>, max: u64) -> Result<Vec<T>> {
        let n = self.check(self.next, name, kind, count, max)?;
        let mut v = vec![T::default(); n];
        self.read_values(name, &mut v)?;
        Ok(v)
    }

    /// The next section, `name`, of exactly `count` f32 values.
    pub fn f32s(&mut self, name: &str, count: usize) -> Result<Vec<f32>> {
        self.take(name, Kind::F32, Some(count as u64), 0)
    }
    /// A cache with a row of `width` floats per position.
    pub(crate) fn rows(&mut self, name: &str, pos: usize, width: usize) -> Result<Vec<f32>> {
        let total = pos.checked_mul(width).context("snapshot: cache row count overflow")?;
        self.prefix(name, Kind::F32, total, self.retained(pos) * width)
    }

    fn prefix<T: Copy + Default>(&mut self, name: &str, kind: Kind, total: usize, kept: usize) -> Result<Vec<T>> {
        self.check(self.next, name, kind, Some(total as u64), 0)?;
        let mut out = vec![T::default(); kept];
        self.read_values(name, &mut out)?;
        Ok(out)
    }
    /// The next section into `out` (exactly its length).
    pub fn f32s_into(&mut self, name: &str, out: &mut [f32]) -> Result<()> {
        self.check(self.next, name, Kind::F32, Some(out.len() as u64), 0)?;
        self.read_values(name, out)
    }
    /// The next section, `name`, of at most `max` u32 values.
    pub fn u32s(&mut self, name: &str, max: usize) -> Result<Vec<u32>> {
        self.take(name, Kind::U32, None, max as u64)
    }
    /// The next section, `name`, of at most `max` u64 values.
    pub fn u64s(&mut self, name: &str, max: usize) -> Result<Vec<u64>> {
        self.take(name, Kind::U64, None, max as u64)
    }
    /// The next section, `name`, of exactly `count` u64 values.
    pub fn u64s_exact(&mut self, name: &str, count: usize) -> Result<Vec<u64>> {
        self.take(name, Kind::U64, Some(count as u64), 0)
    }
    /// The next section, `name`, of exactly `count` u16 values.
    pub fn u16s(&mut self, name: &str, count: usize) -> Result<Vec<u16>> {
        self.take(name, Kind::U16, Some(count as u64), 0)
    }
    /// The next section, `name`, of exactly `count` i8 values.
    pub fn i8s(&mut self, name: &str, count: usize) -> Result<Vec<i8>> {
        self.take(name, Kind::I8, Some(count as u64), 0)
    }

    /// Checks that every section was read and that the checksum matches.
    pub fn finish(mut self) -> Result<()> {
        if self.next != self.sections.len() {
            bail!("snapshot: {} sections were not read", self.sections.len() - self.next);
        }
        self.sum.update(&self.footer);
        self.sum.update(&(self.footer.len() as u64).to_le_bytes());
        if self.sum.finish() != self.expect {
            bail!("snapshot: checksum mismatch (corrupted file)");
        }
        Ok(())
    }
}

/// A model's decoding state that can be written to and read from a snapshot. `read_state` is
/// called on a fresh state (a new session of the same model) and must check every length.
pub trait SessionState {
    fn write_state<W: Write>(&self, w: &mut SnapWriter<W>) -> Result<()>;
    fn read_state(&mut self, r: &mut SnapReader) -> Result<()>;
    /// Whether the state can be cut back to any earlier position (no recurrent state).
    fn truncatable(&self) -> bool {
        true
    }
}

/// The footer's `kv` of a snapshot with `half` caches of half rows, `full` of f32 ones and `q8`
/// of q8 head rows.
fn kv_precision((half, full, q8): (usize, usize, usize)) -> Option<&'static str> {
    match (half, full, q8) {
        (0, 0, 0) => None,
        (_, 0, 0) => Some("f16"),
        (0, _, 0) => Some("f32"),
        (0, 0, _) => Some("q8"),
        _ => Some("mixed"),
    }
}

/// For decoders whose only per-layer state is a full key and value cache.
/// Sliding attention also retains the older rows to support arbitrary cuts.
pub(crate) fn write_kv_layers<W: Write>(w: &mut SnapWriter<W>, name: &str, pos: usize, layers: &[crate::model::LayerCache]) -> Result<()> {
    w.u64s(&format!("{name}.pos"), &[pos as u64])?;
    for (l, c) in layers.iter().enumerate() {
        write_kv(w, &format!("{name}.kv.{l}"), c)?;
    }
    Ok(())
}

pub(crate) fn read_kv_layers(r: &mut SnapReader, name: &str, layers: &mut [crate::model::LayerCache]) -> Result<usize> {
    let pos = usize::try_from(r.u64s_exact(&format!("{name}.pos"), 1)?[0])?;
    for (l, c) in layers.iter_mut().enumerate() {
        read_kv(r, &format!("{name}.kv.{l}"), c, pos)?;
    }
    Ok(pos)
}

/// Writes a KV cache as the sections `name.k` and `name.v` (its `len` positions, f32), or for a
/// half cache ([`crate::model::LayerCache::is_half`]) `name.kh` and `name.vh` (their bits, half
/// the bytes), or for a q8 one ([`crate::model::LayerCache::is_q8`]) `name.kq` and `name.vq`
/// (its head rows' bytes, `crate::kv_q8`). The footer's `kv` says the precision of all of
/// them (`"f16"`, `"f32"`, `"q8"`, `"mixed"`).
pub(crate) fn write_kv<W: Write>(w: &mut SnapWriter<W>, name: &str, c: &crate::model::LayerCache) -> Result<()> {
    let n = c.len * c.n_kv * c.hd;
    if c.is_half() {
        w.kv.0 += 1;
    } else if c.is_q8() {
        w.kv.2 += 1;
    } else {
        w.kv.1 += 1;
    }
    if c.is_q8() {
        let (k, v) = c.data_q8();
        let nb = c.len * c.n_kv * crate::kv_q8::row_bytes(c.hd);
        // SAFETY: bytes as int8, the same size and alignment.
        let i8s = |b: &[u8]| -> &[i8] { unsafe { std::slice::from_raw_parts(b.as_ptr() as *const i8, nb) } };
        w.i8s(&format!("{name}.kq"), i8s(&k[..nb]))?;
        w.i8s(&format!("{name}.vq"), i8s(&v[..nb]))?;
    } else if c.is_half() {
        let (k, v) = c.data_half();
        w.u16s(&format!("{name}.kh"), half::slice::HalfFloatSliceExt::reinterpret_cast(&k[..n]))?;
        w.u16s(&format!("{name}.vh"), half::slice::HalfFloatSliceExt::reinterpret_cast(&v[..n]))?;
    } else {
        let (k, v) = c.data();
        w.f32s(&format!("{name}.k"), &k[..n])?;
        w.f32s(&format!("{name}.v"), &v[..n])?;
    }
    if c.aux_dim > 0 {
        w.u64s(&format!("{name}.aux_dim"), &[c.aux_dim as u64])?;
        w.f32s(&format!("{name}.aux"), c.aux())?;
    }
    Ok(())
}

/// Reads a KV cache written by [`write_kv`] into the fresh cache `c`, of `len` positions: rows
/// of any precision into any kind of cache (f32 rows into a half or q8 cache rounded as the
/// devices round them, [`crate::model::round_half`], [`crate::kv_q8::quant_rows`]: the rows a
/// session of that kind computes). Rows that are not the ones a session of the cache's kind
/// would hold (half ones into an f32 or q8 cache, q8 ones into an f32 or half one: widened,
/// or rounded twice) are counted in [`SnapReader::kv_widened`]: the engine refuses those.
pub(crate) fn read_kv(r: &mut SnapReader, name: &str, c: &mut crate::model::LayerCache, len: usize) -> Result<()> {
    use crate::model::{KvFmt, KvRowsMut};
    let n = len.checked_mul(c.n_kv * c.hd).context("snapshot: KV size")?;
    c.truncate(0);
    let (fmt, suffix, kind, count) = if r.next_is(&format!("{name}.kq")) {
        if !crate::kv_q8::fits(c.hd) {
            bail!("snapshot: q8 rows of {name} for heads of {}", c.hd);
        }
        let nb = len
            .checked_mul(c.n_kv * crate::kv_q8::row_bytes(c.hd))
            .context("snapshot: KV size")?;
        (KvFmt::Q8, "q", Kind::I8, nb)
    } else if r.next_is(&format!("{name}.kh")) {
        (KvFmt::F16, "h", Kind::U16, n)
    } else {
        (KvFmt::F32, "", Kind::F32, n)
    };
    let stored = len;
    let len = r.retained(stored);
    let (key, value) = (format!("{name}.k{suffix}"), format!("{name}.v{suffix}"));
    if fmt == c.fmt() {
        // Validate both sections before sizing the cache from the stored position count.
        r.check(r.next, &key, kind, Some(count as u64), 0)?;
        r.check(r.next + 1, &value, kind, Some(count as u64), 0)?;
        match c.restore_rows(len) {
            KvRowsMut::F32(k, v) => {
                r.read_values(&key, k)?;
                r.read_values(&value, v)?;
            }
            KvRowsMut::F16(k, v) => {
                r.read_values(&key, k)?;
                r.read_values(&value, v)?;
            }
            KvRowsMut::Q8(k, v) => {
                r.read_values(&key, k)?;
                r.read_values(&value, v)?;
            }
        }
    } else if fmt == KvFmt::Q8 {
        let nb = len * c.n_kv * crate::kv_q8::row_bytes(c.hd);
        let k = r.prefix(&key, Kind::I8, count, nb)?;
        let v = r.prefix(&value, Kind::I8, count, nb)?;
        r.widened += 1;
        // SAFETY: int8 as bytes, the same size and alignment.
        let u8s = |b: &[i8]| -> &[u8] { unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u8, b.len()) } };
        c.push_q8(u8s(&k), u8s(&v), len);
    } else if fmt == KvFmt::F16 {
        let kept = len * c.n_kv * c.hd;
        let k: Vec<u16> = r.prefix(&key, Kind::U16, n, kept)?;
        let v: Vec<u16> = r.prefix(&value, Kind::U16, n, kept)?;
        r.widened += 1;
        c.push_f16(
            half::slice::HalfBitsSliceExt::reinterpret_cast(&k[..]),
            half::slice::HalfBitsSliceExt::reinterpret_cast(&v[..]),
            len,
        );
    } else {
        let k = r.rows(&key, stored, c.n_kv * c.hd)?;
        let v = r.rows(&value, stored, c.n_kv * c.hd)?;
        c.push(&k, &v, len);
    }
    if r.next_is(&format!("{name}.aux_dim")) {
        let d = r.u64s_exact(&format!("{name}.aux_dim"), 1)?[0] as usize;
        let a = r.rows(&format!("{name}.aux"), stored, d)?;
        c.aux_push(&a, d);
    }
    Ok(())
}

/// The default prompt-cache directory: `prompt-cache` beside the download cache
/// (`~/.cache/oxinfer/prompt-cache`, or the `$OXINFER_CACHE` directory's parent; on iOS in the
/// app's Library/Caches), or `$OXINFER_PROMPT_CACHE`. In the library's own tests a directory
/// of the test process (`test_dir`), and in the integration tests one they name in
/// `$OXINFER_PROMPT_CACHE` before `main` (`tests/isolate`): neither writes to the user's.
pub fn default_dir() -> PathBuf {
    user_dir()
}

/// [`default_dir`] in the library's tests.
#[cfg(test)]
fn user_dir() -> PathBuf {
    test_dir().join("prompt-cache")
}

/// [`default_dir`] outside the library's tests.
#[cfg(not(test))]
fn user_dir() -> PathBuf {
    if let Some(p) = std::env::var_os("OXINFER_PROMPT_CACHE") {
        return PathBuf::from(p);
    }
    if let Some(p) = std::env::var_os("OXINFER_CACHE") {
        let p = PathBuf::from(p);
        return p.parent().map(Path::to_path_buf).unwrap_or(p).join("prompt-cache");
    }
    let home = PathBuf::from(
        std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .unwrap_or_else(|| ".".into()),
    );
    if cfg!(target_os = "ios") {
        return home.join("Library").join("Caches").join("oxinfer").join("prompt-cache");
    }
    home.join(".cache").join("oxinfer").join("prompt-cache")
}

/// Where the library's tests keep what an engine or a server stores by default: a directory
/// of the test process under the temporary directory (`$TMPDIR`), removed when the process
/// exits. The prompt cache is `prompt-cache` in it, and the directories found beside the
/// prompt cache (keys, certificates, the cluster's state) are beside it there too; the
/// compiled kernels are not (see `test_kernel_dir`).
#[cfg(test)]
pub(crate) fn test_dir() -> PathBuf {
    static DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("oxinfer-test-{}", std::process::id()));
        #[cfg(unix)]
        {
            extern "C" fn remove() {
                let _ = std::fs::remove_dir_all(test_dir());
            }
            unsafe extern "C" {
                fn atexit(f: extern "C" fn()) -> std::ffi::c_int;
            }
            // SAFETY: `remove` is a plain function that lives as long as the process.
            unsafe { atexit(remove) };
        }
        dir
    })
    .clone()
}

/// Where the library's tests keep the kernel modules a device compiles (`cuda`'s
/// `cached_module`): `oxinfer-test-kernels` under the temporary directory, kept from one run
/// to the next (a module takes seconds to compile) and never the user's.
#[cfg(all(test, feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
pub(crate) fn test_kernel_dir() -> PathBuf {
    std::env::temp_dir().join("oxinfer-test-kernels")
}

/// Native chat engines use disk snapshots by default. A browser has no native cache directory.
pub(crate) fn automatic_dir() -> Option<PathBuf> {
    (!cfg!(target_arch = "wasm32")).then(default_dir)
}

pub(crate) fn cache_option(value: &str) -> Option<PathBuf> {
    match value {
        "" | "none" | "off" | "0" => None,
        "auto" | "on" | "1" => Some(default_dir()),
        v => Some(PathBuf::from(v)),
    }
}

/// Creates `dir` (and its parents) private to the user, or makes an existing one private.
pub fn private_dir(dir: &Path) -> Result<()> {
    if let Ok(md) = std::fs::symlink_metadata(dir) {
        if !md.file_type().is_dir() {
            bail!("{}: not a directory (or a symbolic link)", dir.display());
        }
    } else {
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    }
    #[cfg(any(unix, target_os = "fullrust"))]
    {
        use std::os::unix::fs::PermissionsExt;
        let md = std::fs::metadata(dir)?;
        if md.permissions().mode() & 0o777 != 0o700 {
            // Fails unless the directory is ours (e.g. /tmp, /dev/shm themselves).
            std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)).with_context(|| {
                format!(
                    "{}: cannot make the directory private (mode 0700); use a directory of your own, not a shared one like /tmp",
                    dir.display()
                )
            })?;
        }
    }
    Ok(())
}

/// Writes a snapshot atomically: through `write` into a private temporary file in `path`'s
/// directory, renamed into place.
pub fn write_atomic(path: &Path, write: impl FnOnce(&mut std::io::BufWriter<File>) -> Result<()>) -> Result<u64> {
    let dir = path.parent().context("snapshot path has no directory")?;
    // A name of this call's own: the process, and a count for two threads of it writing the
    // same snapshot at once (each renames a whole file; the later one stays).
    static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tmp = dir.join(format!(
        ".{}.{}.{}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("snapshot"),
        std::process::id(),
        CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(any(unix, target_os = "fullrust"))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    let _ = std::fs::remove_file(&tmp);
    let f = o.open(&tmp).with_context(|| format!("create {}", tmp.display()))?;
    let mut bw = std::io::BufWriter::with_capacity(4 << 20, f);
    let r = write(&mut bw).and_then(|_| {
        let f = bw.into_inner().map_err(|e| e.into_error())?;
        Ok(f.metadata()?.len())
    });
    match r {
        Ok(n) => {
            // One rename at a time in the process: Windows refuses a rename onto a file another
            // rename is replacing.
            static RENAME: std::sync::Mutex<()> = std::sync::Mutex::new(());
            let _one = RENAME.lock().unwrap_or_else(|e| e.into_inner());
            std::fs::rename(&tmp, path).with_context(|| format!("rename to {}", path.display()))?;
            Ok(n)
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

/// One snapshot of a [`PromptCache`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct CacheEntry {
    pub path: PathBuf,
    /// The model fingerprint hash it belongs to.
    pub model: String,
    pub tokens: Vec<u32>,
    /// Its soft tokens ([`MediaMarks`]; the footer's `media`, none in older snapshots).
    pub media: MediaMarks,
    pub bytes: u64,
    /// Last use (file modification time).
    pub used: std::time::SystemTime,
    /// Where the prompt passes behind its first entries ended, ascending (the footer's
    /// `passes`, see [`passes_from_meta`]; none in older snapshots).
    pub passes: Vec<usize>,
    /// The keys of some of those ends (the footer's `pass_keys`, see [`pass_keys_from_meta`]).
    pub pass_keys: Vec<(usize, u64)>,
}

/// A directory of session snapshots keyed by model and token prefix, least recently used ones
/// removed beyond a size cap (see the module docs).
#[derive(Clone, Debug)]
pub struct PromptCache {
    dir: PathBuf,
    default_location: bool,
    cap: u64,
    entries: Vec<CacheEntry>,
    changed: Option<std::time::SystemTime>,
}

/// Default size cap of a prompt cache.
pub const DEFAULT_CAP_GB: f64 = 20.0;

impl PromptCache {
    /// Opens (creating it private if needed) the cache in `dir` with a cap of `cap` bytes, and
    /// indexes the snapshots there.
    pub fn open(dir: &Path, cap: u64) -> Result<Self> {
        private_dir(dir)?;
        let mut c = Self {
            dir: dir.to_path_buf(),
            default_location: dir == default_dir(),
            cap,
            entries: Vec::new(),
            changed: None,
        };
        c.rescan();
        Ok(c)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub(crate) fn is_default(&self) -> bool {
        self.default_location
    }

    /// The size cap in bytes.
    pub fn cap(&self) -> u64 {
        self.cap
    }

    pub fn entries(&self) -> &[CacheEntry] {
        &self.entries
    }

    /// Bytes of all snapshots.
    pub fn bytes(&self) -> u64 {
        self.entries.iter().map(|e| e.bytes).sum()
    }

    fn modified(&self) -> Option<std::time::SystemTime> {
        std::fs::metadata(&self.dir).and_then(|md| md.modified()).ok()
    }

    /// A store publishes by rename. Check for changes from other sessions or processes
    /// without opening every snapshot on each prompt.
    pub(crate) fn refresh(self: &mut Arc<Self>, force: bool) {
        if force || self.changed.is_none() || self.changed != self.modified() {
            Arc::make_mut(self).rescan();
        }
    }

    /// Re-reads the directory (snapshots written or removed by other processes).
    pub fn rescan(&mut self) {
        self.scan_except(None);
    }

    fn scan_except(&mut self, written: Option<&Path>) {
        self.changed = self.modified();
        let old = std::mem::take(&mut self.entries);
        let Ok(rd) = std::fs::read_dir(&self.dir) else {
            self.changed = None;
            return;
        };
        let mut known: std::collections::HashMap<_, _> = old.into_iter().map(|e| (e.path.clone(), e)).collect();
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|x| x.to_str()) != Some(EXT) || Some(p.as_path()) == written {
                continue;
            }
            let Ok(md) = std::fs::symlink_metadata(&p) else { continue };
            if !md.is_file() {
                continue;
            }
            if let Some(entry) = known.remove(&p)
                && entry.bytes == md.len()
                && Some(entry.used) == md.modified().ok()
            {
                self.entries.push(entry);
            } else if let Ok(entry) = Self::index(&p, &md) {
                self.entries.push(entry);
            }
        }
    }

    fn index(p: &Path, md: &std::fs::Metadata) -> Result<CacheEntry> {
        let mut r = SnapReader::open(p)?;
        let model = r.meta()["model"].as_str().context("no model")?.to_string();
        let n = r.meta()["tokens"].as_u64().context("no token count")? as usize;
        let tokens = r.u32s("tokens", n)?;
        if tokens.len() != n {
            bail!("token count mismatch");
        }
        let media = media_from_meta(r.meta());
        let passes = passes_from_meta(r.meta(), n);
        let pass_keys = pass_keys_from_meta(r.meta(), &passes);
        Ok(CacheEntry {
            path: p.to_path_buf(),
            model,
            tokens,
            media,
            passes,
            pass_keys,
            bytes: md.len(),
            used: md.modified().unwrap_or(std::time::UNIX_EPOCH),
        })
    }

    /// The file name of the snapshot of `tokens` (with soft tokens `media`) for `model`.
    pub fn path_for(&self, model: &str, tokens: &[u32], media: &[(usize, u64)]) -> PathBuf {
        let m: Vec<u8> = media
            .iter()
            .flat_map(|&(p, h)| [(p as u64).to_le_bytes(), h.to_le_bytes()])
            .flatten()
            .collect();
        let h = hash64(&[model.as_bytes(), &as_bytes(tokens), &m]);
        self.dir.join(format!("{h:016x}-{}.{EXT}", tokens.len()))
    }

    /// The snapshot of `model` that saves the most of `ids`: `(entry, tokens usable)`. A
    /// snapshot is usable up to its common prefix with `ids` when the state can be cut back
    /// (`truncatable`), else only when `ids` starts with all of it; at least one token of `ids`
    /// is left to feed. The prompt's soft tokens (`media`, see [`MediaMarks`]) must be the
    /// snapshot's in the part used.
    pub fn best(&self, model: &str, ids: &[u32], media: &[(usize, u64)], truncatable: bool) -> Option<(&CacheEntry, usize)> {
        let (_, head) = ids.split_last()?;
        self.best_by(model, |e| {
            let common = if truncatable {
                common_tokens(&e.tokens, head)
            } else if head.starts_with(&e.tokens) {
                e.tokens.len()
            } else {
                return 0;
            };
            let usable = media_agree(&e.media, media, common);
            if truncatable || usable == e.tokens.len() { usable } else { 0 }
        })
    }

    /// [`PromptCache::best`] with the caller's count of the tokens of a snapshot that are
    /// usable (`usable`; 0: none): the snapshot of `model` that saves the most, the shortest of
    /// those that save as much.
    pub fn best_by(&self, model: &str, mut usable: impl FnMut(&CacheEntry) -> usize) -> Option<(&CacheEntry, usize)> {
        let mut best: Option<(&CacheEntry, usize)> = None;
        for e in self.entries.iter().filter(|e| e.model == model) {
            let n = usable(e);
            if n > 0 && best.is_none_or(|b| n > b.1 || (n == b.1 && e.tokens.len() < b.0.tokens.len())) {
                best = Some((e, n));
            }
        }
        best
    }

    /// The snapshot of exactly `tokens` with soft tokens `media` (or, `truncatable`, of tokens
    /// starting with them) stored for `model`, if any.
    pub fn covering(&self, model: &str, tokens: &[u32], media: &[(usize, u64)], truncatable: bool) -> Option<&CacheEntry> {
        self.entries.iter().find(|e| {
            e.model == model
                && (e.tokens == tokens || (truncatable && e.tokens.starts_with(tokens)))
                && media_agree(&e.media, media, tokens.len()) == tokens.len()
                // Another engine sharing this directory may have evicted it since our scan.
                && e.path.is_file()
        })
    }

    /// Whether [`Self::covering`] finds one.
    pub fn covers(&self, model: &str, tokens: &[u32], media: &[(usize, u64)], truncatable: bool) -> bool {
        self.covering(model, tokens, media, truncatable).is_some()
    }

    // A read by a fork must not copy every token list just to change
    // one timestamp. The file is authoritative: store rescans before
    // eviction, including when another process changed its timestamp.
    pub(crate) fn touch_shared(self: &mut Arc<Self>, path: &Path) {
        match Arc::get_mut(self) {
            Some(cache) => cache.touch(path),
            None => {
                Self::touch_file(path);
            }
        }
    }

    fn touch_file(path: &Path) -> std::time::SystemTime {
        let now = std::time::SystemTime::now();
        if let Ok(f) = std::fs::OpenOptions::new().write(true).open(path) {
            let _ = f.set_modified(now);
        }
        now
    }

    /// Marks a snapshot as just used.
    pub fn touch(&mut self, path: &Path) {
        let now = Self::touch_file(path);
        if let Some(e) = self.entries.iter_mut().find(|e| e.path == path) {
            e.used = now;
        }
    }

    /// Stores a snapshot of `tokens` (with soft tokens `media`, which `write` puts in its footer
    /// with [`media_meta`]) for `model`, written by `write`; with `truncatable`, snapshots of
    /// this model whose tokens are a prefix of `tokens` are removed (this one serves them). Then
    /// the least recently used snapshots go until the directory fits the cap, those that other
    /// caches of the directory (other models, other processes) wrote included.
    pub fn store(
        &mut self,
        model: &str,
        tokens: &[u32],
        media: &[(usize, u64)],
        truncatable: bool,
        write: impl FnOnce(&mut std::io::BufWriter<File>) -> Result<()>,
    ) -> Result<PathBuf> {
        let path = self.path_for(model, tokens, media);
        let bytes = write_atomic(&path, write)?;
        // (As the index reads them: what the writer put in the footer.)
        let (passes, pass_keys) = SnapReader::open(&path).map_or_else(
            |_| Default::default(),
            |r| {
                let passes = passes_from_meta(r.meta(), tokens.len());
                let keys = pass_keys_from_meta(r.meta(), &passes);
                (passes, keys)
            },
        );
        // (What others wrote since: the cap is the directory's.)
        self.scan_except(Some(&path));
        if truncatable {
            let (keep, drop): (Vec<_>, Vec<_>) = std::mem::take(&mut self.entries).into_iter().partition(|e| {
                !(e.model == model && tokens.starts_with(&e.tokens) && media_agree(&e.media, media, e.tokens.len()) == e.tokens.len())
            });
            for e in drop {
                let _ = std::fs::remove_file(&e.path);
            }
            self.entries = keep;
        }
        self.entries.push(CacheEntry {
            path: path.clone(),
            model: model.to_string(),
            tokens: tokens.to_vec(),
            media: media.to_vec(),
            passes,
            pass_keys,
            bytes,
            used: std::fs::metadata(&path)
                .and_then(|md| md.modified())
                .unwrap_or_else(|_| std::time::SystemTime::now()),
        });
        self.evict(Some(&path));
        Ok(path)
    }

    /// Removes the least recently used snapshots (never `keep`) until the cache fits its cap.
    pub fn evict(&mut self, keep: Option<&Path>) {
        while self.bytes() > self.cap {
            let Some(i) = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| Some(e.path.as_path()) != keep)
                .min_by_key(|(_, e)| e.used)
                .map(|(i, _)| i)
            else {
                break;
            };
            let e = self.entries.remove(i);
            let _ = std::fs::remove_file(&e.path);
        }
    }

    /// Forgets a snapshot that could not be read (and removes its file).
    pub fn remove(&mut self, path: &Path) {
        self.entries.retain(|e| e.path != path);
        let _ = std::fs::remove_file(path);
    }

    /// Removes the snapshots of `model` (a fingerprint; None: of every model) and their files.
    /// Returns how many were removed and their bytes.
    pub fn clear(&mut self, model: Option<&str>) -> (usize, u64) {
        let (gone, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut self.entries)
            .into_iter()
            .partition(|e| model.is_none_or(|m| e.model == m));
        self.entries = keep;
        let mut out = (0, 0);
        for e in gone {
            if std::fs::remove_file(&e.path).is_ok() {
                out.0 += 1;
                out.1 += e.bytes;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_blocks_find_exact_divergence_and_shorter_inputs() {
        let a: Vec<_> = (0..1027).map(|i| (i as u32).wrapping_mul(0x12345678)).collect();
        let mut b = a.clone();
        for i in 0..a.len() {
            assert_eq!(common_tokens(&a[..i], &b), i);
            assert_eq!(common_tokens(&a, &b[..i]), i);
            b[i] ^= 1 << (i % 32);
            assert_eq!(common_tokens(&a, &b), i);
            b[i] = a[i];
        }
        assert_eq!(common_tokens(&a, &b), a.len());
    }

    /// Two threads writing one snapshot path at once: each write is whole, both succeed, no
    /// temporary file stays.
    #[test]
    fn write_atomic_from_two_threads() {
        let dir = crate::testdir::path("snapshot-atomic");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("s.bin");
        let gate = std::sync::Barrier::new(2);
        std::thread::scope(|sc| {
            for byte in [1u8, 2] {
                let (path, gate) = (&path, &gate);
                sc.spawn(move || {
                    for _ in 0..50 {
                        write_atomic(path, |w| {
                            use std::io::Write;
                            w.write_all(&[byte; 4096])?;
                            gate.wait();
                            w.write_all(&[byte; 4096])?;
                            Ok(())
                        })
                        .unwrap();
                    }
                });
            }
        });
        let got = std::fs::read(&path).unwrap();
        assert_eq!(got.len(), 8192);
        assert!(got.iter().all(|&b| b == got[0]), "a torn snapshot");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "a temporary file stayed");
        std::fs::remove_dir_all(&dir).ok();
    }

    fn tmp(name: &str) -> PathBuf {
        let d = crate::testdir::path(&format!("snap-{name}"));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn checksum_ignores_input_boundaries() {
        let bytes: Vec<u8> = (0..=255).collect();
        for n in 0..=bytes.len() {
            let expected = hash_fast(&bytes[..n]);
            for split in 0..=n {
                assert_eq!(hash_pair(&bytes[..split], &bytes[split..n]), expected);
            }
            let mut sum = Checksum::new();
            for chunk in bytes[..n].chunks(7) {
                sum.update(chunk);
            }
            assert_eq!(sum.finish(), expected);
        }
    }

    #[test]
    fn snapshot_prefix_checks_the_used_pages_and_footer() {
        // A section starting and ending inside a checksum block, followed
        // by another seek and a small ordinary section.
        let rows = PAGE + 19;
        let data: Vec<f32> = (0..rows).map(|i| i as f32).collect();
        for indexed in [false, true] {
            let mut w = SnapWriter::new(Vec::new()).unwrap();
            if indexed {
                w.index_prefixes();
            }
            w.u32s("head", &[1, 2, 3]).unwrap();
            w.f32s("a", &data).unwrap();
            w.f32s("b", &data).unwrap();
            w.u64s("tail", &[7]).unwrap();
            let (bytes, _) = w.finish(json!({"model": "sample"})).unwrap();
            let read = |b: &[u8], keep: usize| -> Result<()> {
                let mut r = SnapReader::from_bytes(b.into())?;
                r.keep_prefix(keep);
                assert_eq!(r.u32s("head", 3)?, [1, 2, 3]);
                let a = r.rows("a", rows, 1)?;
                let b = r.rows("b", rows, 1)?;
                let tail = r.u64s_exact("tail", 1)?;
                r.finish()?;
                assert_eq!(a, &data[..keep]);
                assert_eq!(b, &data[..keep]);
                assert_eq!(tail, [7]);
                Ok(())
            };
            for keep in [0, 1, PAGE / 4, PAGE / 4 + 1, rows - 1, rows] {
                read(&bytes, keep).unwrap();
            }
            let mut broken = bytes.clone();
            broken[22] ^= 1;
            assert!(read(&broken, 8).is_err());
            let mut broken = bytes.clone();
            let i = broken.windows(6).position(|b| b == b"sample").unwrap();
            broken[i] = b't';
            assert!(read(&broken, 8).is_err());
            let mut broken = bytes;
            // A full restore must still detect corruption in a discarded
            // portion. Only an indexed prefix restore skips this page.
            broken[PAGE * 2] ^= 1;
            assert_eq!(read(&broken, 8).is_ok(), indexed);
            let mut r = SnapReader::from_bytes(broken.into()).unwrap();
            r.u32s("head", 3).unwrap();
            r.rows("a", rows, 1).unwrap();
            r.rows("b", rows, 1).unwrap();
            r.u64s_exact("tail", 1).unwrap();
            assert!(r.finish().is_err());
        }
    }

    #[test]
    fn snapshot_prefix_matches_truncation_for_all_kv_formats() {
        use crate::model::{KvFmt, LayerCache};
        let n = 4099;
        let src: Vec<f32> = (0..n * 128).map(|i| (i % 127) as f32 * 0.03 - 2.0).collect();
        let bytes = |c: &LayerCache| {
            let mut w = SnapWriter::new(Vec::new()).unwrap();
            w.index_prefixes();
            write_kv(&mut w, "kv", c).unwrap();
            w.finish(json!({})).unwrap().0
        };
        for from in [KvFmt::F32, KvFmt::F16, KvFmt::Q8] {
            let mut c = LayerCache::new_fmt(2, 64, from);
            c.push(&src, &src, n);
            let stored: std::sync::Arc<[u8]> = bytes(&c).into();
            for to in [KvFmt::F32, KvFmt::F16, KvFmt::Q8] {
                let mut whole = LayerCache::new_fmt(2, 64, to);
                let mut prefix = LayerCache::new_fmt(2, 64, to);
                let restore = |out: &mut LayerCache, keep: usize| {
                    let mut r = SnapReader::from_bytes(stored.clone()).unwrap();
                    r.keep_prefix(keep);
                    read_kv(&mut r, "kv", out, n).unwrap();
                    r.finish().unwrap();
                };
                restore(&mut whole, n);
                whole.truncate(137);
                restore(&mut prefix, 137);
                assert_eq!(prefix.len, 137);
                assert!(prefix.heap_bytes() < whole.heap_bytes());
                assert_eq!(bytes(&prefix), bytes(&whole));
            }
        }
    }

    #[test]
    fn round_trip_and_corruption() {
        let dir = tmp("rt");
        private_dir(&dir).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777, 0o700);
        }
        let p = dir.join("a.oxsnap");
        let a: Vec<f32> = (0..1001).map(|i| i as f32 * 0.5 - 3.0).collect();
        write_atomic(&p, |f| {
            let mut w = SnapWriter::new(f)?;
            w.u32s("tokens", &[1, 2, 3])?;
            w.f32s("a", &a)?;
            w.u64s("n", &[7, u64::MAX])?;
            w.finish(json!({"model": "m", "tokens": 3}))?;
            Ok(())
        })
        .unwrap();
        let mut r = SnapReader::open(&p).unwrap();
        assert_eq!(r.meta()["model"], "m");
        assert_eq!(r.u32s("tokens", 10).unwrap(), [1, 2, 3]);
        assert!(r.f32s("a", 1000).is_err(), "length checked before reading");
        let mut dst = vec![9.0; a.len()];
        assert!(r.f32s_into("a", &mut dst[1..]).is_err());
        assert!(dst.iter().all(|&n| n == 9.0));
        r.f32s_into("a", &mut dst).unwrap();
        assert_eq!(dst, a);
        assert_eq!(r.u64s("n", 2).unwrap(), [7, u64::MAX]);
        r.finish().unwrap();
        let mut r = SnapReader::open(&p).unwrap();
        r.u32s("tokens", 10).unwrap();
        assert_eq!(r.f32s("a", 1001).unwrap(), a);
        assert_eq!(r.u64s("n", 2).unwrap(), [7, u64::MAX]);
        r.finish().unwrap();
        // A flipped bit in the data fails the checksum.
        let mut b = std::fs::read(&p).unwrap();
        b[100] ^= 4;
        std::fs::write(&p, &b).unwrap();
        let mut r = SnapReader::open(&p).unwrap();
        r.u32s("tokens", 10).unwrap();
        r.f32s_into("a", &mut dst).unwrap();
        r.u64s("n", 2).unwrap();
        assert!(r.finish().is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn restore_checks_both_kv_sections_before_allocating() {
        let mut w = SnapWriter::new(Vec::new()).unwrap();
        w.f32s("kv.k", &[1.; 64]).unwrap();
        w.f32s("kv.v", &[2.; 63]).unwrap();
        let bytes = w.finish(json!({})).unwrap().0;
        let mut r = SnapReader::from_bytes(bytes.into()).unwrap();
        let mut c = crate::model::LayerCache::new(1, 32);
        assert!(read_kv(&mut r, "kv", &mut c, 2).unwrap_err().to_string().contains("kv.v"));
        assert_eq!((c.len, c.heap_bytes()), (0, 0));
    }

    #[test]
    fn cache_prefixes_and_eviction() {
        let dir = tmp("cache");
        let write = |toks: &[u32], pad: usize| {
            let toks = toks.to_vec();
            move |f: &mut std::io::BufWriter<File>| -> Result<()> {
                let mut w = SnapWriter::new(f)?;
                w.u32s("tokens", &toks)?;
                w.f32s("pad", &vec![0.0; pad])?;
                w.finish(json!({"model": "m", "tokens": toks.len()}))?;
                Ok(())
            }
        };
        let mut c = PromptCache::open(&dir, 1 << 20).unwrap();
        c.store("m", &[1, 2, 3, 4], &[], false, write(&[1, 2, 3, 4], 10)).unwrap();
        c.store("m", &[1, 2, 3, 4, 5, 6], &[], false, write(&[1, 2, 3, 4, 5, 6], 10))
            .unwrap();
        // Recurrent: only whole snapshots the prompt starts with.
        let (e, n) = c.best("m", &[1, 2, 3, 4, 5, 6, 7], &[], false).unwrap();
        assert_eq!((e.tokens.len(), n), (6, 6));
        let (e, n) = c.best("m", &[1, 2, 3, 4, 5, 9], &[], false).unwrap();
        assert_eq!((e.tokens.len(), n), (4, 4));
        assert!(c.best("m", &[1, 2, 3, 4], &[], false).is_none(), "a token must be left to feed");
        assert!(c.best("other", &[1, 2, 3, 4, 5], &[], false).is_none());
        // Truncatable: any common prefix.
        let (_, n) = c.best("m", &[1, 2, 3, 4, 5, 9], &[], true).unwrap();
        assert_eq!(n, 5);
        // A truncatable store replaces its prefixes; reopening finds the snapshots again.
        c.store("m", &[1, 2, 3, 4, 5, 6, 7], &[], true, write(&[1, 2, 3, 4, 5, 6, 7], 10))
            .unwrap();
        assert_eq!(c.entries().len(), 1);
        let c2 = PromptCache::open(&dir, 1 << 20).unwrap();
        assert_eq!(c2.entries().len(), 1);
        assert_eq!(c2.entries()[0].tokens, [1, 2, 3, 4, 5, 6, 7]);
        // The cap evicts the least recently used.
        let mut c = PromptCache::open(&dir, 300_000).unwrap();
        c.store("m", &[9, 9], &[], false, write(&[9, 9], 50_000)).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        c.store("m", &[8, 8], &[], false, write(&[8, 8], 50_000)).unwrap();
        assert!(c.entries().len() <= 2);
        assert!(c.entries().iter().any(|e| e.tokens == [8, 8]));
        // Cleared by model, then all of it.
        c.store("other", &[7, 7], &[], false, write(&[7, 7], 10)).unwrap();
        let n = c.entries().len();
        assert_eq!(c.clear(Some("other")).0, 1);
        assert_eq!(c.entries().len(), n - 1);
        assert_eq!(c.clear(None).0, n - 1);
        assert!(c.entries().is_empty() && PromptCache::open(&dir, 1 << 20).unwrap().entries().is_empty());
        // The other engine still has the old index. It should be able to store the prefix again.
        assert!(!c2.covers("m", &[1, 2, 3, 4], &[], true));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn media_marks_agree() {
        let a = [(2, 7), (3, 8), (9, 1)];
        assert_eq!(media_agree(&a, &a, 20), 20);
        assert_eq!(media_agree(&a, &[(2, 7), (3, 9)], 20), 3, "another soft token");
        assert_eq!(media_agree(&a, &[(2, 7), (3, 8)], 20), 9, "one the other has not");
        assert_eq!(media_agree(&a, &[(2, 7), (3, 8)], 6), 6);
        assert_eq!(media_agree(&[], &a, 20), 2);
        assert_eq!(media_agree(&[], &[], 5), 5);
        assert_eq!(
            media_from_meta(&json!({"media": media_meta(&[(4, u64::MAX), (5, 1)])})),
            [(4, u64::MAX), (5, 1)]
        );
        assert!(media_from_meta(&json!({})).is_empty());
    }

    /// Snapshots with attachments serve prompts with the same ones only; the cap holds for the
    /// directory when two caches (two models of a server) share it.
    #[test]
    fn cache_media_and_shared_directory() {
        let dir = tmp("cache-media");
        let write = |toks: &[u32], media: &[(usize, u64)], model: &str, pad: usize| {
            let (toks, media, model) = (toks.to_vec(), media.to_vec(), model.to_string());
            move |f: &mut std::io::BufWriter<File>| -> Result<()> {
                let mut w = SnapWriter::new(f)?;
                w.u32s("tokens", &toks)?;
                w.f32s("pad", &vec![0.0; pad])?;
                w.finish(json!({"model": model, "tokens": toks.len(), "media": media_meta(&media)}))?;
                Ok(())
            }
        };
        let toks = [1, 2, 9, 9, 3, 4];
        let m1 = [(2, 11), (3, 12)];
        let mut c = PromptCache::open(&dir, 1 << 30).unwrap();
        c.store("m", &toks, &m1, false, write(&toks, &m1, "m", 10)).unwrap();
        let ids = [1, 2, 9, 9, 3, 4, 5];
        assert_eq!(c.best("m", &ids, &m1, false).unwrap().1, 6);
        assert!(c.best("m", &ids, &[(2, 11), (3, 13)], false).is_none(), "another picture");
        assert_eq!(c.best("m", &ids, &[(2, 11), (3, 13)], true).unwrap().1, 3, "cut back before it");
        assert!(c.covers("m", &toks, &m1, false) && !c.covers("m", &toks, &[], false));
        // Indexed again from the footer.
        assert_eq!(PromptCache::open(&dir, 1 << 30).unwrap().entries()[0].media, m1);
        // Two caches of one directory: the second one's store evicts the first one's snapshots.
        let mut a = PromptCache::open(&dir, 300_000).unwrap();
        let mut b = Arc::new(a.clone());
        std::thread::sleep(std::time::Duration::from_millis(20));
        a.store("a", &[5, 5], &[], false, write(&[5, 5], &[], "a", 50_000)).unwrap();
        b.refresh(false);
        let mut b = Arc::unwrap_or_clone(b);
        assert!(b.covers("a", &[5, 5], &[], false));
        std::thread::sleep(std::time::Duration::from_millis(20));
        b.store("b", &[6, 6], &[], false, write(&[6, 6], &[], "b", 50_000)).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        b.store("b", &[7, 7], &[], false, write(&[7, 7], &[], "b", 50_000)).unwrap();
        let on_disk: u64 = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.metadata().unwrap().len())
            .sum();
        assert!(on_disk <= 300_000, "{on_disk} bytes on disk");
        assert!(
            !b.entries().iter().any(|e| e.model == "a"),
            "the oldest, another cache's, went first"
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}
