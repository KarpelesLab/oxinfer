//! Lossless DFloat11 compression of BF16 weights (arXiv:2504.11651).
//!
//! This is the five-buffer format of LeanModels/DFloat11. A prefix code compresses
//! just the exponent. The sign and fraction occupy one byte per value, so all 16
//! input bits survive, including NaN payloads. Sizes and positions refer to one
//! flat sequence of BF16 values. Tensor shapes and splits belong to the caller.
//!
//! A decoder can start at each 64-bit boundary using the packed `gaps`. Every
//! 512 such groups, `output_positions` records the corresponding output index.
//! Codewords and gaps both start at the most significant bit of a byte.

use crate::pool::Pool;
use anyhow::{Result, ensure};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Range;
use std::sync::{Mutex, OnceLock};

/// Bytes assigned to one decoder thread.
pub const BYTES_PER_THREAD: usize = 8;
/// Threads in a decoder block.
pub const THREADS_PER_BLOCK: usize = 512;
/// Exponent bytes between consecutive output positions.
pub const BYTES_PER_BLOCK: usize = BYTES_PER_THREAD * THREADS_PER_BLOCK;

const GROUP_BITS: usize = 8 * BYTES_PER_THREAD;
const GAP_BITS: usize = 5;
const GAP_BYTES: usize = THREADS_PER_BLOCK * GAP_BITS / 8;
const LINK: usize = 240;
const MAX_TABLES: usize = 1 + (256 - LINK);

/// The five buffers for a single BF16 stream. See [`DFloat11Ref`] for their layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DFloat11 {
    pub luts: Vec<u8>,
    pub encoded_exponent: Vec<u8>,
    pub sign_mantissa: Vec<u8>,
    pub output_positions: Vec<u32>,
    pub gaps: Vec<u8>,
}

/// A DFloat11 stream borrowed from memory. Validate external buffers before
/// passing them to a device decoder. Host decoding includes this validation.
#[derive(Clone, Copy, Debug)]
pub struct DFloat11Ref<'a> {
    /// Flat rows of 256 bytes. The last row gives the bit length of each exponent.
    /// In the first three lookup levels, values 240..=255 link to row `256 - value`.
    pub luts: &'a [u8],
    /// Concatenated codewords with up to seven padding bits in the last byte.
    pub encoded_exponent: &'a [u8],
    /// Sign at bit 7, fraction in the low seven bits. The length is the BF16 count.
    pub sign_mantissa: &'a [u8],
    /// Index of the first value starting in each 4096-byte block, followed by the
    /// value count. Stored as little-endian u32s on disk.
    pub output_positions: &'a [u32],
    /// Five bits per eight exponent bytes, padded to whole blocks of 320 bytes.
    pub gaps: &'a [u8],
}

impl DFloat11 {
    /// Borrow all buffers without copying.
    pub fn as_ref(&self) -> DFloat11Ref<'_> {
        DFloat11Ref {
            luts: &self.luts,
            encoded_exponent: &self.encoded_exponent,
            sign_mantissa: &self.sign_mantissa,
            output_positions: &self.output_positions,
            gaps: &self.gaps,
        }
    }

    /// Bytes occupied by all five buffers.
    pub fn encoded_bytes(&self) -> usize {
        self.as_ref().encoded_bytes()
    }

    /// Check the prefix tables, the exponent stream and both restart indexes.
    pub fn validate(&self) -> Result<()> {
        self.as_ref().validate()
    }

    /// Reconstruct the BF16 bit patterns.
    pub fn decode(&self) -> Result<Vec<u16>> {
        self.as_ref().decode()
    }

    /// Reconstruct the BF16 bit patterns into a slice of exactly the original size.
    pub fn decode_into(&self, out: &mut [u16]) -> Result<()> {
        self.as_ref().decode_into(out)
    }
}

/// Huffman lengths with deterministic tie breaking. The remaining 16 exponents
/// share one escape prefix, so reserve one leaf for them when present.
fn lengths(hist: &[u32; 256]) -> [u8; 256] {
    let mut heap = BinaryHeap::new();
    for (i, &n) in hist[..LINK].iter().enumerate() {
        if n != 0 {
            heap.push(Reverse((n, i)));
        }
    }
    if hist[LINK..].iter().any(|&n| n != 0) {
        heap.push(Reverse((1, LINK)));
    }
    if heap.is_empty() {
        heap.push(Reverse((1, 0)));
    }
    let mut parent = [0; 2 * LINK + 1];
    let mut next = LINK + 1;
    while heap.len() > 1 {
        let Reverse((a, i)) = heap.pop().unwrap();
        let Reverse((b, j)) = heap.pop().unwrap();
        parent[i] = next;
        parent[j] = next;
        heap.push(Reverse((a + b, next)));
        next += 1;
    }
    let Reverse((_, root)) = heap.pop().unwrap();
    let mut lens = [0u8; 256];
    for i in 0..=LINK {
        if parent[i] != 0 || i == root {
            let mut j = i;
            while j != root {
                j = parent[j];
                lens[i] += 1;
            }
            // The decoder always consumes at least one bit.
            lens[i] = lens[i].max(1);
        }
    }
    // Only the fourth lookup level can return bytes 240..=255 literally.
    // Reserve a 24-bit prefix and use four additional bits for these symbols.
    // If the escape was deeper, first collapse the long tail as below.
    if lens[LINK] > 24 {
        collapse(&mut lens);
    }
    for i in LINK..256 {
        lens[i] = if hist[i] != 0 { 28 } else { 0 };
    }
    lens
}

/// A very deep or bushy tree can exceed the 32-bit code or 16-link limit.
/// Preserve the first page's short codes and fit all other ordinary exponents
/// into one secondary page. At most 240 of its 256 slots are needed.
fn collapse(lens: &mut [u8; 256]) {
    for n in &mut lens[..LINK] {
        if *n > 8 {
            *n = 16;
        }
    }
}

/// Canonical prefix codes in order of length, then exponent. Each full byte
/// before a leaf follows a link to another 256-entry page. The final byte
/// indexes all completions of the remaining (one to eight) bits.
fn codebook(lens: &[u8; 256]) -> Option<([u32; 256], Vec<u8>)> {
    let mut symbols: Vec<_> = lens.iter().enumerate().filter_map(|(i, &n)| (n > 0).then_some((n, i))).collect();
    symbols.sort_unstable();
    let mut codes = [0; 256];
    let mut luts = vec![0; 256];
    let mut filled = [0; MAX_TABLES];
    let (mut next, mut prev) = (0u64, 0u8);
    for (n, symbol) in symbols {
        if n > 32 {
            return None;
        }
        next <<= n - prev;
        let code = next as u32;
        codes[symbol] = code;
        next += 1;
        prev = n;
        let mut row = 0;
        let mut bits = n;
        while bits > 8 {
            bits -= 8;
            let col = (code >> bits) as u8 as usize;
            let slot = 256 * row + col;
            if filled[row] <= col {
                let child = luts.len() / 256;
                if child == MAX_TABLES {
                    return None;
                }
                luts[slot] = (256 - child) as u8;
                luts.resize(luts.len() + 256, 0);
                filled[row] = col + 1;
            }
            row = 256 - usize::from(luts[slot]);
        }
        let first = ((code << (8 - bits)) as u8) as usize;
        let end = first + (1 << (8 - bits));
        luts[256 * row + first..256 * row + end].fill(symbol as u8);
        filled[row] = end;
    }
    // Device threads can speculatively decode padding. Give every unused
    // slot a terminating lookup of nonzero length, as in the reference LUTs.
    for (page, n) in luts.as_chunks_mut::<256>().0.iter_mut().zip(filled) {
        let last = page[n - 1];
        page[n..].fill(last);
    }
    luts.extend_from_slice(lens);
    Some((codes, luts))
}

#[inline]
fn set_gap(gaps: &mut [u8], group: usize, gap: usize) {
    let at = GAP_BITS * group;
    let v = (gap as u16) << (11 - at % 8);
    gaps[at / 8] |= (v >> 8) as u8;
    // The low byte is zero when the field fits in the first byte.
    if let Some(next) = gaps.get_mut(at / 8 + 1) {
        *next |= v as u8;
    }
}

fn histogram(weights: &[u16]) -> [u32; 256] {
    // Repeated exponents dominate trained weights. Rotate among four
    // histograms so their counter increments can execute independently.
    let mut bins = [[0u32; 256]; 4];
    for (i, &w) in weights.iter().enumerate() {
        bins[i & 3][usize::from((w >> 7) as u8)] += 1;
    }
    std::array::from_fn(|i| bins.iter().map(|b| b[i]).sum::<u32>())
}

/// Compress BF16 bit patterns into the five DFloat11 buffers. The upstream
/// position index is 32-bit, so a stream can contain at most `u32::MAX` values.
/// For very small or high-entropy inputs the result may exceed the raw size.
pub fn encode(weights: &[u16]) -> Result<DFloat11> {
    encode_inner(weights, None)
}

/// Compress a tensor on the supplied pool, with the same five buffers as
/// [`encode`]. Small tensors and single-thread pools use the serial path.
pub fn encode_parallel(weights: &[u16], pool: &Pool) -> Result<DFloat11> {
    encode_inner(weights, Some(pool))
}

fn encode_inner(weights: &[u16], pool: Option<&Pool>) -> Result<DFloat11> {
    let count = u32::try_from(weights.len())?;
    // Amortize the per-job histogram and scheduling overhead.
    const MIN_CHUNK: usize = 65_536;
    let pool = pool.filter(|p| p.threads() > 1 && weights.len() >= 2 * MIN_CHUNK);
    let jobs = pool.map_or(1, |p| (p.threads() * 2).min(weights.len() / MIN_CHUNK));
    let step = weights.len() / jobs;
    let mut parts = Vec::new();
    // A single codebook for the entire tensor keeps tie breaking and
    // every codeword independent of the number of jobs.
    let hist = if let Some(pool) = pool {
        parts.resize_with(jobs, OnceLock::new);
        pool.run(jobs, &|i| {
            let end = if i + 1 == jobs { weights.len() } else { step * (i + 1) };
            parts[i].set(histogram(&weights[step * i..end])).unwrap();
        });
        std::array::from_fn(|j| parts.iter().map(|p| p.get().unwrap()[j]).sum())
    } else {
        histogram(weights)
    };
    let mut lens = lengths(&hist);
    let (codes, luts) = codebook(&lens).unwrap_or_else(|| {
        collapse(&mut lens);
        codebook(&lens).expect("one secondary page and a fourth-level escape fit")
    });
    let bit_count = |hist: &[u32; 256]| hist.iter().zip(lens).map(|(&n, len)| u64::from(n) * u64::from(len)).sum::<u64>();
    let nbits = usize::try_from(bit_count(&hist))?;
    let nbytes = nbits.div_ceil(8);
    let blocks = nbytes.div_ceil(BYTES_PER_BLOCK);
    let mut data = DFloat11 {
        luts,
        encoded_exponent: vec![0; nbytes],
        sign_mantissa: vec![0; weights.len()],
        output_positions: vec![0; blocks + 1],
        gaps: vec![0; blocks * GAP_BYTES],
    };
    data.output_positions[blocks] = count;
    let mut dst = Chunk {
        start: 0,
        first_group: 0,
        carry: (0, 0),
        exponents: &mut data.encoded_exponent,
        sign: &mut data.sign_mantissa,
        positions: &mut data.output_positions[..blocks],
        gaps: &mut data.gaps,
    };
    // Keep the length in the low byte of each left-aligned code (up
    // to 32 bits). One load fetches both.
    let mut words = [0u64; 256];
    for i in 0..256 {
        if lens[i] > 0 {
            words[i] = (u64::from(codes[i]) << (64 - lens[i])) | u64::from(lens[i]);
        }
    }
    if let Some(pool) = pool {
        // Eight decoder groups occupy exactly five bytes of packed
        // gaps. Round the histogram's bit count up to that boundary so
        // workers can write disjoint slices. The split moves at most 511
        // values even at one bit per value, well below MIN_CHUNK.
        let mut prefix = 0;
        let mut work = Vec::with_capacity(jobs);
        for (i, part) in parts[..jobs - 1].iter().enumerate() {
            prefix += bit_count(part.get().unwrap()) as usize;
            let end_group = prefix.div_ceil(8 * GROUP_BITS) * 8;
            let target = end_group * GROUP_BITS;
            let mut end = step * (i + 1);
            let mut at = prefix;
            let mut next = (0, 0);
            while at < target {
                let w = words[usize::from((weights[end] >> 7) as u8)];
                let n = usize::from(w as u8);
                if at + n > target {
                    next = ((w & !255) << (target - at), at + n - target);
                }
                at += n;
                end += 1;
            }
            work.push(Mutex::new(dst.take(end, end_group, next)));
        }
        // Each lock belongs to one job, giving exclusive access to its
        // own output slices without raw pointers or a second copy.
        work.push(Mutex::new(dst));
        pool.run(jobs, &|i| work[i].lock().unwrap().emit(weights, &words));
    } else {
        dst.emit(weights, &words);
    }
    Ok(data)
}

/// Disjoint ranges of the four outputs whose sizes vary with the tensor.
struct Chunk<'a> {
    /// First input index and first 64-bit group of this chunk.
    start: usize,
    first_group: usize,
    /// A split code's left-aligned suffix and its bit length.
    carry: (u64, usize),
    exponents: &'a mut [u8],
    sign: &'a mut [u8],
    positions: &'a mut [u32],
    gaps: &'a mut [u8],
}

impl<'a> Chunk<'a> {
    /// Each chunk owns the positions of all decoder blocks starting
    /// in its range of groups, even if it starts partway into a block.
    fn take(&mut self, end: usize, end_group: usize, next: (u64, usize)) -> Self {
        let count = end - self.start;
        let groups = end_group - self.first_group;
        let blocks = end_group.div_ceil(THREADS_PER_BLOCK) - self.first_group.div_ceil(THREADS_PER_BLOCK);
        Self {
            start: std::mem::replace(&mut self.start, end),
            first_group: std::mem::replace(&mut self.first_group, end_group),
            carry: std::mem::replace(&mut self.carry, next),
            exponents: self.exponents.split_off_mut(..groups * BYTES_PER_THREAD).unwrap(),
            sign: self.sign.split_off_mut(..count).unwrap(),
            positions: self.positions.split_off_mut(..blocks).unwrap(),
            gaps: self.gaps.split_off_mut(..groups / 8 * GAP_BITS).unwrap(),
        }
    }

    fn emit(&mut self, weights: &[u16], words: &[u64; 256]) {
        let start = self.start;
        let weights = &weights[start..start + self.sign.len()];
        if self.exponents.is_empty() {
            return;
        }
        for (s, &w) in self.sign.iter_mut().zip(weights) {
            *s = ((w >> 8) & 128 | (w & 127)) as u8;
        }
        let mut pending = self.carry;
        let mut group = 0;
        if self.first_group.is_multiple_of(THREADS_PER_BLOCK) {
            self.positions[0] = start as u32;
        }
        set_gap(self.gaps, 0, pending.1);
        // Fetch two independent pairs at once. The only missing
        // code, in an odd final pair, has zero length.
        let word = |w: u16| words[usize::from((w >> 7) as u8)];
        let (quads, tail) = weights.as_chunks::<4>();
        for (i, q) in quads.iter().enumerate() {
            let [a, b, c, d] = q.map(word);
            self.emit_pair(&mut group, &mut pending, 4 * i, a, b);
            self.emit_pair(&mut group, &mut pending, 4 * i + 2, c, d);
        }
        for (j, pair) in tail.chunks(2).enumerate() {
            let b = pair.get(1).copied().map_or(0, word);
            self.emit_pair(&mut group, &mut pending, 4 * quads.len() + 2 * j, word(pair[0]), b);
        }
        // A nonfinal chunk can end mid-code. Its remainder is already
        // carried by the next chunk.
        let tail = &mut self.exponents[group * BYTES_PER_THREAD..];
        tail.copy_from_slice(&pending.0.to_be_bytes()[..tail.len()]);
    }

    /// Two codes fit in 64 bits and can cross at most one group boundary.
    #[inline(always)]
    fn emit_pair(&mut self, group: &mut usize, pending: &mut (u64, usize), i: usize, a: u64, b: u64) {
        let (bits, used) = pending;
        let la = usize::from(a as u8);
        let lb = usize::from(b as u8);
        let code = (a & !255) | ((b & !255) >> la);
        let mid = *used + la;
        let end = mid + lb;
        *bits |= code >> *used;
        if end >= GROUP_BITS {
            let pos = *group * BYTES_PER_THREAD;
            self.exponents[pos..pos + BYTES_PER_THREAD].copy_from_slice(&bits.to_be_bytes());
            // A shift of 64 leaves an empty buffer (two 32-bit codes).
            *bits = code.checked_shl((GROUP_BITS - *used) as u32).unwrap_or(0);
            *group += 1;
            if *group < self.exponents.len().div_ceil(BYTES_PER_THREAD) {
                // An exact boundary after the first code starts the next
                // group at the second code, with zero bits to skip.
                let (jump, next) = if mid >= GROUP_BITS { (mid, i + 1) } else { (end, i + 2) };
                set_gap(self.gaps, *group, jump % GROUP_BITS);
                if (self.first_group + *group).is_multiple_of(THREADS_PER_BLOCK) {
                    // The first block start in a chunk is always in its
                    // first THREADS_PER_BLOCK groups.
                    self.positions[*group / THREADS_PER_BLOCK] = (self.start + next) as u32;
                }
            }
        }
        *used = end % GROUP_BITS;
    }
}

#[inline]
fn gap(gaps: &[u8], group: usize) -> usize {
    let at = GAP_BITS * group;
    let i = at / 8;
    let v = u16::from_be_bytes([gaps[i], gaps.get(i + 1).copied().unwrap_or(0)]);
    usize::from((v >> (11 - at % 8)) & 31)
}

/// Check every reachable lookup, including the slots a device thread could
/// read after the final code. Combine the symbol and length into a single
/// host lookup. Links have zero length and store the target page instead.
fn decoder(luts: &[u8]) -> Result<Vec<u16>> {
    let (rows, tail) = luts.as_chunks::<256>();
    ensure!(
        tail.is_empty() && (2..=MAX_TABLES + 1).contains(&rows.len()),
        "invalid DFloat11 LUT dimensions"
    );
    let (lens, pages) = rows.split_last().unwrap();
    let mut depths = [0; MAX_TABLES];
    depths[0] = 1;
    let mut entries = vec![0; pages.len() * 256];
    for level in 1..=4 {
        for (r, page) in pages.iter().enumerate() {
            if depths[r] != level {
                continue;
            }
            for (col, &v) in page.iter().enumerate() {
                let symbol = usize::from(v);
                entries[r * 256 + col] = if level < 4 && symbol >= LINK {
                    let target = 256 - symbol;
                    ensure!(target < pages.len(), "DFloat11 LUT link out of range in row {r}");
                    ensure!(
                        depths[target] == 0 || depths[target] == level + 1,
                        "inconsistent DFloat11 LUT link in row {r}"
                    );
                    depths[target] = level + 1;
                    target as u16
                } else {
                    let n = lens[symbol];
                    // The reference fills unused EOF slots with the preceding
                    // exponent, including across page boundaries. Its nonzero
                    // length keeps speculative padding reads safe. Flag a
                    // wrong-depth or ambiguous prefix if the stream uses it.
                    ensure!((1..=32).contains(&n), "invalid DFloat11 code length {n} at level {level}");
                    let mask = (1 << (n.next_multiple_of(8) - n)) - 1;
                    if n.div_ceil(8) != level || !page[col & !mask..=col | mask].iter().all(|&x| x == v) {
                        u16::MAX
                    } else {
                        u16::from(n) << 8 | u16::from(v)
                    }
                };
            }
        }
    }
    ensure!(!depths[..pages.len()].contains(&0), "unreachable DFloat11 lookup table");
    Ok(entries)
}

// The common 2- to 4-bit exponents can be read several at a time.
// A 12-bit index gives a 32 KiB table, built only for large inputs.
const LOOK: usize = 12;

#[derive(Clone, Copy, Default)]
struct Run {
    exp: [u8; 4],
    /// Bit j marks the last bit of a code at position j in the prefix.
    ends: u16,
    bits: u8,
    count: u8,
}

/// The complete codes covered by each prefix, up to four. Stop at any
/// code that needs a second lookup or cannot fit in the remaining bits.
fn short_runs(root: &[u16]) -> Vec<Run> {
    let mut runs = vec![Run::default(); 1 << LOOK];
    for (prefix, r) in runs.iter_mut().enumerate() {
        let mut word = (prefix as u32) << (32 - LOOK);
        for j in 0..4 {
            let entry = root[(word >> 24) as usize];
            let n = (entry >> 8) as u8;
            if n == 0 || usize::from(n) + usize::from(r.bits) > LOOK {
                break;
            }
            r.exp[j] = entry as u8;
            r.bits += n;
            r.count += 1;
            r.ends |= 1 << (r.bits - 1);
            word <<= n;
        }
    }
    runs
}

// Keep several blocks per job to amortize scheduling, with one shared
// prefix table for the entire tensor.
const MIN_DECODE: usize = 32_768;

#[inline]
fn read_word(src: &mut &[u8]) -> u64 {
    let word = if let Some((word, rest)) = src.split_first_chunk::<4>() {
        *src = rest;
        *word
    } else {
        let mut last = [0u8; 4];
        last[..src.len()].copy_from_slice(src);
        *src = &[];
        last
    };
    u64::from(u32::from_be_bytes(word))
}

impl DFloat11Ref<'_> {
    /// Bytes occupied by all five buffers.
    pub fn encoded_bytes(&self) -> usize {
        self.luts.len() + self.encoded_exponent.len() + self.sign_mantissa.len() + 4 * self.output_positions.len() + self.gaps.len()
    }

    /// Check the prefix tables, the exponent stream and both restart indexes.
    /// The format has no checksum and cannot detect all content changes.
    pub fn validate(&self) -> Result<()> {
        self.read(None, None)
    }

    /// Reconstruct the BF16 bit patterns.
    pub fn decode(&self) -> Result<Vec<u16>> {
        let mut out = vec![0; self.sign_mantissa.len()];
        self.decode_into(&mut out)?;
        Ok(out)
    }

    /// Reconstruct the BF16 bit patterns into a slice of exactly the original
    /// size. An invalid input can leave a partially written destination.
    pub fn decode_into(&self, out: &mut [u16]) -> Result<()> {
        self.read(Some(out), None)
    }

    /// Checkpoint loading and verification share the CPU pool. Standalone
    /// codec calls and small streams need no worker threads.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    pub(crate) fn read_checkpoint(&self, out: Option<&mut [u16]>) -> Result<()> {
        let pool = (self.sign_mantissa.len() >= 2 * MIN_DECODE).then(crate::pool::get);
        self.read(out, pool)
    }

    fn read(&self, mut out: Option<&mut [u16]>, pool: Option<&Pool>) -> Result<()> {
        let count = self.sign_mantissa.len();
        ensure!(out.as_ref().is_none_or(|v| v.len() == count), "DFloat11 output length mismatch");
        let bytes = self.encoded_exponent.len();
        let blocks = bytes.div_ceil(BYTES_PER_BLOCK);
        let groups = bytes.div_ceil(BYTES_PER_THREAD);
        let positions = self.output_positions;
        ensure!(bytes <= (usize::MAX - 32) / 8 && count <= bytes * 8, "invalid DFloat11 stream size");
        ensure!(
            positions.len() == blocks + 1 && positions[0] == 0 && positions[blocks] == u32::try_from(count)?,
            "invalid DFloat11 output positions"
        );
        ensure!(self.gaps.len() == blocks * GAP_BYTES, "invalid DFloat11 gaps size");
        if blocks != 0 {
            ensure!(gap(self.gaps, 0) == 0, "invalid first DFloat11 gap");
        }
        for i in groups..blocks * THREADS_PER_BLOCK {
            ensure!(gap(self.gaps, i) == 0, "invalid DFloat11 gap padding");
        }
        let table = decoder(self.luts)?;
        let fast = if count >= 32768 && bytes < count {
            short_runs(&table)
        } else {
            Vec::new()
        };
        let run = |bits, values: Range<usize>, dst: Option<&mut [u16]>| {
            let Some(dst) = dst else {
                return self.walk(&table, &fast, bits, values, |_, _| {});
            };
            let sign = &self.sign_mantissa[values.clone()];
            self.walk(&table, &fast, bits, values, |i, exp| {
                // A short run advances only by its actual length. The next
                // store replaces excess lanes, never across a worker boundary.
                if i + 4 <= dst.len() {
                    let sign = &sign[i..i + 4];
                    let dst = &mut dst[i..i + 4];
                    for j in 0..4 {
                        let sm = u16::from(sign[j]);
                        dst[j] = (sm & 128) << 8 | u16::from(exp[j]) << 7 | (sm & 127);
                    }
                } else {
                    let sm = u16::from(sign[i]);
                    dst[i] = (sm & 128) << 8 | u16::from(exp[0]) << 7 | (sm & 127);
                }
            })
        };
        let Some(pool) = pool.filter(|p| p.threads() > 1 && count >= 2 * MIN_DECODE) else {
            return run(0..bytes * 8, 0..count, out);
        };

        // Split on indexed block starts. Bound every untrusted output
        // position before splitting the destination into disjoint slices.
        let jobs = (2 * pool.threads()).min(count / MIN_DECODE);
        let step = blocks.div_ceil(jobs);
        let mut work = Vec::with_capacity(jobs);
        let (mut start, mut bit) = (0, 0);
        for first in (0..blocks).step_by(step) {
            let last = (first + step).min(blocks);
            let end = if last == blocks { count } else { positions[last] as usize };
            ensure!(start < end && end <= count, "invalid DFloat11 output range");
            // Capture each restart once for both neighbours. The preceding
            // worker must end at the exact bit where its successor starts.
            let next = if end == count {
                bytes * 8
            } else {
                let group = last * THREADS_PER_BLOCK;
                let next = group * GROUP_BITS + gap(self.gaps, group);
                ensure!(next < bytes * 8, "invalid DFloat11 bit range");
                next
            };
            let dst = out.take().map(|rest| {
                let (head, tail) = rest.split_at_mut(end - start);
                out = Some(tail);
                head
            });
            work.push((bit..next, start..end, Mutex::new(dst)));
            (start, bit) = (end, next);
            // The final code can spill into an otherwise empty block.
            if end == count {
                break;
            }
        }
        let error = OnceLock::new();
        pool.run(work.len(), &|i| {
            let (bits, values, dst) = &work[i];
            if let Err(e) = run(bits.clone(), values.clone(), dst.lock().unwrap().take()) {
                error.get_or_init(|| e);
            }
        });
        error.into_inner().map_or(Ok(()), Err)
    }

    fn walk(
        &self,
        table: &[u16],
        fast: &[Run],
        bits: Range<usize>,
        values: Range<usize>,
        mut put: impl FnMut(usize, [u8; 4]),
    ) -> Result<()> {
        let count = self.sign_mantissa.len();
        let bytes = self.encoded_exponent.len();
        let groups = bytes.div_ceil(BYTES_PER_THREAD);
        let positions = self.output_positions;
        let skip = bits.start % 8;
        let mut src = &self.encoded_exponent[bits.start / 8..];
        let mut buffer = read_word(&mut src) << (32 + skip);
        let mut pending = 32 - skip as u8;
        let mut total = bits.start;
        let mut i = values.start;
        while i < values.end {
            if pending < 32 {
                buffer |= read_word(&mut src) << (32 - pending);
                pending += 32;
            }
            let mut run = fast.get((buffer >> (64 - LOOK)) as usize).copied().unwrap_or_default();
            if run.count == 0 || i + 4 > values.end {
                let mut entry = table[(buffer >> 56) as usize];
                for shift in [48, 40, 32] {
                    if entry >= 256 {
                        break;
                    }
                    entry = table[usize::from(entry) * 256 + usize::from((buffer >> shift) as u8)];
                }
                ensure!(entry != u16::MAX, "ambiguous DFloat11 prefix at value {i}");
                run.count = 1;
                run.bits = (entry >> 8) as u8;
                run.exp[0] = entry as u8;
            }
            let n = run.bits;
            let end = total + usize::from(n);
            ensure!(end <= bytes * 8, "truncated DFloat11 code at value {i}");
            if end / GROUP_BITS != total / GROUP_BITS && end / GROUP_BITS < groups {
                let group = end / GROUP_BITS;
                let skip = gap(self.gaps, group);
                // A run can cross a group boundary in the middle of a
                // code. The first code ending on or past the boundary
                // gives the skip and the output index of the next group.
                let (jump, next) = if run.count == 1 {
                    (end % GROUP_BITS, i + 1)
                } else {
                    let before = GROUP_BITS - 1 - total % GROUP_BITS;
                    let jump = (run.ends >> before).trailing_zeros() as usize;
                    let earlier = (run.ends & ((1 << before) - 1)).count_ones() as usize;
                    (jump, i + earlier + 1)
                };
                // In the reference encoder a byte-aligned last code ending
                // in the next group can leave that empty group's gap at zero.
                let empty = next == count && end == bytes * 8 && skip == 0;
                ensure!(skip == jump || empty, "invalid DFloat11 gap at group {group}");
                if group.is_multiple_of(THREADS_PER_BLOCK) {
                    ensure!(
                        positions[group / THREADS_PER_BLOCK] as usize == next,
                        "invalid DFloat11 position at group {group}"
                    );
                }
            }
            put(i - values.start, run.exp);
            i += usize::from(run.count);
            total = end;
            pending -= n;
            buffer <<= n;
        }
        if values.end == count {
            ensure!(total.div_ceil(8) == bytes, "trailing DFloat11 exponent bytes");
        } else {
            ensure!(total == bits.end, "invalid DFloat11 restart at value {i}");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip(words: &[u16]) -> DFloat11 {
        let data = encode(words).unwrap();
        data.validate().unwrap();
        assert_eq!(data.decode().unwrap(), words);
        let mut out = vec![0xdeadu16; words.len()];
        data.as_ref().decode_into(&mut out).unwrap();
        assert_eq!(out, words);
        data
    }

    #[test]
    fn parallel_encoding_is_byte_identical() {
        let pool = Pool::new(3);
        // Two histogram chunks. Split a 28-bit escape after its first
        // bit, both within a decoder block and exactly at a block start.
        for group in [2 * THREADS_PER_BLOCK + 8, 3 * THREADS_PER_BLOCK] {
            let first = group * GROUP_BITS - 1;
            let mut split = vec![0; 2 * first];
            split[first] = 0xffff;
            let expected = encode(&split).unwrap();
            assert_eq!(gap(&expected.gaps, group), 27);
            assert_eq!(encode_parallel(&split, &pool).unwrap(), expected);
        }

        // Exact boundaries, all BF16 patterns, uneven final chunks and
        // the fallback for small tensors.
        let words: Vec<_> = (0..=u16::MAX).cycle().take(7 * 65_536 + 31).collect();
        for input in [&[][..], &words[..13], &vec![0; 2 * 65_536], &words] {
            assert_eq!(encode_parallel(input, &pool).unwrap(), encode(input).unwrap());
        }
    }

    #[test]
    fn parallel_read_checks_worker_boundaries() {
        let pool = Pool::new(3);
        let check = |data: &DFloat11, words: &[u16]| {
            let mut dst = vec![0x5a5a; words.len() + 2];
            data.as_ref().read(None, Some(&pool)).unwrap();
            data.as_ref().read(Some(&mut dst[1..=words.len()]), Some(&pool)).unwrap();
            assert_eq!(&dst[1..=words.len()], words);
            assert_eq!([dst[0], dst[words.len() + 1]], [0x5a5a; 2]);
        };
        let words: Vec<_> = (0..=u16::MAX).cycle().take(7 * MIN_DECODE + 31).collect();
        for n in [13, 2 * MIN_DECODE - 1, 2 * MIN_DECODE, 2 * MIN_DECODE + 1, words.len()] {
            check(&encode(&words[..n]).unwrap(), &words[..n]);
        }

        // Split after the first bit of a 28-bit code. The worker ending
        // here validates the restart used by the next worker.
        let mut words = vec![0; 4 * 32768];
        words[65535] = 0xffff;
        let data = encode(&words).unwrap();
        assert_eq!(gap(&data.gaps, 2 * THREADS_PER_BLOCK), 27);
        check(&data, &words);
        for change in [
            (|d: &mut DFloat11| d.output_positions[2] -= 1) as fn(&mut DFloat11),
            |d| d.output_positions[2] += 1,
            |d| d.output_positions[2] = u32::MAX,
            |d| d.output_positions[4] = 1,
            |d| d.gaps[2 * GAP_BYTES] ^= 8,
            |d| d.encoded_exponent.truncate(d.encoded_exponent.len() - 1),
        ] {
            let mut bad = data.clone();
            change(&mut bad);
            assert!(bad.as_ref().read(None, Some(&pool)).is_err());
            assert!(bad.as_ref().read(Some(&mut words), Some(&pool)).is_err());
        }

        // The final code can cross into an empty block whose gap the
        // upstream encoder leaves at zero when the end is byte-aligned.
        let mut words = vec![0; 4 * 32768 - 3];
        *words.last_mut().unwrap() = 0xffff;
        let mut data = encode(&words).unwrap();
        assert_eq!(gap(&data.gaps, 4 * THREADS_PER_BLOCK), 24);
        data.gaps[4 * GAP_BYTES] = 0;
        check(&data, &words);
    }

    #[test]
    fn all_bf16_patterns() {
        let words = (0..=u16::MAX).collect::<Vec<_>>();
        let data = round_trip(&words);
        assert_eq!(data, encode(&words).unwrap());
        for (&sm, &w) in data.sign_mantissa.iter().zip(&words) {
            assert_eq!(sm, ((w >> 8) as u8 & 128) | (w as u8 & 127));
        }
    }

    #[test]
    fn empty_constant_and_skewed() {
        for n in [0, 1, 7, 8, 9, 63, 64, 65, 32767, 32768, 32769] {
            let data = round_trip(&vec![0x8000; n]);
            assert_eq!(data.encoded_exponent.len(), n.div_ceil(8));
            assert_eq!(data.output_positions.len(), n.div_ceil(32768) + 1);
        }
        round_trip(&[0x7f80, 0xff80, 0xffff, 0x7f81, 0xffc0]);
        // Many infrequent exponents require more than 16 secondary pages
        // in the original Huffman tree. The short head still compresses.
        let mut words = vec![0u16; 65536];
        words.extend((0..=255).map(|v| v << 7));
        let data = round_trip(&words);
        assert!(data.encoded_bytes() < words.len() * 3 / 2);
    }

    #[test]
    fn long_codes_and_empty_last_block() {
        // A Fibonacci frequency distribution can need codes wider
        // than a 32-bit lookup. Exercise the bounded fallback without
        // allocating the corresponding number of values.
        let mut hist = [0u32; 256];
        hist[0] = 1;
        hist[1] = 1;
        for i in 2..39 {
            hist[i] = hist[i - 1] + hist[i - 2];
        }
        let mut lens = lengths(&hist);
        assert!(lens.iter().any(|&n| n > 32));
        assert!(codebook(&lens).is_none());
        collapse(&mut lens);
        let (_, luts) = codebook(&lens).unwrap();
        decoder(&luts).unwrap();

        // The last 28-bit code starts before a block boundary but is
        // the only code with any bits in the final block.
        let mut words = vec![0u16; 32767];
        words.push(0xff81);
        let data = round_trip(&words);
        assert_eq!(data.output_positions, [0, 32768, 32768]);
        assert_eq!(gap(&data.gaps, 512), 27);
    }

    #[test]
    fn random_values_across_groups_and_blocks() {
        let mut s = 123u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 48) as u16
        };
        for n in [19, 127, 4095, 8192, 32768, 100003] {
            let words: Vec<_> = (0..n)
                .map(|i| {
                    let w = next();
                    if i % 35 == 0 {
                        w
                    } else {
                        (w & 0x807f) | ((127 - next().leading_zeros() as u16) << 7)
                    }
                })
                .collect();
            round_trip(&words);
        }
    }

    // Produced by LeanModels/DFloat11 45773388's get_luts and encode
    // with the indicated synthetic code lengths and a 26-bit EOF. Each
    // deeper code starts with all ones up to the next byte boundary.
    fn reference() -> DFloat11 {
        let mut luts = vec![0; 5 * 256];
        luts[..128].fill(127);
        luts[128..192].fill(126);
        luts[192..254].fill(128);
        luts[254] = 109;
        luts[255] = 255;
        luts[256..511].fill(111);
        luts[511] = 254;
        luts[512..767].fill(122);
        luts[767] = 253;
        luts[768..896].fill(239);
        luts[896..1024].fill(255);
        for (e, n) in [(127, 1), (126, 2), (128, 3), (109, 8), (111, 9), (122, 17), (239, 25), (255, 26)] {
            luts[1024 + e] = n;
        }
        let mut gaps = vec![0; 320];
        gaps[..3].copy_from_slice(&[0, 64, 224]);
        DFloat11 {
            luts,
            encoded_exponent: vec![
                91, 251, 253, 255, 254, 255, 255, 255, 127, 255, 255, 223, 223, 255, 255, 244, 255, 255, 127, 255, 255, 191, 207, 255, 255,
                250, 255, 255, 255, 111,
            ],
            sign_mantissa: (0..20).map(|i| (53 * i) as u8).collect(),
            output_positions: vec![0, 20],
            gaps,
        }
    }

    #[test]
    fn reads_reference_four_level_stream() {
        let data = reference();
        let exponents = [
            127, 126, 128, 109, 111, 122, 239, 255, 109, 255, 126, 127, 122, 239, 111, 127, 255, 126, 239, 128,
        ];
        let out = data.decode().unwrap();
        for (i, &w) in out.iter().enumerate() {
            assert_eq!((w >> 7) as u8, exponents[i]);
            assert_eq!((w >> 15) as u8, data.sign_mantissa[i] >> 7);
            assert_eq!(w as u8 & 127, data.sign_mantissa[i] & 127);
        }
    }

    // A 3-bit code starts one bit before the 4096-byte boundary. The
    // next block skips both remaining bits and starts at value 32768.
    // Reference encode uses codewords 0, 10, 110, 111 for 127..=130.
    #[test]
    fn writes_reference_block_boundary() {
        let mut words = vec![127u16 << 7; 32767];
        words.extend([129, 128, 128, 128, 128, 130, 130].map(|e| e << 7));
        let data = round_trip(&words);
        assert_eq!(data.encoded_exponent.len(), 4098);
        assert_eq!(&data.encoded_exponent[..4095], &[0; 4095]);
        assert_eq!(&data.encoded_exponent[4095..], &[1, 170, 191]);
        assert_eq!(data.output_positions, [0, 32768, 32774]);
        let mut expected = [0; 640];
        expected[320] = 16;
        assert_eq!(data.gaps, expected);
        assert_eq!(data.sign_mantissa, vec![0; words.len()]);
        assert_eq!(data.luts.len(), 512);
        assert_eq!(&data.luts[383..387], &[1, 2, 3, 3]);
        let mut bad = data;
        bad.output_positions[1] += 1;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn check_every_restart() {
        // Independent bit-by-bit reader starting each thread at its gap.
        // Exercise a mixture of short codes and fourth-level escapes.
        let mut words = vec![0u16; 32767];
        words.push(0xffc1);
        for i in 0..70000 {
            let n = (i as u16).leading_zeros() as u16;
            words.push(if i % 17 == 0 { 0xff80 } else { n << 7 });
        }
        let data = round_trip(&words);
        let mut value = 0;
        let mut end = 0;
        let pages = data.luts.as_chunks::<256>().0;
        for g in 0..data.encoded_exponent.len().div_ceil(8) {
            let bit = |v: &[u8], j: usize| v.get(j / 8).copied().unwrap_or(0) >> (7 - j % 8) & 1;
            let skip = (5 * g..5 * g + 5).fold(0, |acc, j| acc * 2 + usize::from(bit(&data.gaps, j)));
            let mut at = 64 * g + skip;
            assert_eq!(at, end);
            if g % 512 == 0 {
                assert_eq!(data.output_positions[g / 512] as usize, value);
            }
            while at < 64 * (g + 1) && value < words.len() {
                let mut row = 0;
                for level in 0..4 {
                    let start = at + level * 8;
                    let index = (start..start + 8).fold(0, |acc, j| acc * 2 + usize::from(bit(&data.encoded_exponent, j)));
                    let sym = pages[row][index];
                    if sym < 240 || level == 3 {
                        assert_eq!(sym, (words[value] >> 7) as u8);
                        value += 1;
                        at += usize::from(pages.last().unwrap()[usize::from(sym)]);
                        break;
                    }
                    row = 256 - usize::from(sym);
                }
            }
            end = at;
        }
        assert_eq!(value, words.len());
        assert_eq!(end.div_ceil(8), data.encoded_exponent.len());
    }

    #[test]
    fn unused_eof_can_repeat_the_previous_page() {
        // Qwen3-4B-DF11 has this layout in eight layers. This smaller
        // example has its EOF at the start of the second lookup level.
        let mut luts = vec![0; 3 * 256];
        luts[..256].fill(128);
        luts[0] = 255;
        luts[256..384].fill(128); // EOF inherits the previous page's last entry
        luts[384..512].fill(127);
        luts[512 + 128] = 8;
        luts[512 + 127] = 9;
        let mut data = DFloat11 {
            luts,
            encoded_exponent: vec![0, 128],
            sign_mantissa: vec![0],
            output_positions: vec![0, 1],
            gaps: vec![0; 320],
        };
        assert_eq!(data.decode().unwrap(), [127 << 7]);
        data.encoded_exponent[1] = 0;
        assert!(data.validate().is_err());
    }

    #[test]
    fn invalid_metadata_and_bitstreams_fail() {
        let good = reference();
        assert!(good.decode_into(&mut [0u16; 19]).is_err());
        for change in [
            (|d: &mut DFloat11| d.luts.clear()) as fn(&mut DFloat11),
            |d| d.luts.truncate(1023),
            |d| d.luts[255] = 240,
            |d| d.luts[511] = 255,
            |d| d.luts[1024 + 127] = 0,
            |d| d.luts[1024 + 255] = 33,
            |d| d.luts[1] = 126,
            |d| d.encoded_exponent.truncate(29),
            |d| d.encoded_exponent.push(0),
            |d| d.sign_mantissa.clear(),
            |d| d.gaps.truncate(319),
            |d| d.gaps[1] ^= 128,
            |d| d.gaps[319] = 1,
            |d| d.output_positions[0] = 1,
            |d| d.output_positions[1] = 21,
            |d| d.output_positions.clear(),
        ] {
            let mut data = good.clone();
            change(&mut data);
            assert!(data.validate().is_err());
            assert!(data.decode().is_err());
        }
    }
}
