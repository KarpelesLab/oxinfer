//! Malformed, truncated or hostile weight, tokenizer and config files: every one must give an
//! error, never a panic, an out-of-bounds read, an allocation the file's own size does not
//! account for, or a hang.
//!
//! Each test crafts one bad input.

use oxinfer::gguf;
use oxinfer::safetensors::{ModelFiles, SafeTensors};
use oxinfer::tokenizer::Tokenizer;
use serde_json::{Value, json};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------------------------
// Allocation accounting: the bytes the measuring thread has live, and their peak.

struct Counting;

thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static LIVE: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
}

fn note(delta: isize) {
    let _ = TRACK.try_with(|t| {
        if t.get() {
            let _ = LIVE.try_with(|l| {
                let v = l.get() + delta;
                l.set(v);
                let _ = PEAK.try_with(|p| p.set(p.get().max(v)));
            });
        }
    });
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note(l.size() as isize);
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        note(l.size() as isize);
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        note(-(l.size() as isize));
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        note(new as isize - l.size() as isize);
        unsafe { System.realloc(p, l, new) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

/// Runs `f`, returning its result (None when it panicked) and the peak of the bytes this thread
/// allocated meanwhile.
fn measured<T>(f: impl FnOnce() -> T) -> (Option<T>, usize) {
    LIVE.with(|l| l.set(0));
    PEAK.with(|p| p.set(0));
    TRACK.with(|t| t.set(true));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    TRACK.with(|t| t.set(false));
    (r.ok(), PEAK.with(|p| p.get()).max(0) as usize)
}

/// The most a parser may allocate for an input of `len` bytes.
fn budget(len: usize) -> usize {
    (64 << 20) + 64 * len
}

/// Asserts that `f` does not panic and stays within the allocation budget of `len` input bytes;
/// returns its result.
#[track_caller]
fn bounded<T>(what: &str, len: usize, f: impl FnOnce() -> T) -> T {
    let (r, peak) = measured(f);
    let r = r.unwrap_or_else(|| panic!("{what}: panicked"));
    assert!(peak <= budget(len), "{what}: allocated {peak} bytes for {len} input bytes");
    r
}

fn scratch(name: &str) -> PathBuf {
    // (Unique per call: the tests run in parallel and each path goes when its thread ends.)
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let d = oxinfer::testdir::path(&format!("{name}-{n}"));
    std::fs::create_dir_all(&d).unwrap();
    d
}

// ---------------------------------------------------------------------------------------------
// GGUF

fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

/// A small valid Llama GGUF with a byte-level BPE vocabulary: the targeted tests' base and one
/// of the fuzzer's seeds.
fn llama_gguf() -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend(3u64.to_le_bytes()); // tensors
    b.extend(11u64.to_le_bytes()); // kv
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
    put_str(&mut b, "tokenizer.ggml.model");
    b.extend(8u32.to_le_bytes());
    put_str(&mut b, "gpt2");
    put_str(&mut b, "tokenizer.ggml.pre");
    b.extend(8u32.to_le_bytes());
    put_str(&mut b, "llama-bpe");
    let tokens = ["a", "b", "c", "ab", "abc", "Ġ", "<|eot|>", "x", "y", "z"];
    put_str(&mut b, "tokenizer.ggml.tokens");
    b.extend(9u32.to_le_bytes());
    b.extend(8u32.to_le_bytes());
    b.extend((tokens.len() as u64).to_le_bytes());
    for t in tokens {
        put_str(&mut b, t);
    }
    put_str(&mut b, "tokenizer.ggml.token_type");
    b.extend(9u32.to_le_bytes());
    b.extend(5u32.to_le_bytes());
    b.extend((tokens.len() as u64).to_le_bytes());
    for t in tokens {
        b.extend((if t.starts_with("<|") { 3i32 } else { 1 }).to_le_bytes());
    }
    put_str(&mut b, "tokenizer.ggml.merges");
    b.extend(9u32.to_le_bytes());
    b.extend(8u32.to_le_bytes());
    b.extend(2u64.to_le_bytes());
    put_str(&mut b, "a b");
    put_str(&mut b, "ab c");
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
    b
}

/// Everything a loader reads of a GGUF header; errors are fine.
fn use_gguf(b: &[u8]) {
    let _ = gguf::parse_meta_prefix(b);
    let Ok(h) = gguf::parse_header(b, b.len()) else { return };
    let _ = h.model_type();
    let _ = h.n_layers();
    let _ = h.config_json();
    let _ = h.eos_ids();
    let _ = h.chat_template();
    let _ = gguf::scalar_metadata(&h);
    let _ = gguf::hf_tensors(&h);
    if let Ok(t) = h.tokenizer() {
        use_tokenizer(&t);
    }
}

/// Opens `path` as a checkpoint file and reads every tensor every way that applies.
fn use_weights(path: &Path, in_memory: bool) {
    let Ok(f) = ModelFiles::open_file(path, in_memory) else { return };
    let mut names: Vec<String> = f.names().cloned().collect();
    names.sort();
    for n in names {
        let _ = f.info(&n).map(|i| (i.dtype.clone(), i.shape.clone()));
        let _ = f.bytes(&n);
        let _ = f.f32(&n);
        let _ = f.bf16(&n);
    }
}

/// Encodes and decodes with a tokenizer that loaded.
fn use_tokenizer(t: &Tokenizer) {
    for s in [
        "",
        "abc abc",
        "héllo wörld 123456 <|eot|> [INST] \u{2581}x",
        "\u{0}\u{ffff}\u{10ffff}",
    ] {
        if let Ok(e) = t.encode(s, true) {
            let _ = t.decode(e.get_ids(), false);
            let _ = t.decode(e.get_ids(), true);
        }
    }
    let n = t.get_vocab_size(true) as u32;
    let ids: Vec<u32> = (0..n.min(4096) + 3).chain([u32::MAX, u32::MAX - 1]).collect();
    let _ = t.decode(&ids, false);
    let mut s = t.decode_stream(false);
    for &id in &ids {
        let _ = s.step(id);
    }
}

fn gguf_err(b: &[u8]) -> String {
    let r = bounded("parse_header", b.len(), || gguf::parse_header(b, b.len()));
    match r {
        Ok(_) => panic!("a damaged header parsed"),
        Err(e) => format!("{e:#}"),
    }
}

/// The offset of the `n_tensors` / `n_kv` counts and of the first key.
const COUNTS: usize = 8;

#[test]
fn gguf_base_fixture_parses() {
    let b = llama_gguf();
    let h = gguf::parse_header(&b[..], b.len()).unwrap();
    assert_eq!(h.tensors.len(), 3);
    let t = h.tokenizer().unwrap();
    assert_eq!(t.encode("abc", false).unwrap().get_ids(), [4]);
}

#[test]
fn gguf_truncated_anywhere_is_an_error() {
    let b = llama_gguf();
    let header_end = gguf::parse_header(&b[..], b.len())
        .unwrap()
        .tensors
        .iter()
        .map(|t| t.start)
        .min()
        .unwrap();
    for n in 0..header_end {
        let cut = &b[..n];
        bounded("truncated header", n, || {
            assert!(gguf::parse_header(cut, cut.len()).is_err(), "cut at {n}");
            let _ = gguf::parse_meta_prefix(cut);
        });
    }
    // Whole header, data cut short: the tensors past the end are refused.
    let e = gguf_err(&b[..b.len() - 1]);
    assert!(e.contains("past the end"), "{e}");
}

#[test]
fn gguf_huge_counts_do_not_allocate() {
    for (at, what) in [(COUNTS, "tensors"), (COUNTS + 8, "kv")] {
        for n in [1u64 << 32, (1 << 32) - 1, 1 << 31, u64::MAX] {
            let mut b = llama_gguf();
            b[at..at + 8].copy_from_slice(&n.to_le_bytes());
            let e = gguf_err(&b);
            assert!(!e.is_empty(), "{what} {n}");
        }
    }
}

#[test]
fn gguf_huge_string_lengths_do_not_allocate() {
    // The first key's length, then the architecture string's.
    let first_key = COUNTS + 16;
    let arch_len = first_key + 8 + "general.architecture".len() + 4;
    for at in [first_key, arch_len] {
        for n in [1u64 << 32, (1 << 32) - 1, 1 << 31, 1 << 30] {
            let mut b = llama_gguf();
            b[at..at + 8].copy_from_slice(&n.to_le_bytes());
            let e = gguf_err(&b);
            assert!(e.contains("truncated") || e.contains("implausible"), "{e}");
            bounded("meta prefix", b.len(), || gguf::parse_meta_prefix(&b).map(|_| ()).unwrap_or(()));
        }
    }
}

/// A file with one metadata value (`kv`: key, type, encoded value) and no tensors.
fn meta_only(kv: &[(&str, u32, Vec<u8>)]) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    b.extend((kv.len() as u64).to_le_bytes());
    for (k, t, v) in kv {
        put_str(&mut b, k);
        b.extend(t.to_le_bytes());
        b.extend(v);
    }
    b
}

#[test]
fn gguf_nested_arrays_are_bounded() {
    // Arrays of arrays a million deep: one stack frame each before the fix.
    let depth = 1_000_000;
    let mut v = Vec::with_capacity(depth * 12);
    for _ in 0..depth {
        v.extend(9u32.to_le_bytes());
        v.extend(1u64.to_le_bytes());
    }
    v.extend(4u32.to_le_bytes());
    v.extend(0u64.to_le_bytes());
    let b = meta_only(&[("deep", 9, v)]);
    let e = gguf_err(&b);
    assert!(e.contains("nested"), "{e}");
    // A shallow nesting (two levels) still parses.
    let mut v = Vec::new();
    v.extend(9u32.to_le_bytes());
    v.extend(1u64.to_le_bytes());
    v.extend(4u32.to_le_bytes());
    v.extend(2u64.to_le_bytes());
    v.extend(7u32.to_le_bytes());
    v.extend(8u32.to_le_bytes());
    let b = meta_only(&[("shallow", 9, v)]);
    assert!(gguf::parse_header(&b[..], b.len()).is_ok());
}

#[test]
fn gguf_unknown_types_are_errors() {
    let e = gguf_err(&meta_only(&[("x", 13, vec![0; 8])]));
    assert!(e.contains("unknown value type"), "{e}");
    let e = gguf_err(&meta_only(&[("x", u32::MAX, vec![0; 8])]));
    assert!(e.contains("unknown value type"), "{e}");
    // An unknown ggml tensor type.
    let mut b = llama_gguf();
    let h = gguf::parse_header(&b[..], b.len()).unwrap();
    let _ = h;
    let at = find(&b, b"rope_freqs.weight") + "rope_freqs.weight".len() + 4 + 8;
    b[at..at + 4].copy_from_slice(&77u32.to_le_bytes());
    let e = gguf_err(&b);
    assert!(e.contains("unknown ggml type"), "{e}");
    // Non-UTF-8 names and strings are read lossily, not refused or panicked on.
    let b = meta_only(&[("\u{0}k", 8, {
        let mut v = 3u64.to_le_bytes().to_vec();
        v.extend([0xff, 0xfe, 0x80]);
        v
    })]);
    let h = gguf::parse_header(&b[..], b.len()).unwrap();
    assert_eq!(h.get("\u{0}k").and_then(gguf::Value::as_str), Some("\u{fffd}\u{fffd}\u{fffd}"));
}

fn find(hay: &[u8], needle: &[u8]) -> usize {
    hay.windows(needle.len()).position(|w| w == needle).unwrap()
}

/// The table entry of tensor `name`: (offset of its first dimension, its dimension count).
fn tensor_entry(b: &[u8], name: &str) -> (usize, usize) {
    let at = find(b, name.as_bytes()) + name.len();
    let nd = u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize;
    (at + 4, nd)
}

#[test]
fn gguf_offsets_and_sizes_that_overflow_are_errors() {
    let base = llama_gguf();
    let (dims, nd) = tensor_entry(&base, "token_embd.weight");
    let off_at = dims + 8 * nd + 4;
    // Offsets past the end, and offsets that overflow the data start.
    for off in [base.len() as u64, u64::MAX, u64::MAX - 31, 1 << 63, (1 << 32) * 32] {
        let mut b = base.clone();
        b[off_at..off_at + 8].copy_from_slice(&off.to_le_bytes());
        let e = gguf_err(&b);
        assert!(e.contains("past the end") || e.contains("out of range"), "{off}: {e}");
    }
    // Dimensions whose product overflows (each one is in range on its own).
    for (d0, d1) in [(1u64 << 32, 1u64 << 32), ((1 << 32) - 1, (1 << 32) - 1), (1 << 32, 1 << 31)] {
        let mut b = base.clone();
        b[dims..dims + 8].copy_from_slice(&d0.to_le_bytes());
        b[dims + 8..dims + 16].copy_from_slice(&d1.to_le_bytes());
        let e = gguf_err(&b);
        assert!(e.contains("overflow") || e.contains("past the end"), "{d0} x {d1}: {e}");
    }
    // Too many dimensions, and an implausible one.
    let mut b = base.clone();
    b[dims - 4..dims].copy_from_slice(&9u32.to_le_bytes());
    assert!(gguf_err(&b).contains("dimensions"));
    let mut b = base.clone();
    b[dims..dims + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(gguf_err(&b).contains("implausible"));
}

#[test]
fn gguf_alignment_is_checked() {
    let mut kv = Vec::new();
    for a in [0u64, 1, 7, 32, 1 << 40, u64::MAX] {
        kv.clear();
        kv.push(("general.alignment", 10u32, a.to_le_bytes().to_vec()));
        let b = meta_only(&kv);
        let r = bounded("alignment", b.len(), || gguf::parse_header(&b[..], b.len()));
        assert_eq!(r.is_ok(), a <= 1 << 30, "alignment {a}");
    }
}

#[test]
fn gguf_overlapping_and_misaligned_tensors_stay_in_the_file() {
    // Two tensors over the same bytes, one off the alignment: both read in place, inside the file.
    let base = llama_gguf();
    let (dims, nd) = tensor_entry(&base, "blk.0.ffn_norm.weight");
    let mut b = base.clone();
    b[dims + 8 * nd + 4..dims + 8 * nd + 12].copy_from_slice(&36u64.to_le_bytes());
    let h = gguf::parse_header(&b[..], b.len()).unwrap();
    for t in &h.tensors {
        assert!(t.start <= t.end && t.end <= b.len(), "{}", t.name);
    }
    let dir = scratch("loader-robust-overlap");
    let p = dir.join("m.gguf");
    std::fs::write(&p, &b).unwrap();
    for in_memory in [false, true] {
        let f = ModelFiles::open_file(&p, in_memory).unwrap();
        let w = f.f32("model.layers.0.post_attention_layernorm.weight").unwrap();
        assert_eq!(w.len(), 64);
        assert_eq!(f.f32("model.embed_tokens.weight").unwrap().len(), 640);
        bounded("overlapping tensors", b.len(), || use_weights(&p, in_memory));
    }
}

#[test]
fn gguf_damaged_metadata_values_are_errors_not_panics() {
    // Header values the configs divide by, index with or size tables by.
    let base = llama_gguf();
    let patch = |key: &str, v: u32| {
        let mut b = base.clone();
        let at = find(&b, key.as_bytes()) + key.len() + 4;
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
        b
    };
    for (key, v) in [
        ("llama.attention.head_count", 0u32),
        ("llama.block_count", u32::MAX),
        ("llama.embedding_length", 0),
        ("llama.attention.head_count_kv", 0),
    ] {
        let b = patch(key, v);
        bounded(key, b.len(), || use_gguf(&b));
    }
    // More MTP layers than blocks.
    let mut b = meta_only(&[
        ("general.architecture", 8, {
            let mut v = 6u64.to_le_bytes().to_vec();
            v.extend(b"qwen35");
            v
        }),
        ("qwen35.block_count", 4, 1u32.to_le_bytes().to_vec()),
        ("qwen35.nextn_predict_layers", 4, 5u32.to_le_bytes().to_vec()),
    ]);
    b.resize(b.len() + 64, 0);
    let h = gguf::parse_header(&b[..], b.len()).unwrap();
    assert_eq!(bounded("n_layers", b.len(), || h.n_layers()), 0);
    bounded("config", b.len(), || use_gguf(&b));
    // A token embedding of one dimension.
    let (dims, _) = tensor_entry(&base, "token_embd.weight");
    let mut b = base.clone();
    b[dims - 4..dims].copy_from_slice(&1u32.to_le_bytes());
    // (The rest of the entry moves up by 8 bytes: rebuild it there.)
    b.drain(dims + 8..dims + 16);
    b.splice(b.len() - 8..b.len() - 8, [0u8; 8]);
    bounded("1-D embedding", b.len(), || use_gguf(&b));
}

// ---------------------------------------------------------------------------------------------
// safetensors

fn st_bytes(header: &Value, data: &[u8]) -> Vec<u8> {
    let h = serde_json::to_vec(header).unwrap();
    let mut b = (h.len() as u64).to_le_bytes().to_vec();
    b.extend(h);
    b.extend(data);
    b
}

fn st_valid() -> Vec<u8> {
    st_bytes(
        &json!({
            "__metadata__": {"format": "pt"},
            "w": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]},
            "n": {"dtype": "F32", "shape": [3], "data_offsets": [12, 24]},
        }),
        &[0u8; 24],
    )
}

/// Opens safetensors bytes both ways; the error text when one fails (both must agree).
fn st_open(b: &[u8]) -> Result<(), String> {
    let dir = scratch("loader-robust-st");
    let p = dir.join("model.safetensors");
    std::fs::write(&p, b).unwrap();
    let mut out = Vec::new();
    for in_memory in [false, true] {
        let r = bounded("safetensors", b.len(), || {
            let r = SafeTensors::open(&p, in_memory).map(|_| ()).map_err(|e| format!("{e:#}"));
            use_weights(&p, in_memory);
            r
        });
        out.push(r);
    }
    assert_eq!(out[0].is_ok(), out[1].is_ok(), "{out:?}");
    out.pop().unwrap()
}

#[test]
fn safetensors_base_fixture_opens() {
    st_open(&st_valid()).unwrap();
}

#[test]
fn safetensors_header_length_past_the_file() {
    let good = st_valid();
    for n in [good.len() as u64, u64::MAX, u64::MAX - 7, u64::MAX - 6, 1 << 63, (1 << 32) + 5] {
        let mut b = good.clone();
        b[..8].copy_from_slice(&n.to_le_bytes());
        let e = st_open(&b).unwrap_err();
        assert!(e.contains("exceeds file"), "{n}: {e}");
    }
    for n in 0..8 {
        assert!(st_open(&good[..n]).is_err());
    }
    // A truncated header.
    for cut in [9, 20, good.len() - 25] {
        assert!(st_open(&good[..cut]).is_err());
    }
}

#[test]
fn safetensors_bad_entries_are_errors() {
    let data = [0u8; 24];
    for (entry, want) in [
        (json!({"dtype": "BF16", "shape": [-2, 3], "data_offsets": [0, 12]}), "shape"),
        (json!({"dtype": "BF16", "shape": [2.5, 3], "data_offsets": [0, 12]}), "shape"),
        (json!({"dtype": "BF16", "shape": ["2", 3], "data_offsets": [0, 12]}), "shape"),
        (json!({"dtype": "BF16", "shape": [2, 3], "data_offsets": [0]}), "data_offsets"),
        (json!({"dtype": "BF16", "shape": [2, 3], "data_offsets": []}), "data_offsets"),
        (json!({"dtype": "BF16", "shape": [2, 3], "data_offsets": [-1, 12]}), "data_offsets"),
        (json!({"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, "12"]}), "data_offsets"),
        (json!({"dtype": "BF16", "shape": [2, 3], "data_offsets": [12, 0]}), "out of bounds"),
        (json!({"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 25]}), "out of bounds"),
        (
            json!({"dtype": "BF16", "shape": [2, 3], "data_offsets": [u64::MAX, u64::MAX]}),
            "out of bounds",
        ),
        (
            json!({"dtype": "BF16", "shape": [2, 3], "data_offsets": [u64::MAX - 3, 4]}),
            "out of bounds",
        ),
        // Shape and byte length disagree.
        (json!({"dtype": "BF16", "shape": [2, 4], "data_offsets": [0, 12]}), "bytes"),
        (json!({"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 12]}), "bytes"),
        (json!({"dtype": "BF16", "shape": [u64::MAX, 2], "data_offsets": [0, 12]}), "bytes"),
        (
            json!({"dtype": "BF16", "shape": [1u64 << 32, 1u64 << 32, 4], "data_offsets": [0, 0]}),
            "bytes",
        ),
        (json!({"dtype": 7, "shape": [2, 3], "data_offsets": [0, 12]}), "dtype"),
        (json!({"shape": [2, 3], "data_offsets": [0, 12]}), "dtype"),
        (json!("w"), "dtype"),
    ] {
        let b = st_bytes(&json!({ "w": entry }), &data);
        let e = st_open(&b).unwrap_err();
        assert!(e.contains(want), "{entry}: {e}");
    }
    // Not an object, not JSON, not UTF-8.
    for h in [&b"[1, 2]"[..], b"{\"w\": ", b"\xff\xfe{}"] {
        let mut b = (h.len() as u64).to_le_bytes().to_vec();
        b.extend(h);
        assert!(st_open(&b).is_err());
    }
    // Overlapping tensors (allowed by the format, read in place) and an unknown dtype
    // (refused by the readers that need to know it, not at open).
    let b = st_bytes(
        &json!({
            "a": {"dtype": "BF16", "shape": [6], "data_offsets": [0, 12]},
            "b": {"dtype": "BF16", "shape": [6], "data_offsets": [6, 18]},
            "c": {"dtype": "Q9_WEIRD", "shape": [6], "data_offsets": [0, 5]},
        }),
        &data,
    );
    st_open(&b).unwrap();
}

#[test]
fn safetensors_index_with_bad_shard_names() {
    let dir = scratch("loader-robust-index");
    std::fs::write(dir.join("model-00001-of-00001.safetensors"), st_valid()).unwrap();
    for map in [
        json!({"w": 3}),
        json!({"w": null}),
        json!({"w": "../outside.safetensors"}),
        json!({"w": "/etc/passwd"}),
        json!([]),
    ] {
        std::fs::write(dir.join("model.safetensors.index.json"), json!({ "weight_map": map }).to_string()).unwrap();
        let r = bounded("index", 1024, || ModelFiles::open(&dir, false).map(|_| ()));
        assert!(r.is_err(), "{map}");
    }
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        json!({"weight_map": {"w": "model-00001-of-00001.safetensors"}}).to_string(),
    )
    .unwrap();
    ModelFiles::open(&dir, false).unwrap();
}

#[test]
fn safetensors_mlx_quantization_parts_are_checked() {
    // An MLX 4-bit matrix [2, 64] (packed [2, 8] u32) with groups of 32: scales / biases [2, 2].
    let dir = scratch("loader-robust-mlx");
    let write = |scales: &[usize], biases: &[usize], cfg: Value| {
        let (ns, nb) = (scales.iter().product::<usize>() * 2, biases.iter().product::<usize>() * 2);
        let b = st_bytes(
            &json!({
                "__metadata__": {"format": "mlx"},
                "l.weight": {"dtype": "U32", "shape": [2, 8], "data_offsets": [0, 64]},
                "l.scales": {"dtype": "BF16", "shape": scales, "data_offsets": [64, 64 + ns]},
                "l.biases": {"dtype": "BF16", "shape": biases, "data_offsets": [64 + ns, 64 + ns + nb]},
            }),
            &vec![0u8; 64 + ns + nb],
        );
        std::fs::write(dir.join("model.safetensors"), b).unwrap();
        std::fs::write(dir.join("config.json"), json!({ "quantization": cfg }).to_string()).unwrap();
        bounded("mlx", 4096, || {
            let f = ModelFiles::open(&dir, true)?;
            let w = f.bf16("l.weight")?.len();
            let _ = f.mlx_q4("l.weight", 2, 64);
            anyhow::Ok(w)
        })
    };
    let ok = json!({"bits": 4, "group_size": 32});
    assert_eq!(write(&[2, 2], &[2, 2], ok.clone()).unwrap(), 128);
    for (s, b, cfg) in [
        (&[2usize, 2][..], &[2usize, 2][..], json!({"bits": 0, "group_size": 32})),
        (&[2, 2], &[2, 2], json!({"bits": 4, "group_size": 0})),
        (&[2, 2], &[2, 2], json!({"bits": 64, "group_size": 1})),
        (&[2, 2], &[2, 2], json!({"bits": u64::MAX, "group_size": 1})),
        (&[2, 2], &[2, 2], json!({"bits": 1, "group_size": u64::MAX})),
        (&[1, 2], &[1, 2], ok.clone()),
        (&[2, 2], &[1, 2], ok.clone()),
        (&[2, 2], &[2], ok.clone()),
    ] {
        assert!(write(s, b, cfg.clone()).is_err(), "{s:?} {b:?} {cfg}");
    }
}

// ---------------------------------------------------------------------------------------------
// Tokenizers

fn bpe_json(vocab: Value, merges: Value, added: Value) -> Value {
    json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": added,
        "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": null,
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
    })
}

fn tok(v: &Value) -> Result<Tokenizer, String> {
    let b = serde_json::to_vec(v).unwrap();
    bounded("tokenizer", b.len(), || {
        let t = Tokenizer::from_bytes(&b).map_err(|e| format!("{e:#}"))?;
        use_tokenizer(&t);
        Ok(t)
    })
}

#[test]
fn tokenizer_merges_with_unknown_tokens_are_errors() {
    let v = json!({"a": 0, "b": 1, "ab": 2});
    tok(&bpe_json(v.clone(), json!(["a b"]), json!([]))).unwrap();
    for m in [
        json!(["a c"]),
        json!(["c b"]),
        json!(["b a"]),
        json!(["a"]),
        json!(["a b c"]),
        json!([["a"]]),
        json!([3]),
    ] {
        assert!(tok(&bpe_json(v.clone(), m.clone(), json!([]))).is_err(), "{m}");
    }
}

#[test]
fn tokenizer_ids_missing_duplicate_or_huge() {
    // Gaps, duplicates and ids at the top of the range load and encode without panicking.
    for v in [
        json!({"a": 0, "b": 5, "ab": 1000000}),
        json!({"a": 0, "b": 0, "ab": 0}),
        json!({"a": u32::MAX, "b": u32::MAX - 1, "ab": 7}),
    ] {
        let t = tok(&bpe_json(v.clone(), json!(["a b"]), json!([]))).unwrap();
        let _ = t.encode("abab", false);
    }
    // Added tokens past the top of the id range.
    let v = json!({"a": u32::MAX});
    let added = json!([
        {"id": 0, "content": "<x>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 1, "content": "<y>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    ]);
    let _ = tok(&bpe_json(v, json!([]), added));
    // Ids that are not u32.
    for v in [json!({"a": -1}), json!({"a": 1u64 << 32}), json!({"a": 1.5}), json!({"a": "0"})] {
        assert!(tok(&bpe_json(v.clone(), json!([]), json!([]))).is_err(), "{v}");
    }
}

#[test]
fn tokenizer_unigram_and_wordpiece_edges() {
    for model in [
        json!({"type": "Unigram", "vocab": [["a", 0.0], ["b", f64::MAX]], "unk_id": 5}),
        json!({"type": "Unigram", "vocab": [], "unk_id": 0}),
        json!({"type": "Unigram", "vocab": [["", -1.0], ["a", -1e308], ["a", -2.0]], "unk_id": 1, "byte_fallback": true}),
        json!({"type": "Unigram", "vocab": [["a", -1.0]]}),
        json!({"type": "WordPiece", "vocab": {"a": 0}, "unk_token": "[UNK]", "max_input_chars_per_word": 0}),
        json!({"type": "WordPiece", "vocab": {"a": 0, "##": 1}, "continuing_subword_prefix": ""}),
        json!({"type": "WordLevel", "vocab": {}}),
        json!({"type": "BPE", "vocab": {"a": 0}, "merges": [], "dropout": 2.0}),
        json!({"type": "BPE", "vocab": {"a": 0}, "merges": [], "dropout": -1.0}),
        json!({"type": "Nope", "vocab": {}}),
    ] {
        let mut v = bpe_json(json!({}), json!([]), json!([]));
        v["model"] = model;
        let _ = tok(&v);
    }
}

#[test]
fn tokenizer_hostile_patterns() {
    let mut v = bpe_json(json!({"a": 0}), json!([]), json!([]));
    for p in [
        "(".repeat(100_000),
        "a{4294967295}".to_string(),
        "a{18446744073709551616}".to_string(),
        "(a*)*b".to_string(),
        "(?<=a+)b".to_string(),
        "\\".to_string(),
        "[".to_string(),
        "\\p{Nope}".to_string(),
        "(?(1)a|b|c)".to_string(),
        "\\k<-99>".to_string(),
        "(((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((a)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))".to_string(),
    ] {
        v["pre_tokenizer"] = json!({"type": "Split", "pattern": {"Regex": p}, "behavior": "Isolated", "invert": false});
        let start = Instant::now();
        let _ = tok(&v);
        assert!(start.elapsed() < Duration::from_secs(20), "{p:.40}");
    }
}

#[test]
fn tokenizer_json_nesting_is_bounded() {
    let deep = format!("{}{}", "[".repeat(100_000), "]".repeat(100_000));
    let b = format!(r#"{{"model": {deep}}}"#);
    let r = bounded("deep json", b.len(), || Tokenizer::from_bytes(b.as_bytes()).is_err());
    assert!(r);
}

/// A byte-level tiktoken vocabulary: every byte, then `n` longer tokens of `len` bytes.
fn tiktoken_model(n: usize, len: usize) -> String {
    let mut out = String::new();
    for b in 0..=255u8 {
        out.push_str(&format!("{} {b}\n", b64(&[b])));
    }
    for i in 0..n {
        let t: Vec<u8> = (0..len).map(|j| b'a' + ((i + j) % 26) as u8).collect();
        out.push_str(&format!("{} {}\n", b64(&t), 256 + i));
    }
    out
}

/// Standard base64 with padding.
fn b64(b: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(b.len().div_ceil(3) * 4);
    for c in b.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            s.push(if i <= c.len() {
                A[(n >> (18 - 6 * i) & 63) as usize] as char
            } else {
                '='
            });
        }
    }
    s
}

#[test]
fn tiktoken_long_tokens_do_not_hang() {
    let dir = scratch("loader-robust-tiktoken");
    std::fs::write(dir.join("tiktoken.model"), tiktoken_model(4, 3)).unwrap();
    let t = oxinfer::kimi::tiktoken_tokenizer(&dir).unwrap();
    use_tokenizer(&t);
    // A few tokens of a megabyte each: every split of each is looked up (quadratic).
    std::fs::write(dir.join("tiktoken.model"), tiktoken_model(4, 1 << 20)).unwrap();
    let start = Instant::now();
    let _ = bounded("tiktoken", 8 << 20, || oxinfer::kimi::tiktoken_tokenizer(&dir).map(|_| ()));
    assert!(start.elapsed() < Duration::from_secs(20), "{:?}", start.elapsed());
    for bad in [
        "YQ== -1\n",
        "YQ==\n",
        "!!! 0\n",
        "YQ== 0\nYQ== 1\n",
        "YQ== 0\nYg== 0\n",
        "YQ== 4294967296\n",
    ] {
        std::fs::write(dir.join("tiktoken.model"), bad).unwrap();
        let _ = bounded("tiktoken", 64, || oxinfer::kimi::tiktoken_tokenizer(&dir).map(|_| ()));
    }
}

#[test]
fn tekken_bad_files_are_errors() {
    let good = oxinfer::mistral5::tiny::tiny_tekken();
    assert!(oxinfer::mistral5::tekken_json(&good).is_ok());
    let mut cases = Vec::new();
    for (k, v) in [
        ("default_num_special_tokens", json!(u64::MAX)),
        ("default_vocab_size", json!(u64::MAX)),
        ("default_num_special_tokens", json!(0)),
        ("default_vocab_size", json!(0)),
        ("pattern", json!("(")),
    ] {
        let mut c = good.clone();
        c["config"][k] = v;
        cases.push(c);
    }
    // Reserved names made for every special token the config claims.
    let mut c = good.clone();
    c["config"]["default_num_special_tokens"] = json!(1u64 << 40);
    c["config"]["default_vocab_size"] = json!((1u64 << 40) + 1);
    cases.push(c);
    let mut c = good.clone();
    c["special_tokens"] = json!([{"rank": u64::MAX, "token_str": "x"}]);
    cases.push(c);
    let mut c = good.clone();
    c["vocab"][3]["token_bytes"] = json!("!!");
    cases.push(c);
    for c in cases {
        let b = serde_json::to_vec(&c).unwrap().len();
        bounded("tekken", b, || {
            if let Ok(j) = oxinfer::mistral5::tekken_json(&c)
                && let Ok(t) = oxinfer::tokenizer::from_value(&j)
            {
                use_tokenizer(&t);
            }
        });
    }
}

// ---------------------------------------------------------------------------------------------
// config.json

/// Loads `config` with every config parser: none may panic, hang or allocate per claimed layer.
fn load_configs(config: &Value) -> Vec<bool> {
    let dir = scratch("loader-robust-config");
    let b = serde_json::to_vec(config).unwrap();
    std::fs::write(dir.join("config.json"), &b).unwrap();
    let start = Instant::now();
    let r = bounded("config", b.len(), || {
        vec![
            oxinfer::config::TextConfig::load(&dir).is_ok(),
            oxinfer::config::QwenConfig::load(&dir).is_ok(),
            oxinfer::config::Mistral4Config::load(&dir).is_ok(),
            oxinfer::config::DeepSeek4Config::load(&dir).is_ok(),
            oxinfer::kimi::KimiConfig::load(&dir).is_ok(),
        ]
    });
    assert!(start.elapsed() < Duration::from_secs(20), "{:?}", start.elapsed());
    r
}

#[test]
fn config_layer_counts_are_bounded() {
    let llama = json!({
        "model_type": "llama", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 263,
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "max_position_embeddings": 4096,
    });
    assert!(load_configs(&llama)[1], "the base config loads");
    for n in [1u64 << 32, u64::MAX, (1 << 16) + 1] {
        for mut c in [
            llama.clone(),
            json!({"model_type": "gemma3_text"}),
            json!({"model_type": "mistral_large4_text"}),
            json!({"model_type": "deepseek_v4"}),
            json!({"model_type": "kimi_k31"}),
        ] {
            c["num_hidden_layers"] = n.into();
            assert!(!load_configs(&c).contains(&true), "{c}");
        }
    }
    // MTP layers past the bound.
    let mut c = llama.clone();
    c["model_type"] = "qwen3".into();
    c["mtp_num_hidden_layers"] = u64::MAX.into();
    assert!(!load_configs(&c)[1]);
}

#[test]
fn config_engram_sizes_that_overflow() {
    let dir = scratch("loader-robust-ds41");
    oxinfer::deepseek4::tiny::write_chat(&dir, true, json!({})).unwrap();
    let base: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
    assert!(load_configs(&base)[3], "the base config loads");
    let mut c = base.clone();
    let t = if c.get("text_config").is_some() {
        &mut c["text_config"]
    } else {
        &mut c
    };
    t["engram_max_ngram_size"] = (1u64 << 40).into();
    t["engram_n_heads"] = (1u64 << 40).into();
    assert!(!load_configs(&c)[3]);
}
