//! Malformed, truncated or hostile weight, tokenizer and config files: every one must give an
//! error, never a panic, an out-of-bounds read, an allocation the file's own size does not
//! account for, or a hang.
//!
//! The targeted tests craft one bad input each. `fuzz_loaders` (ignored: run it with
//! `--ignored`, `LOADER_FUZZ_SECS` seconds, 60 by default) mutates the tiny fixtures of the
//! families' tests with a fixed seed and runs every parser on each mutant, under
//! `catch_unwind`, with the allocations of the thread counted (this binary's allocator). A
//! mutant is too slow against its seed's own run, measured at the time (`too_slow`), so that
//! the slow families are fuzzed and a loaded machine does not make a finding.
//!
//! The ignored `sweep_*` tests load and run each family's tiny folder once per mutation of one
//! kind: config numbers (`sweep_model_configs`, `sweep_media_configs`), GGUF metadata
//! (`sweep_gguf_metadata`), Demucs's constructor arguments (`sweep_demucs_kwargs`), tokenizer
//! and vocabulary files (`sweep_tokenizer_files`) and tensor shapes (`sweep_tensor_shapes`:
//! every tensor, every way but in a big file, where `SHAPE_TENSORS` of them are and the others
//! get one way each, turned by `SHAPE_ROTATION`).
//! `SWEEP_ONLY=<family,...>`, `SWEEP_FROM=<family>`, `SWEEP_CASE=<substring>` (the last two
//! where supported) and `SWEEP_VERBOSE=1` narrow and trace them.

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
fn safetensors_header_keeps_metadata_and_escaped_names_in_any_order() {
    let dir = scratch("loader-robust-st-fields");
    let p = dir.join("model.safetensors");
    let header = json!({
        "x\"語": {"data_offsets": [0, 4], "extra": {"scale": 1}, "shape": [], "dtype": "F32"},
        "__metadata__": {"format": "pt", "note": "test", "ignored": [17]},
        "empty": {"shape": [0, 3], "dtype": "BF16", "data_offsets": [4, 4]},
    });
    let data = 3.25f32.to_le_bytes();
    std::fs::write(&p, st_bytes(&header, &data)).unwrap();
    for in_memory in [false, true] {
        let s = SafeTensors::open(&p, in_memory).unwrap();
        assert_eq!(s.metadata("note"), Some("test"));
        assert_eq!(s.metadata("ignored"), None);
        assert_eq!(s.names().count(), 2);
        assert_eq!(s.bytes("x\"語").unwrap(), data);
        assert!(s.bytes("empty").unwrap().is_empty());
    }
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
        (
            json!({"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12, 24]}),
            "data_offsets",
        ),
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
        (json!(["BF16", [2, 3], [0, 12]]), "dtype"),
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
    let index = dir.join("model.safetensors.index.json");
    std::fs::write(&index, r#"[{"w":"model-00001-of-00001.safetensors"}]"#).unwrap();
    assert!(ModelFiles::open(&dir, false).is_err());
    std::fs::write(
        &index,
        r#"{"weight_map":{"w":"model-00001-of-00001.safetensors","n":"model-00001-of-00001.\u0073afetensors"}}"#,
    )
    .unwrap();
    let files = ModelFiles::open(&dir, false).unwrap();
    assert_eq!(files.total_bytes(), st_valid().len() as u64);
}

#[test]
fn native_mistral_identifies_u8_weights_with_scales_across_shards() {
    let dir = scratch("loader-robust-native-mistral");
    let first = json!({
        "tok_embeddings.weight": {"dtype":"BF16","shape":[1],"data_offsets":[0,2]},
        "packed.weight": {"dtype":"U8","shape":[1],"data_offsets":[2,3]},
        "plain.weight": {"dtype":"U8","shape":[1],"data_offsets":[3,4]},
        "float.weight": {"dtype":"F32","shape":[1],"data_offsets":[4,8]},
    });
    let second = json!({
        "wide_residual_readout.read_logit": {"dtype":"F32","shape":[1],"data_offsets":[0,4]},
        "packed.weight_scale": {"dtype":"U8","shape":[1],"data_offsets":[4,5]},
        "float.weight_scale": {"dtype":"U8","shape":[1],"data_offsets":[5,6]},
    });
    std::fs::write(dir.join("model-00001-of-00002.safetensors"), st_bytes(&first, &[0; 8])).unwrap();
    std::fs::write(dir.join("model-00002-of-00002.safetensors"), st_bytes(&second, &[0; 6])).unwrap();
    let files = ModelFiles::open(&dir, false).unwrap();
    assert_eq!(files.metadata("naming"), Some("mistral"));
    assert!(!files.has("packed.weight"));
    assert_eq!(files.info("packed.weight_packed").unwrap().dtype, "U8");
    assert!(files.has("packed.weight_scale"));
    assert!(files.has("plain.weight"));
    assert!(files.has("float.weight"));
    assert_eq!(files.names().count(), 7);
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
// torch.save archives (zip + pickle)

/// A zip archive of stored entries, as `torch.save` writes them (CRCs left at 0: not checked).
fn zip_stored(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let (mut out, mut cd) = (Vec::new(), Vec::new());
    for (name, data) in entries {
        let local = out.len() as u32;
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&[20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);
        cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        cd.extend_from_slice(&[20, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(name.len() as u16).to_le_bytes());
        cd.extend_from_slice(&[0; 12]);
        cd.extend_from_slice(&local.to_le_bytes());
        cd.extend_from_slice(name.as_bytes());
    }
    let off = out.len() as u32;
    out.extend_from_slice(&cd);
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(cd.len() as u32).to_le_bytes());
    out.extend_from_slice(&off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

/// A pickled int, as pickle writes it (BININT for what fits in 32 bits, else LONG1).
fn pk_int(v: i64) -> Vec<u8> {
    if let Ok(v) = i32::try_from(v) {
        let mut o = vec![b'J'];
        o.extend_from_slice(&v.to_le_bytes());
        o
    } else {
        let mut o = vec![0x8a, 8];
        o.extend_from_slice(&v.to_le_bytes());
        o
    }
}

fn pk_str(s: &str) -> Vec<u8> {
    let mut o = vec![b'X'];
    o.extend_from_slice(&(s.len() as u32).to_le_bytes());
    o.extend_from_slice(s.as_bytes());
    o
}

fn pk_tuple(v: &[i64]) -> Vec<u8> {
    let mut o = vec![b'('];
    for &x in v {
        o.extend(pk_int(x));
    }
    o.push(b't');
    o
}

/// A state dict `{"w": tensor}` over storage `0` of `numel` f32 values.
fn pk_state_dict(numel: i64, offset: i64, shape: &[i64], stride: &[i64]) -> Vec<u8> {
    let mut p = vec![0x80, 2, b'}', b'('];
    p.extend(pk_str("w"));
    p.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n(");
    p.push(b'(');
    p.extend(pk_str("storage"));
    p.extend_from_slice(b"ctorch\nFloatStorage\n");
    p.extend(pk_str("0"));
    p.extend(pk_str("cpu"));
    p.extend(pk_int(numel));
    p.extend_from_slice(b"tQ");
    p.extend(pk_int(offset));
    p.extend(pk_tuple(shape));
    p.extend(pk_tuple(stride));
    p.extend_from_slice(&[0x89, b'}', b't', b'R', b'u', b'.']);
    p
}

/// The entries of a zip of stored entries, or None.
fn zip_read(b: &[u8]) -> Option<Vec<(String, Vec<u8>)>> {
    // The sizes from the central directory: `torch.save` writes its local headers with sizes of
    // 0 and a data descriptor after each entry.
    let u16_at = |o: usize| Some(u16::from_le_bytes(b.get(o..o + 2)?.try_into().ok()?) as usize);
    let u32_at = |o: usize| Some(u32::from_le_bytes(b.get(o..o + 4)?.try_into().ok()?) as usize);
    let eocd = b.windows(4).rposition(|w| w == 0x0605_4b50u32.to_le_bytes())?;
    let (count, mut p) = (u16_at(eocd + 10)?, u32_at(eocd + 16)?);
    let mut out = Vec::new();
    for _ in 0..count {
        if u32_at(p)? != 0x0201_4b50 {
            return None;
        }
        let (size, nlen, xlen, clen, local) = (u32_at(p + 20)?, u16_at(p + 28)?, u16_at(p + 30)?, u16_at(p + 32)?, u32_at(p + 42)?);
        let name = String::from_utf8_lossy(b.get(p + 46..p + 46 + nlen)?).into_owned();
        let data = local + 30 + u16_at(local + 26)? + u16_at(local + 28)?;
        out.push((name, b.get(data..data + size)?.to_vec()));
        p += 46 + nlen + xlen + clen;
    }
    out.iter().any(|e| e.0.ends_with("data.pkl")).then_some(out)
}

fn pt_archive(pickle: &[u8], storage: &[u8]) -> Vec<u8> {
    zip_stored(&[("m/data.pkl", pickle), ("m/data/0", storage), ("m/version", b"3\n")])
}

/// Every reader of a torch archive on `b`: none may panic or over-allocate; whether the
/// tensors read.
fn torch_all(b: &[u8]) -> [bool; 3] {
    bounded("torch", b.len(), || {
        [
            oxinfer::torch::read_tensors(b).is_ok(),
            oxinfer::torch::read_tensors_dense(b).is_ok(),
            oxinfer::torch::read_object(b).is_ok(),
        ]
    })
}

#[test]
fn torch_base_fixture_reads() {
    let b = pt_archive(&pk_state_dict(6, 0, &[2, 3], &[3, 1]), &[0; 24]);
    assert_eq!(torch_all(&b), [true; 3]);
    let t = oxinfer::torch::read_tensors(&b).unwrap();
    assert_eq!((t[0].0.as_str(), t[0].1.shape.as_slice()), ("w", &[2usize, 3][..]));
    // A transposed view: dense in another order.
    let b = pt_archive(&pk_state_dict(6, 0, &[3, 2], &[1, 3]), &[0; 24]);
    assert_eq!(torch_all(&b), [false, true, false]);
}

#[test]
fn torch_tensor_geometry_that_overflows_is_an_error() {
    let big = 1i64 << 62;
    for (offset, shape, stride) in [
        (-1, vec![2, 3], vec![3, 1]),
        (big, vec![2, 3], vec![3, 1]),
        (0, vec![-1], vec![1]),
        (0, vec![big, 8], vec![8, 1]),
        (0, vec![big, big], vec![big, 1]),
        (0, vec![1 << 31, 1 << 31, 1 << 31], vec![1 << 62, 1 << 31, 1]),
        (0, vec![2, 3], vec![1]),
        (0, vec![2, 3], vec![3, 1, 1]),
        (0, vec![2, 3], vec![-3, 1]),
    ] {
        let b = pt_archive(&pk_state_dict(6, offset, &shape, &stride), &[0; 24]);
        assert_eq!(torch_all(&b), [false; 3], "{offset} {shape:?} {stride:?}");
    }
}

#[test]
fn torch_pickle_lengths_past_the_end_are_errors() {
    for op in [b'X', b'B', b'T', 0x8d, 0x8e, b'U', b'C', 0x8c] {
        for n in [u64::MAX, u64::MAX - 3, 1 << 40, 0xffff_ffff, 300] {
            let mut p = vec![0x80, 4, op];
            let w = match op {
                0x8d | 0x8e => 8,
                b'X' | b'B' | b'T' => 4,
                _ => 1,
            };
            p.extend_from_slice(&n.to_le_bytes()[..w]);
            p.extend_from_slice(b"abc.");
            assert_eq!(torch_all(&pt_archive(&p, &[])), [false; 3], "{op:#x} {n}");
        }
    }
    // FRAME and PROTO arguments cut short, a LONG1 longer than the pickle.
    for p in [
        &[0x95u8, 1, 2][..],
        &[0x80],
        &[0x8a, 0xff, 1, 2, 3],
        &[0x8a, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, b'.'],
    ] {
        let _ = torch_all(&pt_archive(p, &[]));
    }
}

#[test]
fn torch_pickle_every_truncation_and_stack_underflow() {
    let p = pk_state_dict(6, 0, &[2, 3], &[3, 1]);
    for n in 0..p.len() {
        assert_eq!(torch_all(&pt_archive(&p[..n], &[0; 24])), [false; 3], "cut at {n}");
    }
    // Each opcode alone, on an empty stack, and on a stack of one mark.
    for op in 0..=255u8 {
        for pre in [&[][..], b"(", b"N", b"]", b"}", b")"] {
            let mut q = pre.to_vec();
            q.extend_from_slice(&[op, 0, 0, 0, 0, 0, 0, 0, 0, b'.']);
            let _ = torch_all(&pt_archive(&q, &[0; 24]));
        }
    }
}

#[test]
fn torch_pickle_memo_copies_are_bounded() {
    // A list memoized, fetched and appended to itself: each round doubles it (Python shares
    // the object; a reader that copies values would build 2^rounds of them).
    let mut p = vec![0x80, 2, b']'];
    // (24 rounds: enough to pass the allocation bound by far, few enough to finish when copied.)
    for _ in 0..24 {
        p.extend_from_slice(b"q\x00h\x00a");
    }
    p.push(b'.');
    let start = Instant::now();
    assert_eq!(torch_all(&pt_archive(&p, &[])), [false; 3]);
    assert!(start.elapsed() < Duration::from_secs(20));
    // The same with MEMOIZE and LONG_BINGET.
    let mut p = vec![0x80, 4, b']'];
    for i in 0..24u32 {
        p.push(0x94);
        p.push(b'j');
        p.extend_from_slice(&i.to_le_bytes());
        p.push(b'a');
    }
    p.push(b'.');
    assert_eq!(torch_all(&pt_archive(&p, &[])), [false; 3]);
}

#[test]
fn torch_pickle_nesting_is_bounded() {
    // Lists, dicts and tuples nested 100000 deep: no recursion over them (the drop included)
    // may run out of stack.
    let n = 100_000;
    for (open, close) in [(&b"]"[..], &b"a"[..]), (b"}", b"\x00"), (b"(", b"t")] {
        let mut p = vec![0x80, 2];
        match open {
            b"}" => {
                // {"k": {"k": ...}}: each SETITEM needs its key under the value.
                for _ in 0..n {
                    p.extend_from_slice(b"}X\x01\x00\x00\x00k");
                }
                p.push(b'N');
                p.extend(std::iter::repeat_n(b's', n));
            }
            _ => {
                p.extend(std::iter::repeat_n(open[0], n));
                p.extend(std::iter::repeat_n(close[0], n - 1));
            }
        }
        p.push(b'.');
        let b = pt_archive(&p, &[]);
        let r = std::thread::scope(|s| {
            std::thread::Builder::new()
                .stack_size(2 << 20)
                .spawn_scoped(s, || torch_all(&b))
                .unwrap()
                .join()
                .unwrap()
        });
        assert_eq!(r, [false; 3], "{}", open[0] as char);
    }
}

/// `zip_stored` with its end record replaced by a zip64 one pointing at `cd_off`.
fn zip64_at(cd_off: u64) -> Vec<u8> {
    let mut b = zip_stored(&[("m/data.pkl", b"N.")]);
    let eocd = b.len() - 22;
    b.truncate(eocd);
    let rec = b.len() as u64;
    b.extend_from_slice(&0x0606_4b50u32.to_le_bytes());
    b.extend_from_slice(&44u64.to_le_bytes());
    b.extend_from_slice(&[0; 20]);
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&cd_off.to_le_bytes());
    b.extend_from_slice(&0x0706_4b50u32.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&rec.to_le_bytes());
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    b.extend_from_slice(&[0; 4]);
    b.extend_from_slice(&[0xff; 4]);
    b.extend_from_slice(&[0; 4]);
    b.extend_from_slice(&[0xff; 4]);
    b.extend_from_slice(&0u16.to_le_bytes());
    b
}

#[test]
fn torch_zip_offsets_that_overflow_are_errors() {
    for off in [u64::MAX, u64::MAX - 3, u64::MAX - 45, 1 << 63] {
        assert_eq!(torch_all(&zip64_at(off)), [false; 3], "{off}");
    }
    // A central directory entry whose zip64 extra field gives a local header offset or a size
    // near 2^64.
    let base = zip_stored(&[("m/data.pkl", b"N.")]);
    let cd = find(&base, &0x0201_4b50u32.to_le_bytes());
    for (field, v) in [(42usize, u64::MAX - 10), (20, u64::MAX - 10)] {
        let mut b = base[..cd].to_vec();
        let mut e = base[cd..cd + 46 + 10].to_vec();
        e[field..field + 4].copy_from_slice(&[0xff; 4]);
        e[30..32].copy_from_slice(&28u16.to_le_bytes());
        // The extra field: id 1, size 24, (size, compressed size, offset) as the entry needs.
        e.extend_from_slice(&1u16.to_le_bytes());
        e.extend_from_slice(&24u16.to_le_bytes());
        for _ in 0..3 {
            e.extend_from_slice(&v.to_le_bytes());
        }
        let cd_off = b.len() as u32;
        let cd_len = e.len() as u32;
        b.extend_from_slice(&e);
        b.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        b.extend_from_slice(&[0, 0, 0, 0, 1, 0, 1, 0]);
        b.extend_from_slice(&cd_len.to_le_bytes());
        b.extend_from_slice(&cd_off.to_le_bytes());
        b.extend_from_slice(&0u16.to_le_bytes());
        assert_eq!(torch_all(&b), [false; 3], "field {field}");
    }
    // Compressed entries are never inflated: a deflated data.pkl is "no data.pkl".
    let mut b = zip_stored(&[("m/data.pkl", b"N.")]);
    let cd = find(&b, &0x0201_4b50u32.to_le_bytes());
    b[cd + 10] = 8;
    assert_eq!(torch_all(&b), [false; 3]);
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

// ---------------------------------------------------------------------------------------------
// Model folders: a family's config.json against its weights

/// The tiny model folders the engine loads, one per family (and form) with a fixture.
fn model_dirs() -> Vec<(&'static str, PathBuf)> {
    let root = scratch("loader-models");
    let mut out = Vec::new();
    let mut add = |name: &'static str, write: &dyn Fn(&Path)| {
        let d = root.join(name);
        std::fs::create_dir_all(&d).unwrap();
        write(&d);
        out.push((name, d));
    };
    use oxinfer::*;
    add("llama", &|d| qwen::tiny::write_dense(d, true).unwrap());
    add("qwen3", &|d| qwen::tiny::write_dense(d, false).unwrap());
    add("qwen35moe", &|d| qwen::tiny::write(d, true, true).unwrap());
    add("qwen3moe", &|d| qwen::tiny::write_qwen3_moe(d).unwrap());
    add("qwen4", &|d| qwen::tiny::write_qwen4(d, false).unwrap());
    add("lfm3", &|d| qwen::tiny::write_lfm3(d).unwrap());
    add("minicpm", &|d| minicpm::tiny::write(d).unwrap());
    add("mistral5", &|d| drop(mistral5::tiny::write_engine_model(d).unwrap()));
    add("mistral5-vision", &|d| drop(mistral5::tiny::write_engine_model_vision(d).unwrap()));
    add("mistral4", &|d| drop(mistral4::tiny::write_tiny(d, json!({})).unwrap()));
    add("ds4", &|d| drop(deepseek4::tiny::write_chat(d, false, json!({})).unwrap()));
    add("ds41", &|d| drop(deepseek4::tiny::write_chat(d, true, json!({})).unwrap()));
    add("ds4-vision", &|d| drop(deepseek4::tiny::write_chat_vision(d, json!({})).unwrap()));
    add("glimmer", &|d| glimmer::tiny::write_engine_model(d).unwrap());
    add("nemotron", &|d| nemotron::tiny::write_engine_model(d, json!({})));
    add("kimi", &|d| kimi::tiny::write_engine_model(d));
    add("inkling", &|d| inkling::tiny::write_tiny(d, 3).unwrap());
    add("inkling-vision", &|d| inkling::tiny::write_tiny_vision(d, 3).unwrap());
    add("glm5", &|d| drop(glm5::tiny::write_engine_model_with(d, false, json!({}))));
    add("longcat", &|d| longcat::tiny::write_engine_model_with(d, json!({})));
    add("raon", &|d| raon::tiny::write_engine_model(d));
    add("ripple", &|d| ripple::tiny::write_engine_model(d));
    out
}

/// Loads the model folder `dir` on the CPU and, when it loads, runs two steps of a completion.
/// Ok(true): loaded and ran; Ok(false): refused; Err: a panic, an allocation past the bound or
/// a hang.
fn load_model(dir: &Path, image: bool) -> Result<bool, String> {
    let mut o = oxinfer::engine::EngineOptions::default();
    o.set("device", "cpu").unwrap();
    o.set("prompt_cache", "off").unwrap();
    o.set("draft", "none").unwrap();
    guarded(|| {
        let mut e = oxinfer::engine::Engine::load(dir.to_str().unwrap(), &o)?;
        e.config_mut().max_tokens = 2;
        if image {
            let mut a = oxinfer::engine::Attachments::default();
            a.images.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/jpeg_420.jpg"));
            let _ = e.send_with_media("ab", &a, &mut |_| oxinfer::engine::Flow::Continue);
        } else {
            let _ = e.complete("ab", &mut |_| oxinfer::engine::Flow::Continue);
        }
        Ok(())
    })
}

/// The JSON pointers of the numbers of `v` (`arrays`: of its arrays and objects).
fn numbers(v: &Value, at: String, out: &mut Vec<String>, arrays: &mut Vec<String>) {
    match v {
        Value::Object(m) => {
            if !at.is_empty() {
                arrays.push(at.clone());
            }
            m.iter()
                .for_each(|(k, v)| numbers(v, format!("{at}/{}", k.replace('~', "~0").replace('/', "~1")), out, arrays))
        }
        Value::Array(a) => {
            arrays.push(at.clone());
            // (Long arrays: their first entries.)
            a.iter()
                .take(4)
                .enumerate()
                .for_each(|(i, v)| numbers(v, format!("{at}/{i}"), out, arrays))
        }
        Value::Number(_) => out.push(at),
        _ => {}
    }
}

/// Values of a family's config that crashed, hung or over-allocated at load (or in the first
/// steps) before the checks (found by `sweep_model_configs`): each must be an error now.
#[test]
fn family_configs_with_bad_sizes_are_errors() {
    let cases: &[(&str, &str, Value)] = &[
        ("llama", "/hidden_size", json!(u64::MAX)),
        ("llama", "/vocab_size", json!(u64::MAX)),
        ("qwen35moe", "/rope_parameters/partial_rotary_factor", json!(3)),
        ("qwen35moe", "/linear_num_value_heads", json!(u64::MAX)),
        ("qwen4", "/text_config/indexer_compress_ratio", json!(0)),
        ("qwen4", "/text_config/ngram_size", json!(1)),
        ("qwen4", "/text_config/heads_per_ngram", json!(0)),
        ("qwen4", "/text_config/hc_count", json!(u64::MAX)),
        ("qwen4", "/text_config/rope_parameters/mrope_section/1", json!(u64::MAX)),
        ("minicpm", "/num_hidden_layers", json!(1u64 << 32)),
        ("mistral5", "/gdp/qk_head_dim", json!(u64::MAX)),
        ("mistral5", "/gdp/num_householder", json!(u64::MAX)),
        ("mistral5-vision", "/vision_encoder/num_attention_heads", json!(3)),
        // (Heads of 2: no rotary pair for the columns; found by fuzz_loaders.)
        ("mistral5-vision", "/vision_encoder/num_attention_heads", json!(8)),
        ("ds4", "/o_groups", json!(0)),
        ("ds4", "/swiglu_limit", json!(-1)),
        ("ds4", "/sliding_window", json!(u64::MAX)),
        ("ds4", "/compress_ratios/2", json!(u64::MAX)),
        ("ds41", "/text_config/engram_n_heads", json!(1u64 << 20)),
        ("ds4-vision", "/text_config/num_experts_per_tok", json!(0)),
        ("ds4-vision", "/vision_config/downsample_ratio", json!(1u64 << 32)),
        ("nemotron", "/ssm_state_size", json!(u64::MAX)),
        ("nemotron", "/mamba_head_dim", json!(u64::MAX)),
        ("kimi", "/text_config/num_experts_per_token", json!(0)),
        ("kimi", "/text_config/dsa_config/index_num_heads", json!(u64::MAX)),
        ("inkling", "/text_config/unpadded_vocab_size", json!(0)),
        ("inkling", "/text_config/loop_num_passes", json!(1u64 << 20)),
        ("inkling", "/text_config/rel_extent", json!(u64::MAX)),
        ("inkling-vision", "/vision_config/posemb_grid_size", json!(1u64 << 32)),
        ("longcat", "/oe_vocab_size_ratio", json!(1e300)),
        ("longcat", "/zero_expert_num", json!(u64::MAX)),
        ("raon", "/raon_mhc_streams", json!(1u64 << 32)),
        ("ripple", "/ffn_clamp_threshold", json!(-1)),
    ];
    let models = model_dirs();
    // (A case that hangs fails the test rather than holding it.)
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        let mut current = String::new();
        loop {
            match rx.recv_timeout(Duration::from_secs(60)) {
                Ok(c) if c.is_empty() => return,
                Ok(c) => current = c,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    eprintln!("HANG on {current}");
                    std::process::exit(3);
                }
                Err(_) => return,
            }
        }
    });
    let mut bad = Vec::new();
    for (name, p, v) in cases {
        let (_, dir) = models.iter().find(|m| m.0 == *name).unwrap();
        let file = ["config.json", "params.json"]
            .into_iter()
            .map(|f| dir.join(f))
            .find(|p| p.exists())
            .unwrap();
        let base = std::fs::read(&file).unwrap();
        let mut c: Value = serde_json::from_slice(&base).unwrap();
        *c.pointer_mut(p).unwrap_or_else(|| panic!("{name} {p}")) = v.clone();
        std::fs::write(&file, serde_json::to_vec(&c).unwrap()).unwrap();
        tx.send(format!("{name} {p} = {v}")).unwrap();
        let r = load_model(dir, name.ends_with("vision"));
        std::fs::write(&file, &base).unwrap();
        // (A vision tower loads with its first image: its error is the reply's, after the load.)
        if r != Ok(false) && !(name.ends_with("vision") && r.is_ok()) {
            bad.push(format!("{name} {p} = {v}: {r:?}"));
        }
    }
    tx.send(String::new()).unwrap();
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
#[ignore = "every number of every family's tiny config.json set to edge values, the model loaded and run"]
fn sweep_model_configs() {
    let only = std::env::var("SWEEP_ONLY").ok();
    // A case that hangs ends the process, named.
    static CASE: std::sync::Mutex<Option<(Instant, String)>> = std::sync::Mutex::new(None);
    std::thread::spawn(|| {
        loop {
            std::thread::sleep(Duration::from_secs(1));
            if let Some((t, c)) = CASE.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
                && t.elapsed() > Duration::from_secs(60)
            {
                eprintln!("HANG on {c}");
                std::process::exit(3);
            }
        }
    });
    let mut failures = Vec::new();
    let (mut runs, start) = (0usize, Instant::now());
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|info| {
        if std::env::var("SWEEP_VERBOSE").is_ok() {
            eprintln!("  panic at {info}");
        }
    }));
    let mut from = std::env::var("SWEEP_FROM").ok();
    for (name, dir) in model_dirs() {
        if only.as_deref().is_some_and(|o| !o.split(',').any(|o| o == name)) || from.as_deref().is_some_and(|f| f != name) {
            continue;
        }
        from = None;
        let file = ["config.json", "params.json"]
            .into_iter()
            .map(|f| dir.join(f))
            .find(|p| p.exists())
            .unwrap();
        let base: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
        let image = name.ends_with("vision");
        match load_model(&dir, image) {
            Ok(true) => {}
            r => panic!("{name}: the fixture does not load: {r:?}"),
        }
        for (p, v) in config_cases(&base) {
            let c = apply_case(&base, &p, &v);
            let v = v.map_or("emptied".to_string(), |v| v.to_string());
            std::fs::write(&file, serde_json::to_vec(&c).unwrap()).unwrap();
            runs += 1;
            if std::env::var("SWEEP_VERBOSE").is_ok() {
                eprintln!("case {name} {p} = {v}");
            }
            *CASE.lock().unwrap() = Some((Instant::now(), format!("{name} {p} = {v}")));
            let r = load_model(&dir, image);
            *CASE.lock().unwrap() = None;
            if let Err(e) = r {
                let line = format!("{name} {p} = {v}: {e}");
                eprintln!("FOUND {line}");
                failures.push(line);
            }
        }
        std::fs::write(&file, serde_json::to_vec(&base).unwrap()).unwrap();
    }
    std::panic::set_hook(prev);
    eprintln!("{runs} loads in {:?}, {} failures", start.elapsed(), failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ---------------------------------------------------------------------------------------------
// Image, video and audio model folders: their JSON files against their weights

/// Runs `f` (a load and a short run) under `catch_unwind` with this thread's allocations
/// counted: Ok(true) it loaded and ran, Ok(false) it was refused (an error), Err a panic, an
/// allocation past 512 MB or a run past 20 s.
fn guarded(f: impl FnOnce() -> anyhow::Result<()>) -> Result<bool, String> {
    guarded_within(Duration::from_secs(20), f)
}

/// [`guarded`] with a run past `limit` an Err.
fn guarded_within(limit: Duration, f: impl FnOnce() -> anyhow::Result<()>) -> Result<bool, String> {
    let start = Instant::now();
    let (r, peak) = measured(|| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f().is_ok())).map_err(|p| {
            p.downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default()
        })
    });
    let took = start.elapsed();
    match r {
        None => Err("panicked".into()),
        Some(Err(msg)) => Err(format!("panicked: {msg}")),
        Some(Ok(_)) if peak > 512 << 20 => Err(format!("allocated {peak} bytes")),
        Some(Ok(_)) if took > limit => Err(format!("took {took:?}")),
        Some(Ok(ok)) => Ok(ok),
    }
}

type MediaRun = Box<dyn Fn(&Path) -> anyhow::Result<()>>;

fn gray(w: usize, h: usize) -> oxinfer::sd::Image {
    oxinfer::sd::Image {
        width: w,
        height: h,
        rgb: (0..w * h * 3).map(|i| (i * 37 % 251) as u8).collect(),
    }
}

fn tone(n: usize, rate: f32) -> Vec<f32> {
    (0..n)
        .map(|i| 0.3 * (i as f32 * 440.0 * std::f32::consts::TAU / rate).sin())
        .collect()
}

/// The tiny folders of the image, video and audio families (written by their `tiny` modules),
/// each with a load and a short run on the CPU.
fn media_dirs() -> Vec<(&'static str, PathBuf, MediaRun)> {
    use oxinfer::platform::DevicePref;
    let root = scratch("loader-media");
    let mut out: Vec<(&'static str, PathBuf, MediaRun)> = Vec::new();
    let mut add = |name: &'static str, write: &dyn Fn(&Path), run: MediaRun| {
        let d = root.join(name);
        std::fs::create_dir_all(&d).unwrap();
        write(&d);
        out.push((name, d, run));
    };
    add(
        "sd3",
        &|d| oxinfer::sd3::tiny::write_tiny_release(d).unwrap(),
        Box::new(|d| {
            let mut o = oxinfer::sd3::LoadOptions::default();
            o.device = DevicePref::Cpu;
            let p = oxinfer::sd3::Pipeline::load(d.to_str().unwrap(), &o)?;
            let mut g = oxinfer::sd3::Options::default();
            g.width = Some(64);
            g.height = Some(64);
            g.steps = Some(2);
            p.generate("a cat", &g, &mut |_, _| true)?;
            Ok(())
        }),
    );
    for (name, distilled) in [("flux2", true), ("flux2-base", false)] {
        add(
            name,
            &|d| oxinfer::flux2::tiny::write_tiny_release(d, distilled).unwrap(),
            Box::new(|d| {
                let mut o = oxinfer::flux2::Options::default();
                o.device = DevicePref::Cpu;
                let mut p = oxinfer::flux2::Pipeline::load(d.to_str().unwrap(), o)?;
                let mut prm = p.params("a cat");
                (prm.steps, prm.width, prm.height) = (2, 64, 48);
                p.generate(&prm, &mut |_, _| true)?;
                Ok(())
            }),
        );
    }
    add(
        "kandinsky-sr",
        &|d| oxinfer::kandinsky_sr::tiny::write_tiny_release(d, true).unwrap(),
        Box::new(|d| {
            let mut o = oxinfer::kandinsky_sr::Options::default();
            o.device = DevicePref::Cpu;
            let mut p = oxinfer::kandinsky_sr::Pipeline::load(d.to_str().unwrap(), o)?;
            let img = gray(24, 16);
            let img = oxinfer::video::RgbImage {
                width: img.width,
                height: img.height,
                data: img.rgb,
            };
            let prm = p.params();
            p.upscale(&img, &prm, &mut |_, _| true)?;
            Ok(())
        }),
    );
    add(
        "ltx",
        &|d| oxinfer::ltx::tiny::write_tiny_release(d).unwrap(),
        Box::new(|d| {
            let p = oxinfer::ltx::Pipeline::load(oxinfer::ltx::Paths::resolve(d)?)?;
            let mut prm = oxinfer::ltx::Params::new("a cat");
            (prm.width, prm.height, prm.frames, prm.two_stage) = (64, 32, Some(9), false);
            p.generate(&prm, &mut |_: &str, _, _| {})?;
            Ok(())
        }),
    );
    add(
        "ltx23",
        &|d| oxinfer::ltx::tiny::write_tiny_release_23(d).unwrap(),
        Box::new(|d| {
            let mut o = oxinfer::ltx::FetchOptions::default();
            o.own_text_encoder = true;
            let mut paths = oxinfer::ltx::locate(&d.to_string_lossy(), None, &o, None)?;
            paths.text_encoder = Some(d.join(oxinfer::ltx::v23::GEMMA_DIR));
            let p = oxinfer::ltx::Pipeline::load(paths)?;
            let mut prm = oxinfer::ltx::Params::new("a cat");
            (prm.width, prm.height, prm.frames, prm.two_stage) = (64, 32, Some(9), false);
            p.generate(&prm, &mut |_: &str, _, _| {})?;
            Ok(())
        }),
    );
    add(
        "h3-image",
        &|d| oxinfer::minimax_h3::tiny::write_tiny_image_release(d).unwrap(),
        Box::new(|d| {
            let mut p = oxinfer::minimax_h3::Pipeline::load(d, &d.join("text_encoder"))?;
            (p.dit.gpu, p.vae.gpu) = (false, false);
            let mut prm = oxinfer::minimax_h3::Params::new("a cat");
            prm.width = 64;
            prm.height = 64;
            prm.min_area = 64 * 64;
            p.generate(&prm, &mut |_, _| {})?;
            Ok(())
        }),
    );
    add(
        "h3-video",
        &|d| oxinfer::minimax_h3::tiny::write_tiny_video_release(d).unwrap(),
        Box::new(|d| {
            use oxinfer::minimax_h3::video::{Sources, VideoParams, VideoPipeline};
            let mut src = Sources::default();
            src.dir = Some(d.to_path_buf());
            src.text_encoder = d.join("text_encoder");
            let p = VideoPipeline::load_from(&src)?;
            let mut prm = VideoParams::new("a cat");
            prm.size = Some((64, 64));
            prm.frames = 9;
            prm.steps = 2;
            p.generate(&prm, None, &mut |_, _| {})?;
            Ok(())
        }),
    );
    add(
        "longcat-avatar",
        &|d| drop(oxinfer::longcat_avatar::tiny::write_tiny_release(d).unwrap()),
        Box::new(|d| {
            use oxinfer::longcat_avatar::{AvatarParams, AvatarPipeline, Sources};
            let (avatar, base) = (d.join("LongCat-Video-Avatar-1.6"), d.join("LongCat-Video"));
            let p = AvatarPipeline::load(&Sources::new(avatar, base, false, oxinfer::model::Quant::Bf16))?;
            let mut prm = AvatarParams::default();
            prm.prompt = "a person speaking".into();
            prm.speech = vec![tone(16000, 16000.0)];
            prm.size = Some((64, 48));
            prm.frames = 9;
            (prm.distill, prm.steps) = (false, 2);
            p.generate(&prm, &mut |_| {})?;
            Ok(())
        }),
    );
    add(
        "cohere-asr",
        &|d| oxinfer::cohere_asr::tiny::write(d).unwrap(),
        Box::new(|d| {
            let mut o = oxinfer::whisper::TranscriberOptions::default();
            o.device = DevicePref::Cpu;
            let t = oxinfer::whisper::Transcriber::load_dir(d, &o)?;
            let mut o = oxinfer::whisper::TranscribeOptions::default();
            o.max_new_tokens = Some(2);
            t.transcribe(&tone(16000, 16000.0), &o)?;
            Ok(())
        }),
    );
    add(
        "whisper",
        &|d| oxinfer::whisper::tiny::write(d, 2).unwrap(),
        Box::new(|d| {
            let mut o = oxinfer::whisper::TranscriberOptions::default();
            o.device = DevicePref::Cpu;
            let t = oxinfer::whisper::Transcriber::load_dir(d, &o)?;
            let mut o = oxinfer::whisper::TranscribeOptions::default();
            o.max_new_tokens = Some(2);
            t.transcribe(&tone(16000, 16000.0), &o)?;
            Ok(())
        }),
    );
    add(
        "depth-pro",
        &|d| oxinfer::depth_pro::tiny::write(d),
        Box::new(|d| {
            let mut o = oxinfer::depth_pro::DepthOptions::default();
            o.focal = Some(d.join("focal").to_string_lossy().into_owned());
            o.device = DevicePref::Cpu;
            let m = oxinfer::depth_pro::DepthPro::load(&d.to_string_lossy(), &o)?;
            let img = gray(50, 40);
            m.infer_rgb(&img.rgb, img.width, img.height, None)?;
            Ok(())
        }),
    );
    add(
        "snac",
        &|d| oxinfer::snac::tiny::write(d),
        Box::new(|d| {
            let s = oxinfer::snac::Snac::load(d, &oxinfer::snac::SnacOptions::default())?;
            let codes: [Vec<u32>; 3] = [vec![1, 2], vec![3, 4, 5, 6], (0..8).collect()];
            s.decode(&[&codes[0], &codes[1], &codes[2]], oxinfer::snac::Noise::Seeded(1))?;
            Ok(())
        }),
    );
    for (name, causal) in [("voice-isolator", false), ("voice-isolator-rt", true)] {
        add(
            name,
            &|d| oxinfer::voice_isolator::tiny::write(&d.join("model.safetensors"), causal),
            Box::new(|d| {
                let mut o = oxinfer::voice_isolator::IsolatorOptions::default();
                o.device = DevicePref::Cpu;
                let vi = oxinfer::voice_isolator::VoiceIsolator::load_file(&d.join("model.safetensors"), &o)?;
                vi.isolate(&tone(1600, 1600.0), 1600, &Default::default())?;
                Ok(())
            }),
        );
    }
    add(
        "ocria",
        &|d| oxinfer::ocria::tiny::write(d),
        Box::new(|d| {
            let mut o = oxinfer::ocria::OcrOptions::default();
            o.scripts = oxinfer::ocria::parse_scripts("latin")?;
            o.device = DevicePref::Cpu;
            let m = oxinfer::ocria::Ocria::load(d.to_str().unwrap(), &o)?;
            let img = gray(96, 64);
            m.ocr_rgb(&img.rgb, img.width, img.height, &oxinfer::ocria::OcrRunOptions::plain())?;
            Ok(())
        }),
    );
    for (name, chroma) in [("flux1-transformer", false), ("chroma-transformer", true)] {
        add(
            name,
            &|d| oxinfer::flux::tiny::write_transformer(d, chroma).unwrap(),
            Box::new(oxinfer::flux::tiny::run_transformer),
        );
    }
    add(
        "step1x-transformer",
        &|d| oxinfer::step1x::tiny::write_transformer(d).unwrap(),
        Box::new(oxinfer::step1x::tiny::run_transformer),
    );
    add(
        "qwen-image-transformer",
        &|d| oxinfer::qwen_image::tiny::write_transformer(d).unwrap(),
        Box::new(oxinfer::qwen_image::tiny::run_transformer),
    );
    add(
        "sd-unet",
        &|d| oxinfer::sd::tiny::write_unet(d).unwrap(),
        Box::new(oxinfer::sd::tiny::run_unet),
    );
    add(
        "sd-pipeline",
        &|d| oxinfer::sd::tiny::write_pipeline(d).unwrap(),
        Box::new(oxinfer::sd::tiny::run_pipeline),
    );
    add(
        "sdxl-pipeline",
        &|d| oxinfer::sd::tiny::write_xl_pipeline(d).unwrap(),
        Box::new(oxinfer::sd::tiny::run_pipeline),
    );
    for (name, chroma) in [("flux1-pipeline", false), ("chroma-pipeline", true)] {
        add(
            name,
            &|d| oxinfer::flux::tiny::write_pipeline(d, chroma).unwrap(),
            Box::new(oxinfer::flux::tiny::run_pipeline),
        );
    }
    add(
        "qwen-image-pipeline",
        &|d| oxinfer::qwen_image::tiny::write_pipeline(d).unwrap(),
        Box::new(oxinfer::qwen_image::tiny::run_pipeline),
    );
    add(
        "qwen-image-edit",
        &|d| oxinfer::qwen_image::tiny::write_edit_pipeline(d).unwrap(),
        Box::new(oxinfer::qwen_image::tiny::run_edit_pipeline),
    );
    add(
        "zonos",
        &|d| oxinfer::zonos::tiny::write_release(d).unwrap(),
        Box::new(oxinfer::zonos::tiny::run_release),
    );
    add(
        "janus-pro",
        &|d| oxinfer::janus::tiny::write_pro(d).unwrap(),
        Box::new(oxinfer::janus::tiny::run_pro),
    );
    add(
        "janus-pro-und",
        &|d| oxinfer::janus::tiny::write_pro_und(d).unwrap(),
        Box::new(oxinfer::janus::tiny::run_pro_und),
    );
    add(
        "fish-codec",
        &|d| oxinfer::fish::tiny::write_codec(&d.join("codec.safetensors")).unwrap(),
        Box::new(|d| oxinfer::fish::tiny::run_codec(&d.join("codec.safetensors"))),
    );
    add(
        "arktts-codec",
        &|d| oxinfer::arktts::tiny::write_codec(&d.join("codec.safetensors"), 3).unwrap(),
        Box::new(|d| oxinfer::arktts::tiny::run_codec(&d.join("codec.safetensors"))),
    );
    add(
        "lfm3-omni-codec",
        &|d| {
            oxinfer::lfm3_omni::tiny::write_config(d).unwrap();
            oxinfer::lfm3_omni::tiny::write_codec(d).unwrap();
        },
        Box::new(oxinfer::lfm3_omni::tiny::run_codec),
    );
    add(
        "janus-flow",
        &|d| oxinfer::janus::tiny::write_flow(d).unwrap(),
        Box::new(oxinfer::janus::tiny::run_flow),
    );
    add(
        "fish-tower",
        &|d| oxinfer::fish::tiny::write_tower(d).unwrap(),
        Box::new(oxinfer::fish::tiny::run_tower),
    );
    add(
        "nemotron-image-vit",
        &|d| oxinfer::nemotron_image::tiny::write_vit(d).unwrap(),
        Box::new(oxinfer::nemotron_image::tiny::run_vit),
    );
    add(
        "nemotron-image",
        &|d| oxinfer::nemotron_image::tiny::write_pipeline(d).unwrap(),
        Box::new(oxinfer::nemotron_image::tiny::run_pipeline),
    );
    add(
        "moss-transformer",
        &|d| oxinfer::moss_image::tiny::write_transformer(d).unwrap(),
        Box::new(oxinfer::moss_image::tiny::run_transformer),
    );
    add(
        "orpheus",
        &|d| oxinfer::tts::tiny::write(d).unwrap(),
        Box::new(oxinfer::tts::tiny::run),
    );
    add(
        "bagel",
        &|d| oxinfer::bagel::tiny::write(d).unwrap(),
        Box::new(oxinfer::bagel::tiny::run),
    );
    add(
        "bagel-pipeline",
        &|d| oxinfer::bagel::tiny::write_pipeline(d).unwrap(),
        Box::new(oxinfer::bagel::tiny::run_pipeline),
    );
    add(
        "janus-llm",
        &|d| oxinfer::janus::tiny::write(d).unwrap(),
        Box::new(oxinfer::janus::tiny::run),
    );
    add(
        "arktts-lm",
        &|d| oxinfer::arktts::tiny::write(d).unwrap(),
        Box::new(oxinfer::arktts::tiny::run),
    );
    add(
        "haru-codec",
        &|d| oxinfer::haru::tiny::write_codec(d).unwrap(),
        Box::new(oxinfer::haru::tiny::run_codec),
    );
    add(
        "haru-head",
        &|d| oxinfer::haru::tiny::write_head(d).unwrap(),
        Box::new(oxinfer::haru::tiny::run_head),
    );
    add(
        "omnigen2-transformer",
        &|d| oxinfer::omnigen2::tiny::write_transformer(d).unwrap(),
        Box::new(oxinfer::omnigen2::tiny::run_transformer),
    );
    add(
        "lfm3-omni",
        &|d| oxinfer::lfm3_omni::tiny::write_parts(d).unwrap(),
        Box::new(oxinfer::lfm3_omni::tiny::run_parts),
    );
    add(
        "cellgemma",
        &|d| oxinfer::cellgemma::tiny::write_tiny(d, 1).unwrap(),
        Box::new(|d| {
            let mut o = oxinfer::engine::EngineOptions::default();
            o.set("device", "cpu")?;
            o.set("prompt_cache", "off")?;
            let mut e = oxinfer::engine::Engine::load(d.to_str().unwrap(), &o)?;
            let mut req = oxinfer::cellgemma::PerturbationRequest::new("tiny", "Gene knockdown: {kg:MYC}");
            req.max_tokens = 2;
            e.perturb(&req, &mut |_| oxinfer::engine::Flow::Continue)?;
            Ok(())
        }),
    );
    out
}

/// The JSON files of a model folder that hold its configuration (not its tokenizer's
/// vocabulary or a shard index), recursively.
fn config_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            if p.is_dir() {
                stack.push(p);
            } else if name.ends_with(".json")
                && !name.starts_with("tokenizer")
                && !name.ends_with(".index.json")
                && !["vocab.json", "special_tokens_map.json", "added_tokens.json"].contains(&name.as_str())
            {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// The cases of a config: each number set to each edge value, each container emptied, each key
/// removed (`None`: emptied; a string: removed).
fn config_cases(base: &Value) -> Vec<(String, Option<Value>)> {
    let (mut ptrs, mut containers) = (Vec::new(), Vec::new());
    numbers(base, String::new(), &mut ptrs, &mut containers);
    let values = [
        json!(0),
        json!(1),
        json!(3),
        json!(1u64 << 20),
        json!(1u64 << 32),
        json!(u64::MAX),
        json!(-1),
        json!(1e300),
    ];
    ptrs.iter()
        .flat_map(|p| values.iter().map(move |v| (p.clone(), Some(v.clone()))))
        .chain(containers.iter().map(|p| (p.clone(), None)))
        .chain(
            ptrs.iter()
                .chain(&containers)
                // (A file's top level is not removed: a file that is a list, OCRia's charsets.)
                .filter(|p| !p.is_empty())
                .map(|p| (p.clone(), Some(Value::String("<removed>".into())))),
        )
        .collect()
}

/// `base` with the case applied.
fn apply_case(base: &Value, p: &str, v: &Option<Value>) -> Value {
    let mut c = base.clone();
    match v {
        Some(Value::String(_)) => {
            let (parent, key) = p.rsplit_once('/').unwrap();
            let parent = if parent.is_empty() { Some(&mut c) } else { c.pointer_mut(parent) };
            match parent.unwrap() {
                Value::Object(m) => drop(m.remove(&key.replace("~1", "/").replace("~0", "~"))),
                Value::Array(a) => drop(a.remove(key.parse::<usize>().unwrap())),
                _ => unreachable!(),
            }
        }
        Some(v) => *c.pointer_mut(p).unwrap() = v.clone(),
        None => match c.pointer_mut(p).unwrap() {
            Value::Array(a) => a.clear(),
            Value::Object(m) => m.clear(),
            _ => unreachable!(),
        },
    }
    c
}

/// A configuration of a model folder: a JSON file, or a JSON object a safetensors file's
/// metadata holds under a key (LTX-2.5's parts carry theirs so).
struct ConfigDoc(PathBuf, Option<String>);

impl ConfigDoc {
    fn name(&self, dir: &Path) -> String {
        let rel = self.0.strip_prefix(dir).unwrap().display().to_string();
        self.1.as_ref().map_or(rel.clone(), |k| format!("{rel}[{k}]"))
    }

    fn header(b: &[u8]) -> (Value, usize) {
        let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
        (serde_json::from_slice(&b[8..8 + n]).unwrap(), 8 + n)
    }

    fn read(&self) -> Option<Value> {
        let b = std::fs::read(&self.0).unwrap();
        match &self.1 {
            None => serde_json::from_slice(&b).ok(),
            Some(k) => serde_json::from_str(Self::header(&b).0["__metadata__"][k].as_str()?).ok(),
        }
    }

    /// Writes `v` in place of the configuration, the rest as in `raw` (the file's bytes).
    fn write(&self, raw: &[u8], v: &Value) {
        let out = match &self.1 {
            None => serde_json::to_vec(v).unwrap(),
            Some(k) => {
                let (mut h, end) = Self::header(raw);
                h["__metadata__"][k] = v.to_string().into();
                let h = serde_json::to_vec(&h).unwrap();
                let mut out = (h.len() as u64).to_le_bytes().to_vec();
                out.extend(h);
                out.extend(&raw[end..]);
                out
            }
        };
        std::fs::write(&self.0, out).unwrap();
    }
}

/// The configurations of a model folder: its JSON files ([`config_files`]) and the JSON
/// objects in its safetensors files' metadata.
fn config_docs(dir: &Path) -> Vec<ConfigDoc> {
    let mut out: Vec<ConfigDoc> = config_files(dir).into_iter().map(|f| ConfigDoc(f, None)).collect();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(&d).unwrap().map(|e| e.unwrap().path()).collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|e| e == "safetensors") {
                let b = std::fs::read(&p).unwrap();
                let Some(meta) = ConfigDoc::header(&b).0.get("__metadata__").cloned() else {
                    continue;
                };
                for (k, v) in meta.as_object().into_iter().flatten() {
                    if v.as_str()
                        .and_then(|s| serde_json::from_str::<Value>(s).ok())
                        .is_some_and(|j| j.is_object())
                    {
                        out.push(ConfigDoc(p.clone(), Some(k.clone())));
                    }
                }
            }
        }
    }
    out
}

/// Released models' configurations pass the size checks ([`oxinfer::config::parse_config`]):
/// every configuration file (`*config*.json`, `params.json`, `model_index.json`; not a
/// tokenizer's) under `LOADER_CONFIGS` (a folder of downloaded configurations, e.g. a hub cache).
#[test]
#[ignore = "needs LOADER_CONFIGS=<a folder of released models' configurations>"]
fn released_configs_pass_the_size_checks() {
    let root = PathBuf::from(std::env::var("LOADER_CONFIGS").expect("LOADER_CONFIGS"));
    let (mut n, mut bad) = (0, Vec::new());
    for f in config_files(&root) {
        let name = f.file_name().unwrap().to_string_lossy();
        if !(name.contains("config") || name == "params.json" || name == "model_index.json") {
            continue;
        }
        let b = std::fs::read(&f).unwrap();
        if serde_json::from_slice::<Value>(&b).is_err() {
            continue;
        }
        n += 1;
        // (What the image, video and audio families read theirs with: the sizes and the
        // magnitudes.)
        if let Err(e) = oxinfer::config::parse_config(&b) {
            bad.push(format!("{}: {e}", f.display()));
        }
    }
    eprintln!("{n} configurations, {} refused", bad.len());
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Released checkpoints of the families whose loaders round 4 checked against their configs
/// still load: each folder under `LOADER_RELEASED` (hub cache entries or links to them, named
/// `org--repo`) whose name says which family it is, loaded on the CPU (the weights mapped).
#[test]
#[ignore = "needs LOADER_RELEASED=<a folder of released checkpoints>"]
fn released_media_models_load() {
    use oxinfer::platform::DevicePref;
    let root = PathBuf::from(std::env::var("LOADER_RELEASED").expect("LOADER_RELEASED"));
    // Cache metadata can have the same model name as the checkpoint.
    // Follow links to directories so a test can select a subset of models.
    let mut entries: Vec<PathBuf> = std::fs::read_dir(&root)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.is_dir())
        .collect();
    entries.sort();
    let (mut n, mut bad) = (0, Vec::new());
    for dir in entries {
        let name = dir.file_name().unwrap().to_string_lossy().to_lowercase();
        let r: Option<anyhow::Result<()>> = if name.contains("whisper") {
            let mut o = oxinfer::whisper::TranscriberOptions::default();
            o.device = DevicePref::Cpu;
            Some(oxinfer::whisper::Transcriber::load_dir(&dir, &o).map(drop))
        } else if name.contains("depthpro") && !name.contains("focal") {
            let mut o = oxinfer::depth_pro::DepthOptions::default();
            (o.focal, o.device) = (None, DevicePref::Cpu);
            Some(oxinfer::depth_pro::DepthPro::load(&dir.to_string_lossy(), &o).map(drop))
        } else if name.contains("snac") {
            Some(oxinfer::snac::Snac::load(&dir, &Default::default()).map(drop))
        } else if name.contains("ocria") {
            let mut o = oxinfer::ocria::OcrOptions::default();
            o.device = DevicePref::Cpu;
            Some(oxinfer::ocria::Ocria::load(&dir.to_string_lossy(), &o).map(drop))
        } else if name.contains("kromoss") || name.contains("moss-image") {
            let lora = oxinfer::moss_image::lora::LoraSet::default();
            let t = dir.join("transformer");
            Some(oxinfer::moss_image::transformer::Transformer::load(&t, oxinfer::model::Quant::Bf16, &lora, false).map(drop))
        } else if name.contains("sd-turbo") || name.contains("stable-diffusion") || name.contains("xl") {
            Some(oxinfer::sd::Pipeline::load(&dir).map(drop))
        } else {
            None
        };
        let Some(r) = r else { continue };
        n += 1;
        match r {
            Ok(()) => eprintln!("{}: loads", dir.display()),
            Err(e) => {
                eprintln!("{}: {e:#}", dir.display());
                bad.push(format!("{}: {e:#}", dir.display()));
            }
        }
    }
    eprintln!("{n} checkpoints, {} refused", bad.len());
    assert!(n > 0, "no checkpoint of these families under {}", root.display());
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Values in the configurations of an image, video or audio family that crashed, hung or
/// over-allocated at load (or in a short run) before the checks (found by
/// `sweep_media_configs`): each must be an error now. (A configuration in a safetensors file's
/// metadata is named `file[key]`.)
#[test]
fn media_configs_with_bad_sizes_are_errors() {
    const AUDIO_VAE: &str = "vae/ltx-2.5-audio-vae-bf16.safetensors[config]";
    const GEMMA: &str = "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors[gemma_config]";
    const AVATAR: &str = "LongCat-Video-Avatar-1.6/base_model/config.json";
    let cases: &[(&str, &str, &str, Value)] = &[
        ("sd3", "text_encoder/config.json", "/num_attention_heads", json!(3)),
        ("sd3", "text_encoder/config.json", "/hidden_size", json!(3)),
        ("sd3", "text_encoder/config.json", "/num_hidden_layers", json!(1u64 << 20)),
        ("sd3", "text_encoder_2/config.json", "/hidden_size", json!(1)),
        ("sd3", "text_encoder_3/config.json", "/d_kv", json!(1)),
        ("sd3", "text_encoder_3/config.json", "/num_heads", json!(3)),
        ("sd3", "text_encoder_3/config.json", "/pad_token_id", json!(1u64 << 20)),
        ("sd3", "transformer/config.json", "/pos_embed_max_size", json!(u64::MAX)),
        ("flux2", "transformer/config.json", "/timestep_guidance_channels", json!(3)),
        ("flux2", "transformer/config.json", "/axes_dims_rope/0", json!(u64::MAX)),
        ("kandinsky-sr", "transformer/config.json", "/num_visual_blocks", json!(0)),
        ("kandinsky-sr", "transformer/config.json", "/in_visual_dim", json!(u64::MAX)),
        ("h3-image", "transformer/config.json", "/patch_size/1", json!(0)),
        ("h3-image", "transformer/config.json", "/rope_freq_dim", json!(1u64 << 32)),
        ("h3-image", "vae/config.json", "/decoder_rope_dim_ratio", json!(3)),
        ("h3-image", "vae/config.json", "/decoder_num_layers", json!(1u64 << 20)),
        ("h3-image", "vae/config.json", "/vae_tile_size", json!(1)),
        ("h3-video", "scheduler/scheduler_config.json", "/shift", json!(0)),
        ("h3-video", "vae/config.json", "/clip_length", json!(1)),
        ("h3-video", "vae/config.json", "/clip_length", json!(3)),
        ("longcat-avatar", AVATAR, "/out_channels", json!(3)),
        ("longcat-avatar", AVATAR, "/depth", json!(1u64 << 20)),
        ("longcat-avatar", AVATAR, "/model_max_length", json!(0)),
        ("longcat-avatar", AVATAR, "/caption_channels", json!(0)),
        ("longcat-avatar", AVATAR, "/audio_window", json!(0)),
        ("longcat-avatar", AVATAR, "/context_tokens", json!(3)),
        ("longcat-avatar", "LongCat-Video/vae/config.json", "/dim_mult/0", json!(u64::MAX)),
        ("cohere-asr", "generation_config.json", "/decoder_start_token_id", json!(1u64 << 20)),
        (
            "cohere-asr",
            "processor_config.json",
            "/feature_extractor/max_audio_clip_s",
            json!(0),
        ),
        ("cellgemma", "config.json", "/vocab_size_per_layer_input", json!(u64::MAX)),
        ("ltx", AUDIO_VAE, "/audio_vae/model/params/ddconfig/z_channels", json!(0)),
        ("ltx", AUDIO_VAE, "/audio_vae/model/params/ddconfig/mel_bins", json!(3)),
        ("ltx", AUDIO_VAE, "/vocoder/vocoder/upsample_rates/1", json!(0)),
        ("ltx", AUDIO_VAE, "/vocoder/bwe/hop_length", json!(1u64 << 20)),
        ("ltx", AUDIO_VAE, "/vocoder/bwe/input_sampling_rate", json!(1)),
        (
            "ltx",
            "vae/ltx-2.5-video-vae-conv-bf16.safetensors[config]",
            "/vae/patch_size",
            json!(0),
        ),
        ("ltx", GEMMA, "/text_config/num_kv_shared_layers", json!(3)),
        ("ltx", GEMMA, "/text_config/bos_token_id", json!(1u64 << 20)),
        ("whisper", "generation_config.json", "/decoder_start_token_id", json!(1u64 << 20)),
        ("whisper", "generation_config.json", "/no_timestamps_token_id", json!(0)),
        ("whisper", "generation_config.json", "/no_timestamps_token_id", json!(1u64 << 32)),
        ("whisper", "generation_config.json", "/lang_to_id/<|en|>", json!(u64::MAX)),
        ("whisper", "generation_config.json", "/task_to_id/transcribe", json!(1u64 << 20)),
        ("depth-pro", "config.json", "/reassembled_blocks/0", json!(1)),
        ("depth-pro", "config.json", "/reassembled_blocks/3", json!(0)),
        ("snac", "config.json", "/vq_strides/1", json!(0)),
        ("flux1-transformer", "config.json", "/in_channels", json!(3)),
        ("flux1-transformer", "config.json", "/attention_head_dim", json!(3)),
        ("flux1-transformer", "config.json", "/num_attention_heads", json!(1)),
        ("flux1-transformer", "config.json", "/joint_attention_dim", json!(3)),
        ("flux1-transformer", "config.json", "/pooled_projection_dim", json!(1)),
        ("flux1-transformer", "config.json", "/axes_dims_rope/0", json!(3)),
        ("flux1-transformer", "config.json", "/axes_dims_rope/0", json!(-1)),
        ("flux1-transformer", "config.json", "/axes_dims_rope", json!([4, 6, 6, 0])),
        ("chroma-transformer", "config.json", "/approximator_layers", json!(1u64 << 20)),
        ("step1x-transformer", "config.json", "/timestep_in_dim", json!(3)),
        ("step1x-transformer", "config.json", "/num_attention_heads", json!(1)),
        ("sd-unet", "config.json", "/attention_head_dim", json!(3)),
        ("sd-unet", "config.json", "/attention_head_dim", json!(1u64 << 20)),
        ("sd-unet", "config.json", "/attention_head_dim", json!(-1)),
        ("sd-unet", "config.json", "/cross_attention_dim", json!(3)),
        ("sd-unet", "config.json", "/block_out_channels", json!([])),
        ("sd-unet", "config.json", "/block_out_channels", json!([32])),
        ("sd-pipeline", "scheduler/scheduler_config.json", "/num_train_timesteps", json!(0)),
        ("sd-pipeline", "tokenizer/tokenizer_config.json", "/model_max_length", json!(0)),
        ("sd-pipeline", "tokenizer/tokenizer_config.json", "/model_max_length", json!(16)),
        ("sd-pipeline", "tokenizer/vocab.json", "/a<~1w>", json!(1u64 << 20)),
        ("sd3", "tokenizer_2/vocab.json", "/<|endoftext|>", json!(4000)),
        (
            "flux1-pipeline",
            "tokenizer_2/tokenizer.json",
            "/post_processor/special_tokens/<~1s>/ids/0",
            json!(5000),
        ),
        ("nemotron-image-vit", "config.json", "/layers", json!(1u64 << 20)),
        ("nemotron-image-vit", "config.json", "/clamp_range/0", json!(3)),
        // (A vision tower's blocks sized by the config before its weights were read.)
        (
            "qwen-image-edit",
            "text_encoder/config.json",
            "/vision_config/depth",
            json!(1u64 << 20),
        ),
        ("moss-transformer", "config.json", "/freq_dim", json!(3)),
        ("moss-transformer", "config.json", "/num_heads", json!(0)),
        ("moss-transformer", "config.json", "/text_dim", json!(3)),
        ("bagel", "vit_config.json", "/num_attention_heads", json!(-1)),
        ("arktts-lm", "config.json", "/semantic_begin_id", json!(1u64 << 20)),
        ("arktts-lm", "config.json", "/semantic_end_id", json!(3)),
        ("arktts-lm", "config.json", "/eos_token_id", json!(1u64 << 20)),
        ("arktts-lm", "config.json", "/codec_sample_rate", json!(0)),
        ("arktts-lm", "config.json", "/codec_sample_rate", json!(1u64 << 31)),
        ("haru-codec", "config.json", "/codec/latent_dim", json!(0)),
        ("haru-head", "config.json", "/head/num_steps", json!(1u64 << 20)),
        ("omnigen2-transformer", "config.json", "/multiple_of", json!(0)),
        ("lfm3-omni", "config.json", "/audio_eos_code", json!(17)),
        ("lfm3-omni", "config.json", "/audio_token_id", json!(1u64 << 20)),
        ("lfm3-omni", "audio_tokenizer/config.json", "/fsq_levels/0", json!(0)),
        ("lfm3-omni", "audio_tokenizer/config.json", "/stft_frame_stack", json!(0)),
        ("lfm3-omni", "audio_tokenizer/config.json", "/stft_hop_length", json!(0)),
        ("lfm3-omni", "audio_tokenizer/config.json", "/sampling_rate", json!(0)),
        (
            "lfm3-omni",
            "config.json",
            "/audio_encoder_config/text_config/block_multiple_of",
            json!(0),
        ),
        (
            "lfm3-omni",
            "config.json",
            "/audio_encoder_config/text_config/num_attention_heads",
            json!(0),
        ),
    ];
    let dirs = media_dirs();
    // (A case that hangs fails the test rather than holding it.)
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        let mut current = String::new();
        loop {
            match rx.recv_timeout(Duration::from_secs(120)) {
                Ok(c) if c.is_empty() => return,
                Ok(c) => current = c,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    eprintln!("HANG on {current}");
                    std::process::exit(3);
                }
                Err(_) => return,
            }
        }
    });
    let mut bad = Vec::new();
    for (i, (name, file, p, v)) in cases.iter().enumerate() {
        let (_, orig, run) = dirs.iter().find(|m| m.0 == *name).unwrap();
        // Each case changes a copy of the folder: a model loaded from the folder may keep its
        // files mapped a while, and Windows refuses to rewrite a mapped file (os error 1224).
        let copy = orig.with_file_name(format!("{name}-case{i}"));
        copy_dir(orig, &copy);
        let dir = &copy;
        let doc = match file.split_once('[') {
            Some((f, k)) => ConfigDoc(dir.join(f), Some(k.trim_end_matches(']').to_string())),
            None => ConfigDoc(dir.join(file), None),
        };
        let raw = std::fs::read(&doc.0).unwrap();
        let base = doc.read().unwrap_or_else(|| panic!("{name} {file}"));
        assert!(base.pointer(p).is_some(), "{name} {file} {p}");
        doc.write(&raw, &apply_case(&base, p, &Some(v.clone())));
        tx.send(format!("{name} {file} {p} = {v}")).unwrap();
        let r = guarded(|| run(dir));
        // (A file still mapped on Windows stays behind until the scratch folder goes.)
        std::fs::remove_dir_all(&copy).ok();
        if r != Ok(false) {
            bad.push(format!("{name} {file} {p} = {v}: {r:?}"));
        }
    }
    tx.send(String::new()).unwrap();
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Copies the folder `from` to `to` (created), files and subfolders.
fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let (src, dst) = (e.path(), to.join(e.file_name()));
        if src.is_dir() {
            copy_dir(&src, &dst);
        } else {
            std::fs::copy(&src, &dst).unwrap();
        }
    }
}

#[test]
#[ignore = "every number of the image, video and audio families' tiny JSON files set to edge values, the model loaded and run"]
fn sweep_media_configs() {
    let only = std::env::var("SWEEP_ONLY").ok();
    static CASE: std::sync::Mutex<Option<(Instant, String)>> = std::sync::Mutex::new(None);
    std::thread::spawn(|| {
        loop {
            std::thread::sleep(Duration::from_secs(1));
            if let Some((t, c)) = CASE.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
                && t.elapsed() > Duration::from_secs(60)
            {
                eprintln!("HANG on {c}");
                std::process::exit(3);
            }
        }
    });
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|info| {
        if std::env::var("SWEEP_VERBOSE").is_ok() {
            eprintln!("  panic at {info}");
        }
    }));
    let (mut failures, mut runs, mut loaded, start) = (Vec::new(), 0usize, 0usize, Instant::now());
    for (name, dir, run) in media_dirs() {
        if only.as_deref().is_some_and(|o| !o.split(',').any(|o| o == name)) {
            continue;
        }
        let t = Instant::now();
        match guarded(|| run(&dir)) {
            Ok(true) => {}
            r => {
                let e = run(&dir).err().map(|e| format!("{e:#}"));
                panic!("{name}: the fixture does not load: {r:?} {e:?}")
            }
        }
        let docs = config_docs(&dir);
        eprintln!(
            "{name}: one run in {:?}; {:?}",
            t.elapsed(),
            docs.iter().map(|d| d.name(&dir)).collect::<Vec<_>>()
        );
        for doc in docs {
            let rel = doc.name(&dir);
            let raw = std::fs::read(&doc.0).unwrap();
            let Some(base) = doc.read() else {
                continue;
            };
            for (p, v) in config_cases(&base) {
                doc.write(&raw, &apply_case(&base, &p, &v));
                let v = v.map_or("emptied".to_string(), |v| v.to_string());
                runs += 1;
                let case = format!("{name} {rel} {p} = {v}");
                if std::env::var("SWEEP_VERBOSE").is_ok() {
                    eprintln!("case {case}");
                }
                *CASE.lock().unwrap() = Some((Instant::now(), case.clone()));
                let r = guarded(|| run(&dir));
                *CASE.lock().unwrap() = None;
                loaded += usize::from(r == Ok(true));
                if let Err(e) = r {
                    eprintln!("FOUND {case}: {e}");
                    failures.push(format!("{case}: {e}"));
                }
            }
            std::fs::write(&doc.0, &raw).unwrap();
        }
    }
    std::panic::set_hook(prev);
    eprintln!("{runs} loads ({loaded} ran) in {:?}, {} failures", start.elapsed(), failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ---------------------------------------------------------------------------------------------
// Demucs: the constructor's arguments a checkpoint carries, against its weights

/// The tiny HTDemucs checkpoint of the family's tests (`tests/data/htdemucs_tiny.th`).
fn demucs_tiny() -> Vec<u8> {
    std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/htdemucs_tiny.th")).unwrap()
}

/// Loads a Demucs checkpoint from its bytes on the CPU and separates 0.3 s of a stereo tone.
fn run_demucs(b: &[u8]) -> anyhow::Result<()> {
    let mut o = oxinfer::demucs::DemucsOptions::default();
    o.device = oxinfer::platform::DevicePref::Cpu;
    let mut bag = oxinfer::demucs::Bag::default();
    bag.models = vec!["tiny".into()];
    let m = oxinfer::demucs::Demucs::load_bytes("tiny", &[b], &bag, &o)?;
    let x = tone(13230, 44100.0);
    m.separate(&[x.clone(), x], 44100, &Default::default())?;
    Ok(())
}

/// A pickled value: an integer (`BININT` or `LONG1`), a float (`BINFLOAT`) or None.
fn pk_value(v: &Value) -> Vec<u8> {
    match v {
        Value::Number(n) if n.is_f64() => {
            let mut o = vec![b'G'];
            o.extend(n.as_f64().unwrap().to_be_bytes());
            o
        }
        Value::Number(n) => {
            let i = n.as_i64().map_or_else(|| n.as_u64().unwrap() as i128, i128::from);
            if let Ok(i) = i32::try_from(i) {
                let mut o = vec![b'J'];
                o.extend(i.to_le_bytes());
                o
            } else {
                let mut o = vec![0x8a, 9];
                o.extend(&i.to_le_bytes()[..9]);
                o
            }
        }
        _ => vec![b'N'],
    }
}

/// The checkpoint `b` with the constructor's argument `key` set to `v` (a pair appended to the
/// `kwargs` dictionary: the last pair of a key is the one kept).
fn demucs_with(b: &[u8], key: &str, v: &Value) -> Vec<u8> {
    let mut entries = zip_read(b).unwrap();
    let pkl = &mut entries.iter_mut().find(|e| e.0.ends_with("data.pkl")).unwrap().1;
    // The kwargs' SETITEMS: the `u` before the key "state".
    let state = find(pkl, b"\x05\x00\x00\x00state") - 1;
    let at = pkl[..state].iter().rposition(|&c| c == b'u').unwrap();
    let mut pair = vec![b'X'];
    pair.extend((key.len() as u32).to_le_bytes());
    pair.extend(key.as_bytes());
    pair.extend(pk_value(v));
    pkl.splice(at..at, pair);
    let refs: Vec<(&str, &[u8])> = entries.iter().map(|(n, d)| (n.as_str(), d.as_slice())).collect();
    zip_stored(&refs)
}

/// The constructor's arguments the loader reads ([`oxinfer::demucs`]'s `from_kwargs`).
const DEMUCS_KWARGS: &[&str] = &[
    "audio_channels",
    "bottom_channels",
    "cac",
    "channels",
    "channels_time",
    "context",
    "context_enc",
    "dconv_comp",
    "dconv_depth",
    "dconv_mode",
    "depth",
    "emb_scale",
    "freq_emb",
    "growth",
    "kernel_size",
    "multi_freqs",
    "nfft",
    "norm_groups",
    "norm_starts",
    "rewrite",
    "samplerate",
    "segment",
    "stride",
    "t_cross_first",
    "t_emb",
    "t_gelu",
    "t_group_norm",
    "t_heads",
    "t_layer_scale",
    "t_layers",
    "t_max_period",
    "t_norm_first",
    "t_norm_in",
    "t_norm_in_group",
    "t_norm_out",
    "t_sin_random_shift",
    "t_sparse_cross_attn",
    "t_sparse_self_attn",
    "t_weight_pos_embed",
];

/// The edge values each argument is set to.
fn demucs_values() -> Vec<Value> {
    vec![
        json!(0),
        json!(1),
        json!(3),
        json!(1u64 << 20),
        json!(1u64 << 32),
        json!(u64::MAX),
        json!(-1),
        json!(1e300),
        json!(0.5),
        Value::Null,
    ]
}

/// Arguments of the Demucs checkpoint that crashed or over-allocated at load (or in a short
/// separation) before the checks (found by `sweep_demucs_kwargs`): each must be an error now.
#[test]
fn demucs_kwargs_with_bad_values_are_errors() {
    let cases: &[(&str, Value)] = &[
        ("context", json!(1u64 << 32)),
        ("context_enc", json!(1u64 << 32)),
        ("norm_groups", json!(0)),
        ("norm_groups", json!(1u64 << 20)),
        ("samplerate", json!(1u64 << 20)),
    ];
    let base = demucs_tiny();
    assert_eq!(guarded(|| run_demucs(&base)), Ok(true));
    // (A case that hangs fails the test rather than holding it.)
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        let mut current = String::new();
        loop {
            match rx.recv_timeout(Duration::from_secs(60)) {
                Ok(c) if c.is_empty() => return,
                Ok(c) => current = c,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    eprintln!("HANG on {current}");
                    std::process::exit(3);
                }
                Err(_) => return,
            }
        }
    });
    let mut bad = Vec::new();
    for (k, v) in cases {
        tx.send(format!("demucs {k} = {v}")).unwrap();
        let r = guarded(|| run_demucs(&demucs_with(&base, k, v)));
        if r != Ok(false) {
            bad.push(format!("{k} = {v}: {r:?}"));
        }
    }
    tx.send(String::new()).unwrap();
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
#[ignore = "every constructor argument of the tiny Demucs checkpoint set to edge values, the model loaded and run"]
fn sweep_demucs_kwargs() {
    static CASE: std::sync::Mutex<Option<(Instant, String)>> = std::sync::Mutex::new(None);
    std::thread::spawn(|| {
        loop {
            std::thread::sleep(Duration::from_secs(1));
            if let Some((t, c)) = CASE.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
                && t.elapsed() > Duration::from_secs(60)
            {
                eprintln!("HANG on {c}");
                std::process::exit(3);
            }
        }
    });
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|info| {
        if std::env::var("SWEEP_VERBOSE").is_ok() {
            eprintln!("  panic at {info}");
        }
    }));
    let base = demucs_tiny();
    assert_eq!(guarded(|| run_demucs(&base)), Ok(true), "the fixture does not run");
    let (mut failures, mut runs, mut loaded, start) = (Vec::new(), 0usize, 0usize, Instant::now());
    for k in DEMUCS_KWARGS {
        for v in demucs_values() {
            let b = demucs_with(&base, k, &v);
            runs += 1;
            let case = format!("demucs {k} = {v}");
            *CASE.lock().unwrap() = Some((Instant::now(), case.clone()));
            let r = guarded(|| run_demucs(&b));
            *CASE.lock().unwrap() = None;
            loaded += usize::from(r == Ok(true));
            if let Err(e) = r {
                eprintln!("FOUND {case}: {e}");
                failures.push(format!("{case}: {e}"));
            }
        }
    }
    std::panic::set_hook(prev);
    eprintln!("{runs} loads ({loaded} ran) in {:?}, {} failures", start.elapsed(), failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ---------------------------------------------------------------------------------------------
// GGUF models: their metadata values against their tensors

/// A GGUF file split for rewriting its metadata: the pairs (key, type, value bytes), the
/// tensor table and the data, with the alignment the file was written at.
struct GgufParts {
    version: u32,
    n_tensors: u64,
    kvs: Vec<(String, u32, Vec<u8>)>,
    tensors: Vec<u8>,
    align: usize,
    data: Vec<u8>,
}

/// The bytes of a GGUF value of type `t` at `b[*at..]`, advancing `at`.
fn gguf_skip(b: &[u8], at: &mut usize, t: u32) {
    let u64_at = |at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
    match t {
        0 | 1 | 7 => *at += 1,
        2 | 3 => *at += 2,
        4..=6 => *at += 4,
        10..=12 => *at += 8,
        8 => *at += 8 + u64_at(*at) as usize,
        9 => {
            let et = u32::from_le_bytes(b[*at..*at + 4].try_into().unwrap());
            let n = u64_at(*at + 4);
            *at += 12;
            for _ in 0..n {
                gguf_skip(b, at, et);
            }
        }
        _ => panic!("type {t}"),
    }
}

fn gguf_split(b: &[u8]) -> GgufParts {
    let version = u32::from_le_bytes(b[4..8].try_into().unwrap());
    let n_tensors = u64::from_le_bytes(b[8..16].try_into().unwrap());
    let n_kv = u64::from_le_bytes(b[16..24].try_into().unwrap());
    let mut at = 24;
    let mut kvs = Vec::new();
    let mut align = 32;
    for _ in 0..n_kv {
        let n = u64::from_le_bytes(b[at..at + 8].try_into().unwrap()) as usize;
        let k = String::from_utf8(b[at + 8..at + 8 + n].to_vec()).unwrap();
        at += 8 + n;
        let t = u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        at += 4;
        let start = at;
        gguf_skip(b, &mut at, t);
        if k == "general.alignment" {
            align = u32::from_le_bytes(b[start..start + 4].try_into().unwrap()) as usize;
        }
        kvs.push((k, t, b[start..at].to_vec()));
    }
    let t0 = at;
    for _ in 0..n_tensors {
        let n = u64::from_le_bytes(b[at..at + 8].try_into().unwrap()) as usize;
        at += 8 + n;
        let nd = u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize;
        at += 4 + 8 * nd + 4 + 8;
    }
    let tensors = b[t0..at].to_vec();
    let data = b[at.next_multiple_of(align)..].to_vec();
    GgufParts {
        version,
        n_tensors,
        kvs,
        tensors,
        align,
        data,
    }
}

fn gguf_join(p: &GgufParts) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend(p.version.to_le_bytes());
    b.extend(p.n_tensors.to_le_bytes());
    b.extend((p.kvs.len() as u64).to_le_bytes());
    for (k, t, v) in &p.kvs {
        put_str(&mut b, k);
        b.extend(t.to_le_bytes());
        b.extend(v);
    }
    b.extend(&p.tensors);
    b.resize(b.len().next_multiple_of(p.align), 0);
    b.extend(&p.data);
    b
}

/// A number as a GGUF scalar of type `t` (cut to its width).
fn gguf_num(t: u32, v: u64) -> Vec<u8> {
    match t {
        0 | 1 | 7 => vec![v as u8],
        2 | 3 => (v as u16).to_le_bytes().to_vec(),
        4 | 5 => (v as u32).to_le_bytes().to_vec(),
        6 => (v as f32).to_le_bytes().to_vec(),
        12 => (v as f64).to_le_bytes().to_vec(),
        _ => v.to_le_bytes().to_vec(),
    }
}

/// A mutation of a metadata pair: what it is, and the pair's new type and value (None removes
/// it).
type GgufCase = (String, Option<(u32, Vec<u8>)>);

/// The mutations of one metadata pair.
fn gguf_cases(t: u32, v: &[u8]) -> Vec<GgufCase> {
    let mut out: Vec<GgufCase> = vec![("removed".into(), None)];
    let ints = [0u64, 1, 3, 1 << 20, u64::MAX];
    match t {
        0..=5 | 10 | 11 => {
            out.extend(ints.iter().map(|&n| (format!("{n}"), Some((t, gguf_num(t, n))))));
            out.push(("u64 2^32".into(), Some((10, (1u64 << 32).to_le_bytes().to_vec()))));
            out.push(("i64 -1".into(), Some((11, (-1i64).to_le_bytes().to_vec()))));
        }
        6 | 12 => {
            for f in [0.0f64, -1.0, 1e30, f64::NAN, f64::INFINITY] {
                let b = if t == 6 {
                    (f as f32).to_le_bytes().to_vec()
                } else {
                    f.to_le_bytes().to_vec()
                };
                out.push((format!("{f}"), Some((t, b))));
            }
        }
        7 => out.push(("flipped".into(), Some((7, vec![v[0] ^ 1])))),
        8 => {
            for s in ["", "x"] {
                let mut b = Vec::new();
                put_str(&mut b, s);
                out.push((format!("{s:?}"), Some((8, b))));
            }
            // A tokenizer.json carried as a string (Zonos's backbone): its ids, tokens and merges.
            if let Ok(j) = serde_json::from_slice::<Value>(&v[8..])
                && j.get("model").is_some()
            {
                for (what, m) in tokenizer_json_cases(&j) {
                    let mut b = Vec::new();
                    put_str(&mut b, &m.to_string());
                    out.push((format!("tokenizer {what}"), Some((8, b))));
                }
            }
        }
        9 => {
            let et = u32::from_le_bytes(v[..4].try_into().unwrap());
            let n = u64::from_le_bytes(v[4..12].try_into().unwrap());
            let mut empty = v[..4].to_vec();
            empty.extend(0u64.to_le_bytes());
            out.push(("emptied".into(), Some((9, empty))));
            if n > 1 {
                // The first entry alone.
                let mut at = 12;
                gguf_skip(v, &mut at, et);
                let mut one = v[..4].to_vec();
                one.extend(1u64.to_le_bytes());
                one.extend(&v[12..at]);
                out.push(("first entry only".into(), Some((9, one))));
                // All but the last.
                let mut at = 12;
                for _ in 0..n - 1 {
                    gguf_skip(v, &mut at, et);
                }
                let mut cut = v[..4].to_vec();
                cut.extend((n - 1).to_le_bytes());
                cut.extend(&v[12..at]);
                out.push(("last entry dropped".into(), Some((9, cut))));
            }
            // Strings (a vocabulary's tokens, its merges): the first entry emptied, huge, made
            // the second's (a duplicate token) or a merge of unknown tokens.
            if n > 1 && et == 8 {
                let mut at = 12;
                gguf_skip(v, &mut at, 8);
                let (first_end, mut second_end) = (at, at);
                gguf_skip(v, &mut second_end, 8);
                let second = String::from_utf8_lossy(&v[first_end + 8..second_end]).to_string();
                for (what, s) in [
                    ("\"\"", String::new()),
                    ("huge", huge_str()),
                    ("the second", second),
                    ("\"zz qq\"", "zz qq".into()),
                ] {
                    let mut b = v[..12].to_vec();
                    put_str(&mut b, &s);
                    b.extend(&v[first_end..]);
                    out.push((format!("[0] = {what}"), Some((9, b))));
                }
            }
            // Numbers: the first entry set to edge values.
            if n > 0 && matches!(et, 0..=6 | 10..=12) {
                for x in [0u64, 3, 1 << 20, u64::MAX] {
                    let mut b = v.to_vec();
                    let w = gguf_num(et, x);
                    b[12..12 + w.len()].copy_from_slice(&w);
                    out.push((format!("[0] = {x}"), Some((9, b))));
                }
            }
        }
        _ => {}
    }
    out
}

/// The tiny GGUF models the engine loads (the families whose GGUF writer gives a whole model,
/// tokenizer included), each alone in its folder.
fn gguf_models() -> Vec<(&'static str, PathBuf)> {
    let root = scratch("loader-gguf-models");
    let mut out = Vec::new();
    let mut add = |name: &'static str, write: &dyn Fn(&Path, &Path)| {
        let src = root.join(format!("{name}-src"));
        let d = root.join(name);
        std::fs::create_dir_all(&src).unwrap();
        std::fs::create_dir_all(&d).unwrap();
        let f = d.join(format!("{name}.gguf"));
        write(&src, &f);
        out.push((name, f));
    };
    use oxinfer::*;
    for (name, fork) in [("mistral5", false), ("mistral5-fork", true)] {
        add(name, &|src, f| {
            let mut p = mistral5::tiny::tiny_params(mistral5::tiny::TINY_VOCAB, json!({}));
            p["moe"]["experts_fake_quant"] = Value::Null;
            mistral5::tiny::write_tiny(src, &p).unwrap();
            mistral5::tiny::write_tiny_gguf(src, f, fork).unwrap();
        });
    }
    add("ds41", &|src, f| {
        deepseek4::tiny::write_chat(src, true, json!({})).unwrap();
        deepseek4::tiny::write_gguf(src, f).unwrap();
    });
    add("glimmer", &|src, f| {
        glimmer::tiny::write_engine_model(src).unwrap();
        glimmer::tiny::write_tiny_gguf(src, f).unwrap();
    });
    add("nemotron", &|src, f| {
        nemotron::tiny::write_engine_model(src, json!({}));
        let c = nemotron::NemotronConfig::load(src).unwrap();
        nemotron::tiny::write_gguf(src, f, &c, false).unwrap();
    });
    add("gemma3", &|src, f| {
        gemma3_tiny::write(src, &gemma3_tiny::config(json!({}))).unwrap();
        gemma3_tiny::write_gguf(src, f, &|_, _| None).unwrap();
    });
    add("qwen3moe", &|src, f| {
        qwen::tiny::write_qwen3_moe(src).unwrap();
        qwen::tiny::write_qwen3_moe_gguf(src, f, &|_, _| None).unwrap();
    });
    add("zonos-lm", &|_, f| zonos::tiny::write_lm(f).unwrap());
    add("zonos-codec", &|_, f| zonos::tiny::write_codec(f).unwrap());
    add("zonos-speaker", &|_, f| zonos::tiny::write_speaker(f).unwrap());
    out
}

/// Loads and runs the GGUF file `f` of the family `name` of [`gguf_models`]: in the engine, or
/// (a family the engine does not load) with its own loader. As [`load_model`].
fn run_gguf(name: &str, f: &Path) -> Result<bool, String> {
    match name {
        "zonos-lm" => guarded(|| oxinfer::zonos::tiny::run_lm(f)),
        "zonos-codec" => guarded(|| oxinfer::zonos::tiny::run_codec(f)),
        "zonos-speaker" => guarded(|| oxinfer::zonos::tiny::run_speaker(f)),
        _ => load_model(f, false),
    }
}

/// Metadata values of a family's GGUF that crashed, hung or over-allocated at load (or in the
/// first steps) before the checks (found by `sweep_gguf_metadata`): each must be an error now.
#[test]
fn gguf_metadata_with_bad_values_are_errors() {
    // (model, key, the case's name as gguf_cases gives it)
    let cases: &[(&str, &str, &str)] = &[
        ("ds41", "deepseek41.hyper_connection.count", "1048576"),
        ("ds41", "deepseek41.hyper_connection.sinkhorn_iterations", "18446744073709551615"),
        ("ds41", "deepseek41.ple.ngram_size", "i64 -1"),
        ("ds41", "deepseek41.ple.heads_per_ngram", "i64 -1"),
        ("ds41", "deepseek41.ple.head_offsets", "[0] = 1048576"),
        ("zonos-lm", "zonos3.condition.count", "u64 2^32"),
        ("zonos-codec", "mossdual_istft.n_codebooks", "0"),
        ("zonos-codec", "mossdual_istft.stage.in_dim", "emptied"),
        ("zonos-codec", "mossdual_istft.stage.n_head", "last entry dropped"),
        ("zonos-codec", "mossdual_istft.stage.n_head", "[0] = 0"),
        ("zonos-codec", "mossdual_istft.stage.n_head", "[0] = 1048576"),
        ("zonos-codec", "mossdual_istft.stage.patch", "first entry only"),
        ("zonos-speaker", "mect_spk.frame_shift", "0"),
        ("zonos-speaker", "mect_spk.frame_shift", "1"),
        ("zonos-speaker", "mect_spk.frame_shift", "3"),
        ("zonos-speaker", "mect_spk.sample_rate", "0"),
        ("zonos-speaker", "mect_spk.sample_rate", "1048576"),
    ];
    let models = gguf_models();
    // (A case that hangs fails the test rather than holding it.)
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        let mut current = String::new();
        loop {
            match rx.recv_timeout(Duration::from_secs(60)) {
                Ok(c) if c.is_empty() => return,
                Ok(c) => current = c,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    eprintln!("HANG on {current}");
                    std::process::exit(3);
                }
                Err(_) => return,
            }
        }
    });
    let mut bad = Vec::new();
    for (n, (name, key, what)) in cases.iter().enumerate() {
        let (_, f) = models.iter().find(|m| m.0 == *name).unwrap();
        let base = std::fs::read(f).unwrap();
        let mut p = gguf_split(&base);
        let i = p.kvs.iter().position(|kv| kv.0 == *key).unwrap_or_else(|| panic!("{name} {key}"));
        let (_, m) = gguf_cases(p.kvs[i].1, &p.kvs[i].2)
            .into_iter()
            .find(|c| c.0 == *what)
            .unwrap_or_else(|| panic!("{name} {key} {what}"));
        match m {
            Some((t, v)) => (p.kvs[i].1, p.kvs[i].2) = (t, v),
            None => drop(p.kvs.remove(i)),
        }
        // (Under its own name: the headers are cached by path.)
        let m = f.with_file_name(format!("{name}-case-{n}.gguf"));
        std::fs::write(&m, gguf_join(&p)).unwrap();
        tx.send(format!("{name} {key} {what}")).unwrap();
        let r = run_gguf(name, &m);
        let _ = std::fs::remove_file(&m);
        if r != Ok(false) {
            bad.push(format!("{name} {key} {what}: {r:?}"));
        }
    }
    tx.send(String::new()).unwrap();
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
#[ignore = "every metadata value of the families' tiny GGUF files mutated, the model loaded and run"]
fn sweep_gguf_metadata() {
    let only = std::env::var("SWEEP_ONLY").ok();
    static CASE: std::sync::Mutex<Option<(Instant, String)>> = std::sync::Mutex::new(None);
    std::thread::spawn(|| {
        loop {
            std::thread::sleep(Duration::from_secs(1));
            if let Some((t, c)) = CASE.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
                && t.elapsed() > Duration::from_secs(60)
            {
                eprintln!("HANG on {c}");
                std::process::exit(3);
            }
        }
    });
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|info| {
        if std::env::var("SWEEP_VERBOSE").is_ok() {
            eprintln!("  panic at {info}");
        }
    }));
    let (mut failures, mut runs, mut loaded, start) = (Vec::new(), 0usize, 0usize, Instant::now());
    for (name, f) in gguf_models() {
        if only.as_deref().is_some_and(|o| !o.split(',').any(|o| o == name)) {
            continue;
        }
        let base = std::fs::read(&f).unwrap();
        let parts = gguf_split(&base);
        assert_eq!(gguf_join(&parts), base, "{name}: the split does not rebuild the file");
        match run_gguf(name, &f) {
            Ok(true) => {}
            r => {
                let mut o = oxinfer::engine::EngineOptions::default();
                o.set("device", "cpu").unwrap();
                let e = oxinfer::engine::Engine::load(f.to_str().unwrap(), &o)
                    .err()
                    .map(|e| format!("{e:#}"));
                panic!("{name}: the fixture does not load: {r:?} {e:?}")
            }
        }
        for i in 0..parts.kvs.len() {
            let (key, t, v) = &parts.kvs[i];
            for (what, m) in gguf_cases(*t, v) {
                let mut p = gguf_split(&base);
                match m {
                    Some((t, v)) => (p.kvs[i].1, p.kvs[i].2) = (t, v),
                    None => drop(p.kvs.remove(i)),
                }
                // (Each under its own name: the headers are cached by path.)
                let m = f.with_file_name(format!("{name}-{runs}.gguf"));
                std::fs::write(&m, gguf_join(&p)).unwrap();
                runs += 1;
                let case = format!("{name} {key} {what}");
                if std::env::var("SWEEP_VERBOSE").is_ok() {
                    eprintln!("case {case}");
                }
                *CASE.lock().unwrap() = Some((Instant::now(), case.clone()));
                let r = run_gguf(name, &m);
                *CASE.lock().unwrap() = None;
                let _ = std::fs::remove_file(&m);
                loaded += usize::from(r == Ok(true));
                if let Err(e) = r {
                    eprintln!("FOUND {case}: {e}");
                    failures.push(format!("{case}: {e}"));
                }
            }
        }
    }
    std::panic::set_hook(prev);
    eprintln!("{runs} loads ({loaded} ran) in {:?}, {} failures", start.elapsed(), failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ---------------------------------------------------------------------------------------------
// Tokenizer and vocabulary files: their ids, tokens and merges against the tables they index

/// Whether `p` is a tokenizer or vocabulary file (`tokenizer.json` and its config, CLIP's
/// `vocab.json` + `merges.txt`, WordPiece's `vocab.txt`, Tekken, tiktoken, SentencePiece).
fn is_tokenizer_file(p: &Path) -> bool {
    let name = p.file_name().unwrap().to_string_lossy();
    [
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "vocab.txt",
        "special_tokens_map.json",
        "added_tokens.json",
        "tekken.json",
        "tiktoken.model",
        "spiece.model",
        "tokenizer.model",
    ]
    .contains(&name.as_ref())
        || name.ends_with(".tiktoken")
}

/// The tokenizer files of a model folder ([`is_tokenizer_file`]), recursively.
fn tokenizer_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else if is_tokenizer_file(&p) {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// A string past any token's length (a merge, a token, a template of 64 KiB).
fn huge_str() -> String {
    "ab".repeat(1 << 15)
}

/// The mutations of a tokenizer JSON file: each id set past the vocabulary, negative, past u32
/// or to another type; each token emptied, made huge or unknown; each list emptied or with its
/// first entry twice; each key removed. Long lists and maps (vocabularies, merges, added
/// tokens): their first two entries and their last.
fn tokenizer_json_cases(base: &Value) -> Vec<(String, Value)> {
    fn walk(v: &Value, at: String, out: &mut Vec<(String, Option<Value>)>) {
        let numbers = [
            json!(0),
            json!(-1),
            json!(1u64 << 20),
            json!(u32::MAX),
            json!(1u64 << 32),
            json!(1.5),
            json!("0"),
            Value::Null,
        ];
        let strings = [
            json!(""),
            json!(huge_str()),
            json!("<nope> zz"),
            json!("{{ x"),
            json!(5),
            Value::Null,
        ];
        let mut set = |vals: &[Value]| out.extend(vals.iter().map(|x| (at.clone(), Some(x.clone()))));
        match v {
            Value::Number(_) => set(&numbers),
            Value::String(_) => set(&strings),
            Value::Bool(b) => set(&[json!(!b), json!("true")]),
            Value::Null => set(&[json!(0), json!(""), json!([]), json!({})]),
            Value::Array(a) => {
                set(&[json!([]), json!(5), json!({})]);
                if let Some(first) = a.first() {
                    let mut twice = a.clone();
                    twice.insert(1, first.clone());
                    out.push((format!("{at} (first twice)"), Some(Value::Array(twice))));
                }
                let n = a.len();
                for i in [0, 1, n.saturating_sub(1)]
                    .into_iter()
                    .filter(|&i| i < n)
                    .collect::<std::collections::BTreeSet<_>>()
                {
                    walk(&a[i], format!("{at}/{i}"), out);
                }
            }
            Value::Object(m) => {
                set(&[json!({}), json!(5), json!([])]);
                let n = m.len();
                // (A vocabulary: its first two entries, its last, the prompts' letters and the
                // first few markup tokens the chat templates write.)
                let mut markup = 0;
                for (i, (k, v)) in m.iter().enumerate() {
                    let used = ["a", "b", "\u{120}", "\u{2581}"].contains(&k.as_str())
                        || (k.starts_with('<') && k.len() > 2 && {
                            markup += 1;
                            markup <= 4
                        });
                    if n > 16 && i >= 2 && i + 1 < n && !used {
                        continue;
                    }
                    let p = format!("{at}/{}", k.replace('~', "~0").replace('/', "~1"));
                    out.push((p.clone(), None));
                    walk(v, p, out);
                }
            }
        }
    }
    let mut cases = Vec::new();
    walk(base, String::new(), &mut cases);
    cases
        .into_iter()
        .filter(|(p, _)| !p.is_empty())
        .map(|(p, v)| {
            let mut c = base.clone();
            let what = match &v {
                None => format!("{p} removed"),
                Some(x) => {
                    let s = x.to_string();
                    format!(
                        "{p} = {}",
                        if s.len() > 40 {
                            format!("{}.. ({} bytes)", &s[..20], s.len())
                        } else {
                            s
                        }
                    )
                }
            };
            let p = p.trim_end_matches(" (first twice)");
            match v {
                None => {
                    let (parent, key) = p.rsplit_once('/').unwrap();
                    let parent = if parent.is_empty() { Some(&mut c) } else { c.pointer_mut(parent) };
                    if let Some(Value::Object(m)) = parent {
                        m.remove(&key.replace("~1", "/").replace("~0", "~"));
                    }
                }
                Some(x) => *c.pointer_mut(p).unwrap() = x,
            }
            (what, c)
        })
        .collect()
}

/// The mutations of a line-based vocabulary (`merges.txt`, `vocab.txt`, tiktoken's `<base64>
/// <rank>` lines): the file emptied, cut or not UTF-8, its first lines and last removed,
/// doubled, emptied or replaced, the ranks past the table or negative.
fn tokenizer_text_cases(raw: &[u8]) -> Vec<(String, Vec<u8>)> {
    let text = String::from_utf8_lossy(raw);
    let lines: Vec<&str> = text.lines().collect();
    let join = |l: &[String]| (l.join("\n") + "\n").into_bytes();
    let mut out: Vec<(String, Vec<u8>)> = vec![
        ("emptied".into(), Vec::new()),
        ("cut in half".into(), raw[..raw.len() / 2].to_vec()),
        ("not UTF-8".into(), [raw, b"\xff\xfe\n"].concat()),
        ("every line 64 times".into(), raw.repeat(64)),
    ];
    let n = lines.len();
    for i in [0, 1, n.saturating_sub(1)]
        .into_iter()
        .filter(|&i| i < n)
        .collect::<std::collections::BTreeSet<_>>()
    {
        let mut with = |what: &str, f: &dyn Fn(&mut Vec<String>)| {
            let mut l: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
            f(&mut l);
            out.push((format!("line {i} {what}"), join(&l)));
        };
        with("removed", &|l| drop(l.remove(i)));
        with("doubled", &|l| l.insert(i, l[i].clone()));
        for r in ["", "a", "zz qq", "a b c", "\u{0} \u{0}", "YQ== -1", "YQ== 4294967296", "!!! 0"] {
            with(&format!("= {r:?}"), &|l| l[i] = r.to_string());
        }
        with("huge", &|l| l[i] = format!("{} b", huge_str()));
        // A rank (`<token> <rank>`) set to edge values.
        if let Some((tok, rank)) = lines[i].rsplit_once(' ')
            && rank.parse::<u64>().is_ok()
        {
            for r in ["0", "1048576", "4294967295", "4294967296", "-1", "18446744073709551616"] {
                with(&format!("rank {r}"), &|l| l[i] = format!("{tok} {r}"));
            }
        }
    }
    out
}

/// A protobuf varint.
fn pb_varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// The fields of a protobuf message: (field number, wire type, the field's bytes: key and
/// payload, the payload's start in them).
type PbField = (u64, u8, Vec<u8>, usize);

fn pb_fields(b: &[u8]) -> Option<Vec<PbField>> {
    let varint = |at: &mut usize| -> Option<u64> {
        let mut v = 0u64;
        for s in (0..64).step_by(7) {
            let x = *b.get(*at)?;
            *at += 1;
            v |= ((x & 0x7f) as u64) << s;
            if x & 0x80 == 0 {
                return Some(v);
            }
        }
        None
    };
    let mut out = Vec::new();
    let mut at = 0;
    while at < b.len() {
        let start = at;
        let key = varint(&mut at)?;
        let payload = at - start;
        match key & 7 {
            0 => drop(varint(&mut at)?),
            1 => at += 8,
            2 => {
                let n = varint(&mut at)? as usize;
                at += n;
            }
            5 => at += 4,
            _ => return None,
        }
        out.push((key >> 3, (key & 7) as u8, b.get(start..at)?.to_vec(), payload));
    }
    Some(out)
}

/// A length-delimited protobuf field.
fn pb_bytes(field: u64, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    pb_varint(field << 3 | 2, &mut out);
    pb_varint(payload.len() as u64, &mut out);
    out.extend(payload);
    out
}

/// The mutations of a SentencePiece model (a protobuf): the file cut; its first messages and
/// last removed, doubled or with a length past the end; in them each number set to edge values
/// (piece types, unknown id, model type), each string emptied or not UTF-8, each score NaN.
fn tokenizer_proto_cases(raw: &[u8]) -> Vec<(String, Vec<u8>)> {
    let mut out: Vec<(String, Vec<u8>)> = vec![
        ("emptied".into(), Vec::new()),
        ("cut in half".into(), raw[..raw.len() / 2].to_vec()),
        ("last byte cut".into(), raw[..raw.len() - 1].to_vec()),
    ];
    let Some(fields) = pb_fields(raw) else { return out };
    let n = fields.len();
    let rebuild = |i: usize, f: Option<Vec<u8>>, extra: Option<Vec<u8>>| {
        let mut b = Vec::new();
        for (j, (_, _, bytes, _)) in fields.iter().enumerate() {
            if j == i {
                b.extend(f.iter().flatten());
                b.extend(extra.iter().flatten());
            } else {
                b.extend(bytes);
            }
        }
        b
    };
    // Each kind of top-level field: its first two and its last.
    let mut picked = Vec::new();
    for num in fields.iter().map(|f| f.0).collect::<std::collections::BTreeSet<_>>() {
        let of: Vec<usize> = (0..n).filter(|&i| fields[i].0 == num).collect();
        picked.extend([of[0], of[of.len().min(2) - 1], of[of.len() - 1]]);
    }
    picked.sort();
    picked.dedup();
    for i in picked {
        let (num, wire, bytes, at) = &fields[i];
        out.push((format!("field {i} ({num}) removed"), rebuild(i, None, None)));
        out.push((
            format!("field {i} ({num}) doubled"),
            rebuild(i, Some(bytes.clone()), Some(bytes.clone())),
        ));
        if *wire != 2 {
            continue;
        }
        let mut long = Vec::new();
        pb_varint(num << 3 | 2, &mut long);
        pb_varint(u32::MAX as u64, &mut long);
        long.extend(
            &bytes[at + {
                let mut k = *at;
                while bytes[k] & 0x80 != 0 {
                    k += 1;
                }
                k + 1 - at
            }..],
        );
        out.push((format!("field {i} ({num}) length past the end"), rebuild(i, Some(long), None)));
        // Inside: the payload's own fields.
        let mut k = *at;
        while bytes[k] & 0x80 != 0 {
            k += 1;
        }
        let payload = &bytes[k + 1..];
        let Some(inner) = pb_fields(payload) else { continue };
        for (j, (inum, iwire, ibytes, iat)) in inner.iter().enumerate() {
            let mut variants: Vec<(String, Vec<u8>)> = vec![("removed".into(), Vec::new())];
            let key = &ibytes[..*iat];
            match iwire {
                0 => {
                    for v in [0u64, 7, 99, 1 << 20, u32::MAX as u64, 1 << 40, u64::MAX] {
                        let mut b = key.to_vec();
                        pb_varint(v, &mut b);
                        variants.push((format!("= {v}"), b));
                    }
                }
                5 => {
                    for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
                        variants.push((format!("= {v}"), [key, &v.to_le_bytes()[..]].concat()));
                    }
                }
                2 => {
                    for (w, s) in [("\"\"", &b""[..]), ("not UTF-8", &b"\xff\xfe"[..]), ("huge", huge_str().as_bytes())] {
                        variants.push((format!("= {w}"), pb_bytes(*inum, s)));
                    }
                }
                _ => {}
            }
            for (w, f) in variants {
                let mut p = Vec::new();
                for (jj, (_, _, b, _)) in inner.iter().enumerate() {
                    p.extend(if jj == j { &f } else { b });
                }
                out.push((
                    format!("field {i} ({num}) / {j} ({inum}) {w}"),
                    rebuild(i, Some(pb_bytes(*num, &p)), None),
                ));
            }
        }
    }
    out
}

/// The safetensors file `raw` with the bytes of tensor `name` replaced by `b` (the other
/// tensors moved after it, the metadata kept).
fn st_replace_tensor(raw: &[u8], name: &str, b: &[u8]) -> Vec<u8> {
    let n = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let header: serde_json::Map<String, Value> = serde_json::from_slice(&raw[8..8 + n]).unwrap();
    let data = &raw[8 + n..];
    let mut entries: Vec<(String, Value)> = header.into_iter().collect();
    entries.sort_by_key(|(_, e)| e["data_offsets"][0].as_u64().unwrap_or(0));
    let (mut out_h, mut out_d) = (serde_json::Map::new(), Vec::new());
    for (k, mut e) in entries {
        if k == "__metadata__" {
            out_h.insert(k, e);
            continue;
        }
        let [s0, s1] = [0, 1].map(|i| e["data_offsets"][i].as_u64().unwrap() as usize);
        let bytes = if k == name { b } else { &data[s0..s1] };
        let start = out_d.len();
        out_d.extend_from_slice(bytes);
        if k == name {
            e["shape"] = json!([b.len()]);
        }
        e["data_offsets"] = json!([start, out_d.len()]);
        out_h.insert(k, e);
    }
    st_bytes(&Value::Object(out_h), &out_d)
}

/// The tokenizers a folder's safetensors files carry as a byte tensor (`tokenizer_json`, LTX's
/// text encoder): the file and the tensor's name.
fn embedded_tokenizers(dir: &Path) -> Vec<(PathBuf, String)> {
    let mut out = Vec::new();
    for f in safetensors_files(dir) {
        let raw = std::fs::read(&f).unwrap();
        let n = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let header: serde_json::Map<String, Value> = serde_json::from_slice(&raw[8..8 + n]).unwrap();
        for (k, e) in &header {
            if k.starts_with("tokenizer") && e["dtype"] == "U8" {
                out.push((f.clone(), k.clone()));
            }
        }
    }
    out
}

/// The mutations of a tokenizer file, by its kind.
fn tokenizer_file_cases(p: &Path, raw: &[u8]) -> Vec<(String, Vec<u8>)> {
    let name = p.file_name().unwrap().to_string_lossy();
    if name.ends_with(".json") {
        let Ok(base) = serde_json::from_slice::<Value>(raw) else {
            return Vec::new();
        };
        let mut out: Vec<(String, Vec<u8>)> = tokenizer_json_cases(&base)
            .into_iter()
            .map(|(w, v)| (w, serde_json::to_vec(&v).unwrap()))
            .collect();
        out.push(("emptied".into(), Vec::new()));
        out.push(("cut in half".into(), raw[..raw.len() / 2].to_vec()));
        out
    } else if name.ends_with("spiece.model") || (name == "tokenizer.model" && pb_fields(raw).is_some()) {
        tokenizer_proto_cases(raw)
    } else {
        tokenizer_text_cases(raw)
    }
}

/// The pieces of a Unigram `tokenizer.json` (T5's) as a SentencePiece model: the control pieces
/// those its added tokens name, `<extra_id_N>` dropped (the loader adds them back).
fn spiece_from(tok: &Value) -> Vec<u8> {
    let special: Vec<&str> = tok["added_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["content"].as_str().unwrap())
        .collect();
    let mut out = Vec::new();
    for p in tok["model"]["vocab"].as_array().unwrap() {
        let text = p[0].as_str().unwrap();
        if text.starts_with("<extra_id_") {
            continue;
        }
        let mut m = Vec::new();
        m.extend(pb_bytes(1, text.as_bytes()));
        m.push(2 << 3 | 5);
        m.extend((p[1].as_f64().unwrap() as f32).to_le_bytes());
        m.push(3 << 3);
        pb_varint(
            if text == "<unk>" {
                2
            } else if special.contains(&text) {
                3
            } else {
                1
            },
            &mut m,
        );
        out.extend(pb_bytes(1, &m));
    }
    let mut trainer = vec![3 << 3, 1];
    pb_varint(40 << 3, &mut trainer);
    pb_varint(tok["model"]["unk_id"].as_u64().unwrap_or(0), &mut trainer);
    out.extend(pb_bytes(2, &trainer));
    out
}

/// The folders whose tokenizer files the sweep mutates: the engine's ([`model_dirs`]), the media
/// families' that carry a tokenizer ([`media_dirs`]), Chroma's pipeline with a SentencePiece
/// model in place of its T5 `tokenizer.json`, and tiktoken and Tekken folders.
type TokRun = Box<dyn Fn(&Path) -> Result<bool, String>>;

fn tokenizer_dirs() -> Vec<(String, PathBuf, TokRun)> {
    run_dirs()
        .into_iter()
        .filter(|d| !tokenizer_files(&d.1).is_empty() || !embedded_tokenizers(&d.1).is_empty())
        .collect()
}

/// Every tiny folder the sweeps run: the engine's, the media families', and the tokenizer
/// variants of [`tokenizer_dirs`].
fn run_dirs() -> Vec<(String, PathBuf, TokRun)> {
    let mut out: Vec<(String, PathBuf, TokRun)> = Vec::new();
    for (name, d) in model_dirs() {
        let image = name.ends_with("vision");
        out.push((name.to_string(), d, Box::new(move |d| load_model(d, image))));
    }
    for (name, d, run) in media_dirs() {
        if name == "chroma-pipeline" {
            let s = d.with_file_name("chroma-pipeline-spiece");
            copy_dir(&d, &s);
            let tj = s.join("tokenizer/tokenizer.json");
            let tok: Value = serde_json::from_slice(&std::fs::read(&tj).unwrap()).unwrap();
            std::fs::write(s.join("tokenizer/spiece.model"), spiece_from(&tok)).unwrap();
            let extra = tok["model"]["vocab"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|p| p[0].as_str().unwrap().starts_with("<extra_id_"))
                .count();
            std::fs::write(
                s.join("tokenizer/tokenizer_config.json"),
                json!({"extra_ids": extra, "eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>"}).to_string(),
            )
            .unwrap();
            std::fs::remove_file(&tj).unwrap();
            out.push((
                "chroma-pipeline-spiece".into(),
                s,
                Box::new(|d| guarded(|| oxinfer::flux::tiny::run_pipeline(d))),
            ));
        }
        out.push((name.to_string(), d, Box::new(move |d| guarded(|| run(d)))));
    }
    // Kimi's tiktoken folder: `tiktoken.model` and its `tokenizer_config.json`.
    let d = scratch("loader-tiktoken");
    std::fs::write(d.join("tiktoken.model"), tiktoken_model(8, 3)).unwrap();
    std::fs::write(
        d.join("tokenizer_config.json"),
        serde_json::to_vec(&json!({
            "added_tokens_decoder": {
                "264": {"content": "[BOS]", "special": true},
                "265": {"content": "[EOS]", "special": true},
            },
            "bos_token": "[BOS]", "eos_token": "[EOS]",
        }))
        .unwrap(),
    )
    .unwrap();
    out.push((
        "tiktoken".into(),
        d,
        Box::new(|d| {
            guarded(|| {
                let t = oxinfer::kimi::tiktoken_tokenizer(d)?;
                use_tokenizer(&t);
                Ok(())
            })
        }),
    ));
    out
}

/// Mutations of a family's tokenizer files that crashed, hung or over-allocated at load (or in
/// the first steps) before the checks (found by `sweep_tokenizer_files`), named as the sweep
/// names them: each must load and run or be refused now.
#[test]
fn tokenizer_files_with_bad_values_are_errors() {
    let cases: &[(&str, &str, &str)] = &[
        // Ids past the embedding table (a token of the prompt, the template's, BOS).
        ("llama", "tokenizer.json", "/model/vocab/a = 1048576"),
        (
            "ds4-vision",
            "tokenizer.json",
            "/model/vocab/<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}> = 1048576",
        ),
        ("flux2", "tokenizer/tokenizer.json", "/model/vocab/<~1think> = 1048576"),
        ("h3-image", "tokenizer/tokenizer.json", "/model/vocab/\u{120} = 1048576"),
        ("janus-pro", "tokenizer.json", "/model/vocab/a = 1048576"),
        ("orpheus", "tokenizer.json", "/model/vocab/\u{120} = 1048576"),
        ("bagel-pipeline", "tokenizer.json", "/model/vocab/a = 1048576"),
        // A normalizer that is not an object.
        ("cohere-asr", "alignment_tokenizer/tokenizer.json", "/normalizer = 5"),
        ("cohere-asr", "alignment_tokenizer/tokenizer.json", "/normalizer = []"),
        // A tokenizer inside a weights file (LTX's text encoder), its ids past the table.
        (
            "ltx",
            "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors[tokenizer_json]",
            "/model/vocab/a = 1048576",
        ),
        // Sentinel tokens a T5 vocabulary is built with.
        (
            "chroma-pipeline-spiece",
            "tokenizer/tokenizer_config.json",
            "/extra_ids = 4294967295",
        ),
    ];
    let dirs = tokenizer_dirs();
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        let mut current = String::new();
        loop {
            match rx.recv_timeout(Duration::from_secs(60)) {
                Ok(c) if c.is_empty() => return,
                Ok(c) => current = c,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    eprintln!("HANG on {current}");
                    std::process::exit(3);
                }
                Err(_) => return,
            }
        }
    });
    let mut bad = Vec::new();
    for (name, rel, what) in cases {
        let (_, dir, run) = dirs.iter().find(|d| d.0 == *name).unwrap_or_else(|| panic!("{name}"));
        // (`file[tensor]`: a tokenizer carried as a byte tensor of a weights file.)
        let (file, tensor) = match rel.split_once('[') {
            Some((f, t)) => (f, Some(t.trim_end_matches(']'))),
            None => (*rel, None),
        };
        let f = dir.join(file);
        let raw = std::fs::read(&f).unwrap();
        let cases = match tensor {
            None => tokenizer_file_cases(&f, &raw),
            Some(t) => {
                let n = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
                let header: Value = serde_json::from_slice(&raw[8..8 + n]).unwrap();
                let [s0, s1] = [0, 1].map(|i| header[t]["data_offsets"][i].as_u64().unwrap() as usize);
                let base: Value = serde_json::from_slice(&raw[8 + n + s0..8 + n + s1]).unwrap();
                tokenizer_json_cases(&base)
                    .into_iter()
                    .map(|(w, v)| (w, st_replace_tensor(&raw, t, &serde_json::to_vec(&v).unwrap())))
                    .collect()
            }
        };
        let (_, b) = cases
            .into_iter()
            .find(|c| c.0 == *what)
            .unwrap_or_else(|| panic!("{name} {rel}: no case {what}"));
        std::fs::write(&f, &b).unwrap();
        tx.send(format!("{name} {rel} {what}")).unwrap();
        let r = run(dir);
        std::fs::write(&f, &raw).unwrap();
        if let Err(e) = r {
            bad.push(format!("{name} {rel} {what}: {e}"));
        }
    }
    tx.send(String::new()).unwrap();
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
#[ignore = "every tokenizer and vocabulary file of the families' tiny folders mutated, the model loaded and run"]
fn sweep_tokenizer_files() {
    let only = std::env::var("SWEEP_ONLY").ok();
    static CASE: std::sync::Mutex<Option<(Instant, String)>> = std::sync::Mutex::new(None);
    std::thread::spawn(|| {
        loop {
            std::thread::sleep(Duration::from_secs(1));
            if let Some((t, c)) = CASE.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
                && t.elapsed() > Duration::from_secs(60)
            {
                eprintln!("HANG on {c}");
                std::process::exit(3);
            }
        }
    });
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|info| {
        if std::env::var("SWEEP_VERBOSE").is_ok() {
            eprintln!("  panic at {info}");
        }
    }));
    let (mut failures, mut runs, mut loaded, start) = (Vec::new(), 0usize, 0usize, Instant::now());
    let mut from = std::env::var("SWEEP_FROM").ok();
    for (name, dir, run) in tokenizer_dirs() {
        if only.as_deref().is_some_and(|o| !o.split(',').any(|o| o == name)) || from.as_deref().is_some_and(|f| f != name) {
            continue;
        }
        from = None;
        let t = Instant::now();
        let r = run(&dir);
        assert_eq!(r, Ok(true), "{name}: the fixture does not load");
        let files = tokenizer_files(&dir);
        eprintln!(
            "{name}: one run in {:?}; {:?}",
            t.elapsed(),
            files
                .iter()
                .map(|f| f.strip_prefix(&dir).unwrap().display().to_string())
                .collect::<Vec<_>>()
        );
        for f in files {
            let rel = f.strip_prefix(&dir).unwrap().display().to_string();
            let raw = std::fs::read(&f).unwrap();
            for (what, b) in tokenizer_file_cases(&f, &raw) {
                let case = format!("{name} {rel} {what}");
                if std::env::var("SWEEP_CASE").is_ok_and(|c| !case.contains(&c)) {
                    continue;
                }
                std::fs::write(&f, &b).unwrap();
                runs += 1;
                if std::env::var("SWEEP_VERBOSE").is_ok() {
                    eprintln!("case {case}");
                }
                *CASE.lock().unwrap() = Some((Instant::now(), case.clone()));
                let r = run(&dir);
                *CASE.lock().unwrap() = None;
                loaded += usize::from(r == Ok(true));
                if let Err(e) = r {
                    eprintln!("FOUND {case}: {e}");
                    failures.push(format!("{case}: {e}"));
                }
            }
            std::fs::write(&f, &raw).unwrap();
        }
        // Tokenizers carried inside a weights file.
        for (f, tensor) in embedded_tokenizers(&dir) {
            let rel = f.strip_prefix(&dir).unwrap().display().to_string();
            let raw = std::fs::read(&f).unwrap();
            let n = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
            let header: Value = serde_json::from_slice(&raw[8..8 + n]).unwrap();
            let [s0, s1] = [0, 1].map(|i| header[&tensor]["data_offsets"][i].as_u64().unwrap() as usize);
            let tj = &raw[8 + n + s0..8 + n + s1];
            let Ok(base) = serde_json::from_slice::<Value>(tj) else { continue };
            for (what, v) in tokenizer_json_cases(&base) {
                let case = format!("{name} {rel}[{tensor}] {what}");
                if std::env::var("SWEEP_CASE").is_ok_and(|c| !case.contains(&c)) {
                    continue;
                }
                std::fs::write(&f, st_replace_tensor(&raw, &tensor, &serde_json::to_vec(&v).unwrap())).unwrap();
                runs += 1;
                if std::env::var("SWEEP_VERBOSE").is_ok() {
                    eprintln!("case {case}");
                }
                *CASE.lock().unwrap() = Some((Instant::now(), case.clone()));
                let r = run(&dir);
                *CASE.lock().unwrap() = None;
                loaded += usize::from(r == Ok(true));
                if let Err(e) = r {
                    eprintln!("FOUND {case}: {e}");
                    failures.push(format!("{case}: {e}"));
                }
            }
            std::fs::write(&f, &raw).unwrap();
        }
    }
    std::panic::set_hook(prev);
    eprintln!("{runs} loads ({loaded} ran) in {:?}, {} failures", start.elapsed(), failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ---------------------------------------------------------------------------------------------
// Weight shapes: each tensor of the tiny folders' safetensors files reshaped, against the sizes
// the loaders expect

/// The mutations of a safetensors file's tensor `name` (the header only, the data stays):
/// removed, one row short, no rows, transposed, flattened, with a dimension added, or 16-bit
/// values read as half as many f32.
fn shape_cases(raw: &[u8], name: &str) -> Vec<(String, Vec<u8>)> {
    let n = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let header: serde_json::Map<String, Value> = serde_json::from_slice(&raw[8..8 + n]).unwrap();
    let data = &raw[8 + n..];
    let e = &header[name];
    let shape: Vec<u64> = e["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    let dtype = e["dtype"].as_str().unwrap().to_string();
    let [start, end] = [0, 1].map(|i| e["data_offsets"][i].as_u64().unwrap());
    let with = |entry: Option<Value>| {
        let mut h = header.clone();
        match entry {
            Some(v) => drop(h.insert(name.to_string(), v)),
            None => drop(h.remove(name)),
        }
        st_bytes(&Value::Object(h), data)
    };
    let entry = |dtype: &str, shape: &[u64], end: u64| json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]});
    let mut out = vec![("removed".to_string(), with(None))];
    if let Some(&rows) = shape.first() {
        let row = (end - start).checked_div(rows).unwrap_or(0);
        let mut s = shape.clone();
        if rows > 0 {
            s[0] = rows - 1;
            out.push(("one row short".into(), with(Some(entry(&dtype, &s, end - row)))));
        }
        s[0] = 0;
        out.push(("no rows".into(), with(Some(entry(&dtype, &s, start)))));
    }
    if shape.len() >= 2 {
        let mut t = shape.clone();
        t.reverse();
        if t != shape {
            out.push(("transposed".into(), with(Some(entry(&dtype, &t, end)))));
        }
        out.push(("flattened".into(), with(Some(entry(&dtype, &[shape.iter().product()], end)))));
    }
    let mut s = shape.clone();
    s.push(1);
    out.push(("a dimension added".into(), with(Some(entry(&dtype, &s, end)))));
    if matches!(dtype.as_str(), "BF16" | "F16")
        && let Some(&last) = shape.last()
        && last % 2 == 0
    {
        let mut s = shape.clone();
        *s.last_mut().unwrap() = last / 2;
        out.push(("read as f32".into(), with(Some(entry("F32", &s, end)))));
    }
    out
}

/// The safetensors files of a folder, recursively.
fn safetensors_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|e| e == "safetensors") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// The tensors of a safetensors file the sweep mutates, each with the cases of [`shape_cases`]
/// it gets: all of them (None) for every tensor of a small file and for 48 tensors spread over a
/// big one (`SHAPE_TENSORS`; its first and last included), and one case (Some(k): the k-th,
/// modulo their count) for each other tensor of a big file: every tensor is reshaped in a run.
/// Which case a tensor gets turns with its place in the file and with `SHAPE_ROTATION` (0 by
/// default), so that runs with other rotations try the other cases.
fn shape_tensors(raw: &[u8]) -> Vec<(String, Option<usize>)> {
    let n = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let header: serde_json::Map<String, Value> = serde_json::from_slice(&raw[8..8 + n]).unwrap();
    let names: Vec<String> = header.keys().filter(|k| *k != "__metadata__").cloned().collect();
    let max = std::env::var("SHAPE_TENSORS").ok().and_then(|v| v.parse().ok()).unwrap_or(48);
    let rotation = std::env::var("SHAPE_ROTATION").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    shape_plan(names, max, rotation)
}

/// [`shape_tensors`] of the tensors `names`, `max` of them swept whole.
fn shape_plan(mut names: Vec<String>, max: usize, rotation: usize) -> Vec<(String, Option<usize>)> {
    names.sort();
    let k = names.len();
    if k <= max {
        return names.into_iter().map(|n| (n, None)).collect();
    }
    let whole: std::collections::BTreeSet<usize> = (0..max).map(|i| i * (k - 1) / (max - 1).max(1)).collect();
    names
        .into_iter()
        .enumerate()
        .map(|(i, n)| (n, (!whole.contains(&i)).then_some(i + rotation)))
        .collect()
}

/// Every tensor of a big file is in [`shape_plan`]: the sampled ones with all their cases, the
/// others with one, the cases turning along the file and with the rotation.
#[test]
fn shape_sweep_covers_every_tensor() {
    let names: Vec<String> = (0..500).map(|i| format!("t.{i:03}")).collect();
    let plan = shape_plan(names.clone(), 48, 0);
    assert_eq!(plan.iter().map(|p| p.0.clone()).collect::<Vec<_>>(), names);
    assert_eq!(plan.iter().filter(|p| p.1.is_none()).count(), 48);
    assert!(plan[0].1.is_none() && plan[499].1.is_none());
    // (Neighbours get different cases; another rotation gives each tensor another one.)
    assert_ne!(plan[1].1.map(|k| k % 7), plan[2].1.map(|k| k % 7));
    let turned = shape_plan(names.clone(), 48, 1);
    assert!(plan.iter().zip(&turned).all(|(a, b)| a.1.is_none() == b.1.is_none()));
    assert!(
        plan.iter()
            .zip(&turned)
            .all(|(a, b)| a.1.is_none() || a.1.map(|k| k % 7) != b.1.map(|k| k % 7))
    );
    let small = shape_plan(names[..40].to_vec(), 48, 3);
    assert!(small.len() == 40 && small.iter().all(|p| p.1.is_none()));
}

/// Tensors of a family's tiny files that crashed, hung or segfaulted the load or the first run
/// once reshaped, before the checks (found by `sweep_tensor_shapes`), named as the sweep names
/// them: each must load and run or be refused now.
#[test]
fn tensor_shapes_that_crashed_are_errors() {
    let cases: &[(&str, &str, &str, &str)] = &[
        ("depth-pro", "focal/model.safetensors", "trunk.blocks.4.gamma_2", "no rows"),
        (
            "depth-pro",
            "focal/model.safetensors",
            "trunk.blocks.0.attn.qkv.weight",
            "transposed",
        ),
        ("depth-pro", "model.safetensors", "decoder.fusions.1.deconv.weight", "transposed"),
        ("depth-pro", "model.safetensors", "head.4.weight", "one row short"),
        ("depth-pro", "model.safetensors", "decoder.convs.0.weight", "one row short"),
        (
            "kandinsky-sr",
            "transformer/diffusion_pytorch_model.safetensors",
            "visual_transformer_blocks.0.feed_forward.out_layer.weight",
            "one row short",
        ),
        (
            "ltx",
            "vae/ltx-2.5-audio-vae-bf16.safetensors",
            "audio_vae.decoder.up.0.block.0.conv1.conv.weight",
            "no rows",
        ),
        (
            "longcat-avatar",
            "LongCat-Video/vae/diffusion_pytorch_model.safetensors",
            "decoder.mid_block.attentions.0.to_qkv.weight",
            "one row short",
        ),
        (
            "longcat-avatar",
            "LongCat-Video/vae/diffusion_pytorch_model.safetensors",
            "quant_conv.weight",
            "flattened",
        ),
        (
            "sd-unet",
            "diffusion_pytorch_model.safetensors",
            "down_blocks.0.resnets.0.conv1.weight",
            "removed",
        ),
        (
            "qwen-image-pipeline",
            "vae/diffusion_pytorch_model.safetensors",
            "decoder.up_blocks.0.resnets.0.conv1.weight",
            "no rows",
        ),
        (
            "qwen-image-pipeline",
            "vae/diffusion_pytorch_model.safetensors",
            "quant_conv.weight",
            "one row short",
        ),
        (
            "janus-pro",
            "model.safetensors",
            "gen_vision_model.decoder.conv_blocks.1.res.0.conv1.weight",
            "removed",
        ),
        ("haru-codec", "model.safetensors", "codec.decoder.up.0.weight", "no rows"),
        (
            "flux2",
            "transformer/diffusion_pytorch_model.safetensors",
            "double_stream_modulation_txt.linear.weight",
            "one row short",
        ),
        (
            "flux2",
            "transformer/diffusion_pytorch_model.safetensors",
            "context_embedder.weight",
            "one row short",
        ),
        (
            "flux2",
            "transformer/diffusion_pytorch_model.safetensors",
            "transformer_blocks.1.attn.to_add_out.weight",
            "one row short",
        ),
        (
            "longcat-avatar",
            "LongCat-Video-Avatar-1.6/base_model/diffusion_pytorch_model.safetensors",
            "final_layer.adaLN_modulation.1.weight",
            "read as f32",
        ),
        (
            "arktts-codec",
            "codec.safetensors",
            "decoder.model.1.block.0.alpha",
            "one row short",
        ),
        (
            "arktts-codec",
            "codec.safetensors",
            "decoder.model.3.block.1.conv.weight",
            "one row short",
        ),
        (
            "arktts-codec",
            "codec.safetensors",
            "quantizer.post_module.layers.0.feed_forward.w1.weight",
            "transposed",
        ),
        (
            "arktts-codec",
            "codec.safetensors",
            "quantizer.upsample.0.1.pwconv2.weight",
            "one row short",
        ),
        ("fish-codec", "codec.safetensors", "decoder.model.2.block.1.conv.weight", "no rows"),
        (
            "fish-codec",
            "codec.safetensors",
            "quantizer.upsample.1.0.conv.weight",
            "one row short",
        ),
        (
            "arktts-codec",
            "codec.safetensors",
            "encoder.block.1.block.0.block.0.alpha",
            "one row short",
        ),
        ("arktts-codec", "codec.safetensors", "encoder.block.2.block.3.alpha", "no rows"),
        (
            "arktts-codec",
            "codec.safetensors",
            "encoder.block.4.block.1.block.2.alpha",
            "no rows",
        ),
    ];
    let dirs = run_dirs();
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        let mut current = String::new();
        loop {
            match rx.recv_timeout(Duration::from_secs(60)) {
                Ok(c) if c.is_empty() => return,
                Ok(c) => current = c,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    eprintln!("HANG on {current}");
                    std::process::exit(3);
                }
                Err(_) => return,
            }
        }
    });
    let mut bad = Vec::new();
    for (name, rel, tensor, what) in cases {
        let (_, dir, run) = dirs.iter().find(|d| d.0 == *name).unwrap_or_else(|| panic!("{name}"));
        let f = dir.join(rel);
        let raw = std::fs::read(&f).unwrap();
        let (_, b) = shape_cases(&raw, tensor)
            .into_iter()
            .find(|c| c.0 == *what)
            .unwrap_or_else(|| panic!("{name} {rel} {tensor}: no case {what}"));
        std::fs::write(&f, &b).unwrap();
        tx.send(format!("{name} {rel} {tensor} {what}")).unwrap();
        let r = run(dir);
        std::fs::write(&f, &raw).unwrap();
        if let Err(e) = r {
            bad.push(format!("{name} {rel} {tensor} {what}: {e}"));
        }
    }
    tx.send(String::new()).unwrap();
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
#[ignore = "every tensor of the families' tiny safetensors files reshaped (every way, or one way for most of a big file's), the model loaded and run"]
fn sweep_tensor_shapes() {
    let only = std::env::var("SWEEP_ONLY").ok();
    static CASE: std::sync::Mutex<Option<(Instant, String)>> = std::sync::Mutex::new(None);
    std::thread::spawn(|| {
        loop {
            std::thread::sleep(Duration::from_secs(1));
            if let Some((t, c)) = CASE.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
                && t.elapsed() > Duration::from_secs(60)
            {
                eprintln!("HANG on {c}");
                std::process::exit(3);
            }
        }
    });
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|info| {
        if std::env::var("SWEEP_VERBOSE").is_ok() {
            eprintln!("  panic at {info}");
        }
    }));
    let (mut failures, mut runs, mut loaded, start) = (Vec::new(), 0usize, 0usize, Instant::now());
    let mut from = std::env::var("SWEEP_FROM").ok();
    for (name, dir, run) in run_dirs() {
        if only.as_deref().is_some_and(|o| !o.split(',').any(|o| o == name)) || from.as_deref().is_some_and(|f| f != name) {
            continue;
        }
        from = None;
        let t = Instant::now();
        let r = run(&dir);
        assert_eq!(r, Ok(true), "{name}: the fixture does not load");
        let files = safetensors_files(&dir);
        let plans: Vec<_> = files.iter().map(|f| shape_tensors(&std::fs::read(f).unwrap())).collect();
        eprintln!(
            "{name}: one run in {:?}; {} files, {} tensors ({} with every case)",
            t.elapsed(),
            files.len(),
            plans.iter().map(Vec::len).sum::<usize>(),
            plans.iter().flatten().filter(|p| p.1.is_none()).count()
        );
        for (f, plan) in files.into_iter().zip(plans) {
            let rel = f.strip_prefix(&dir).unwrap().display().to_string();
            let raw = std::fs::read(&f).unwrap();
            for (tensor, pick) in plan {
                let mut cases = shape_cases(&raw, &tensor);
                if let Some(k) = pick {
                    cases = vec![cases.swap_remove(k % cases.len())];
                }
                for (what, b) in cases {
                    let case = format!("{name} {rel} {tensor} {what}");
                    if std::env::var("SWEEP_CASE").is_ok_and(|c| !case.contains(&c)) {
                        continue;
                    }
                    std::fs::write(&f, &b).unwrap();
                    runs += 1;
                    if std::env::var("SWEEP_VERBOSE").is_ok() {
                        eprintln!("case {case}");
                    }
                    *CASE.lock().unwrap() = Some((Instant::now(), case.clone()));
                    let r = run(&dir);
                    *CASE.lock().unwrap() = None;
                    loaded += usize::from(r == Ok(true));
                    if let Err(e) = r {
                        eprintln!("FOUND {case}: {e}");
                        failures.push(format!("{case}: {e}"));
                    }
                }
            }
            std::fs::write(&f, &raw).unwrap();
        }
    }
    std::panic::set_hook(prev);
    eprintln!("{runs} loads ({loaded} ran) in {:?}, {} failures", start.elapsed(), failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ---------------------------------------------------------------------------------------------
// Images (the decoders behind chat attachments and the image endpoints)

#[cfg(feature = "media")]
fn png_chunk(o: &mut Vec<u8>, t: &[u8], d: &[u8]) {
    let crc = |b: &[u8]| {
        let mut c = 0xffff_ffffu32;
        for &x in b {
            c ^= x as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            }
        }
        !c
    };
    o.extend_from_slice(&(d.len() as u32).to_be_bytes());
    let mut x = t.to_vec();
    x.extend_from_slice(d);
    o.extend_from_slice(&x);
    o.extend_from_slice(&crc(&x).to_be_bytes());
}

/// An RGBA PNG whose header says `w` x `h`, with a few bytes of data.
#[cfg(feature = "media")]
fn png_claiming(w: u32, h: u32) -> Vec<u8> {
    let mut o = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ih = w.to_be_bytes().to_vec();
    ih.extend_from_slice(&h.to_be_bytes());
    ih.extend_from_slice(&[8, 6, 0, 0, 0]);
    png_chunk(&mut o, b"IHDR", &ih);
    png_chunk(&mut o, b"IDAT", &[0x78, 0x9c, 0x63, 0, 0, 0, 1, 0, 1]);
    png_chunk(&mut o, b"IEND", &[]);
    o
}

#[cfg(feature = "media")]
#[test]
fn images_claiming_more_than_their_data_are_refused_before_decoding() {
    let m = oxinfer::media::Media::new();
    let dir = scratch("loader-images");
    let gif = |w: u16, h: u16| {
        let mut o = b"GIF89a".to_vec();
        o.extend_from_slice(&w.to_le_bytes());
        o.extend_from_slice(&h.to_le_bytes());
        o.extend_from_slice(&[0x80, 0, 0, 0, 0, 0, 255, 255, 255, 0x2c, 0, 0, 0, 0]);
        o.extend_from_slice(&w.to_le_bytes());
        o.extend_from_slice(&h.to_le_bytes());
        o.extend_from_slice(&[0, 2, 2, 0x44, 0x01, 0, 0x3b]);
        o
    };
    let bmp = |w: i32, h: i32| {
        let mut o = b"BM".to_vec();
        o.extend_from_slice(&70u32.to_le_bytes());
        o.extend_from_slice(&[0; 4]);
        o.extend_from_slice(&54u32.to_le_bytes());
        o.extend_from_slice(&40u32.to_le_bytes());
        o.extend_from_slice(&w.to_le_bytes());
        o.extend_from_slice(&h.to_le_bytes());
        o.extend_from_slice(&[1, 0, 24, 0]);
        o.extend_from_slice(&[0; 40]);
        o
    };
    let webp_x = |w: u32, h: u32| {
        let mut o = b"RIFF\x2e\x00\x00\x00WEBPVP8X\x0a\x00\x00\x00\x00\x00\x00\x00".to_vec();
        o.extend_from_slice(&(w - 1).to_le_bytes()[..3]);
        o.extend_from_slice(&(h - 1).to_le_bytes()[..3]);
        o.extend_from_slice(b"VP8L\x0a\x00\x00\x00\x2f\x0f\xc0\x03\x00\x00\x00\x00\x00\x00");
        o
    };
    let jpeg = |w: u16, h: u16| {
        let mut b = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/jpeg_420.jpg")).unwrap();
        let i = b.windows(2).position(|x| x == [0xff, 0xc0] || x == [0xff, 0xc2]).unwrap();
        b[i + 5..i + 7].copy_from_slice(&h.to_be_bytes());
        b[i + 7..i + 9].copy_from_slice(&w.to_be_bytes());
        b
    };
    for (name, ext, b) in [
        // (Before the check: a 1 GB buffer for the filtered scanlines, then "zlib stream ends".)
        ("png 16383^2", "png", png_claiming(16383, 16383)),
        ("png 8000^2", "png", png_claiming(8000, 8000)),
        ("png 2^31^2", "png", png_claiming(1 << 31, 1 << 31)),
        ("gif", "gif", gif(65535, 65535)),
        ("bmp", "bmp", bmp(20000, -20000)),
        ("webp", "webp", webp_x(16384, 16384)),
        ("jpeg", "jpg", jpeg(65535, 65535)),
        // (Within the pixel limit, but not in 863 bytes: before the check, 224 MB of buffers;
        // found by fuzz_loaders.)
        ("jpeg 65302 x 254", "jpg", jpeg(65302, 254)),
    ] {
        let r = bounded("decode_image", b.len(), || m.decode_image(&b).map(|_| ()));
        assert!(r.is_err(), "{name}");
        let p = dir.join(format!("i.{ext}"));
        std::fs::write(&p, &b).unwrap();
        assert!(bounded("load_image", b.len(), || m.load_image(&p).map(|_| ())).is_err(), "{name}");
        assert!(
            bounded("load_image_over", b.len(), || m.load_image_over(&p, [0; 3]).map(|_| ())).is_err(),
            "{name}"
        );
    }
    // The real pictures still decode, and a PNG as large as its data allows.
    for f in ["jpeg_420.jpg", "jpeg_422_progressive.jpg"] {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(f);
        m.load_image(&p).unwrap();
        m.decode_image(&std::fs::read(&p).unwrap()).unwrap();
    }
    assert!(oxinfer::media::check_image_header(&png_claiming(4000, 4000), 64 << 10).is_ok());
}

// ---------------------------------------------------------------------------------------------
// Session snapshots (.oxsnap: `--load-session`, the prompt cache)

thread_local! {
    /// The engines of the snapshot seeds, loaded once per thread.
    static ENGINES: std::cell::RefCell<Vec<(&'static str, oxinfer::engine::Engine)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The families whose sessions are snapshots, each as a tiny engine (on this thread) and the
/// snapshot of a short conversation: (name, snapshot bytes).
fn snapshot_seeds() -> Vec<(&'static str, Vec<u8>)> {
    let dir = scratch("loader-snapshots");
    let mut out = Vec::new();
    for (name, model) in model_dirs() {
        if !SNAPSHOT_FAMILIES.contains(&name) {
            continue;
        }
        let mut o = oxinfer::engine::EngineOptions::default();
        o.set("device", "cpu").unwrap();
        o.set("prompt_cache", "off").unwrap();
        o.set("draft", "none").unwrap();
        let mut e = oxinfer::engine::Engine::load(model.to_str().unwrap(), &o).unwrap();
        e.config_mut().max_tokens = 3;
        e.complete("abc", &mut |_| oxinfer::engine::Flow::Continue).unwrap();
        let p = dir.join(format!("{name}.oxsnap"));
        if e.save_session(&p).is_err() {
            continue;
        }
        out.push((name, std::fs::read(&p).unwrap()));
        ENGINES.with(|en| en.borrow_mut().push((name, e)));
    }
    out
}

/// Restores snapshot `b` into the engine `name` of this thread and, when it restores, runs a
/// step after it. Whether it restored.
fn use_snapshot(name: &str, b: &[u8], dir: &Path) -> bool {
    let p = dir.join("s.oxsnap");
    std::fs::write(&p, b).unwrap();
    let _ = oxinfer::snapshot::SnapReader::open(&p).map(|mut r| while r.u32s("tokens", 1 << 20).is_ok() {});
    let _ = oxinfer::snapshot::PromptCache::open(dir, 1 << 30).map(|c| c.entries().len());
    ENGINES.with(|en| {
        let mut en = en.borrow_mut();
        let e = &mut en.iter_mut().find(|e| e.0 == name).unwrap().1;
        let ok = e.load_session(&p).is_ok();
        if ok {
            e.config_mut().max_tokens = 1;
            let _ = e.send("d", &mut |_| oxinfer::engine::Flow::Continue);
        }
        e.reset();
        ok
    })
}

/// A snapshot's footer (its JSON metadata) and the bytes before it.
fn snap_split(b: &[u8]) -> (Vec<u8>, Value) {
    let flen = u64::from_le_bytes(b[b.len() - 24..b.len() - 16].try_into().unwrap()) as usize;
    let start = b.len() - 24 - flen;
    (b[..start].to_vec(), serde_json::from_slice(&b[start..b.len() - 24]).unwrap())
}

/// `data` and footer `meta` as a snapshot, its checksum `sum` (None: computed, as a writer of
/// hostile files would).
fn snap_join(data: &[u8], meta: &Value, sum: Option<u64>) -> Vec<u8> {
    let f = serde_json::to_vec(meta).unwrap();
    let mut b = data.to_vec();
    b.extend_from_slice(&f);
    b.extend_from_slice(&(f.len() as u64).to_le_bytes());
    let sum = sum.unwrap_or_else(|| oxinfer::snapshot::hash_fast(&b));
    b.extend_from_slice(&sum.to_le_bytes());
    b.extend_from_slice(data.get(..8).unwrap_or(b"truncate"));
    b
}

/// The variants of snapshot `b` that change its footer or the values of its integer sections,
/// each with its checksum computed again (`true`: the variant may restore) or left as it was
/// (`false`: it must not).
fn snapshot_variants(b: &[u8]) -> Vec<(String, Vec<u8>, bool)> {
    let (data, meta) = snap_split(b);
    let sum = u64::from_le_bytes(b[b.len() - 16..b.len() - 8].try_into().unwrap());
    let mut metas = Vec::new();
    let values = [
        json!(0),
        json!(1),
        json!(u64::MAX),
        json!(1u64 << 40),
        json!(-1),
        json!("x"),
        json!(null),
    ];
    for v in &values {
        for k in ["tokens", "turns", "unfed", "version"] {
            let mut m = meta.clone();
            m[k] = v.clone();
            metas.push(m);
        }
        for k in ["passes", "pass_keys", "media"] {
            let mut m = meta.clone();
            m[k] = json!([[v.clone(), "ffffffffffffffff"], v.clone()]);
            metas.push(m);
        }
        // Each section's count and offset.
        for i in 0..meta["sections"].as_array().unwrap().len() {
            for j in [2, 3] {
                let mut m = meta.clone();
                m["sections"][i][j] = v.clone();
                metas.push(m);
            }
        }
    }
    let mut out = Vec::new();
    for m in metas {
        out.push((format!("{m}"), snap_join(&data, &m, Some(sum)), false));
        out.push((format!("{m} (sealed)"), snap_join(&data, &m, None), true));
    }
    // The values of the integer sections (positions, lengths, token ids).
    for s in meta["sections"].as_array().unwrap() {
        let (name, kind) = (s[0].as_str().unwrap(), s[1].as_str().unwrap());
        let (off, count) = (s[2].as_u64().unwrap() as usize, s[3].as_u64().unwrap() as usize);
        let w = match kind {
            "u64" => 8,
            "u32" => 4,
            _ => continue,
        };
        for i in 0..count.min(4) {
            let at = off + i * w;
            let old = u64::from_le_bytes(
                data[at..at + w]
                    .iter()
                    .copied()
                    .chain([0; 8])
                    .take(8)
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap(),
            );
            for v in [
                0,
                1,
                u64::MAX,
                1 << 32,
                1 << 40,
                old.wrapping_add(1),
                old.wrapping_sub(1),
                old.wrapping_mul(2),
            ] {
                let mut d = data.clone();
                d[at..at + w].copy_from_slice(&v.to_le_bytes()[..w]);
                out.push((format!("{name}[{i}] = {v}"), snap_join(&d, &meta, None), true));
            }
        }
    }
    out
}

#[test]
fn snapshot_damaged_sections_and_footers_are_errors() {
    let seeds = snapshot_seeds();
    assert!(seeds.len() >= 5, "{}", seeds.len());
    let dir = scratch("loader-snapshot-use");
    for (name, b) in &seeds {
        // (The checksum as the test computes it: that of the writer.)
        let (data, meta) = snap_split(b);
        assert_eq!(&snap_join(&data, &meta, None), b, "{name}");
        assert!(
            bounded("snapshot", b.len(), || use_snapshot(name, b, &dir)),
            "{name}: the snapshot restores"
        );
        for (what, s, may) in snapshot_variants(b) {
            if &s == b {
                continue;
            }
            let ok = bounded("snapshot", s.len(), || use_snapshot(name, &s, &dir));
            assert!(may || !ok, "{name}: {what} restored");
        }
        // Every truncation and a flipped byte in each section restore nothing.
        for cut in (0..b.len()).step_by((b.len() / 97).max(1)) {
            assert!(
                !bounded("snapshot", cut, || use_snapshot(name, &b[..cut], &dir)),
                "{name}: cut at {cut}"
            );
        }
        for at in (8..data.len()).step_by((data.len() / 53).max(1)) {
            let mut s = b.clone();
            s[at] ^= 0x40;
            assert!(!bounded("snapshot", s.len(), || use_snapshot(name, &s, &dir)), "{name}: byte {at}");
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The fuzzer

/// xorshift64*: a fixed sequence from the seed.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: usize) -> usize {
        if n == 0 { 0 } else { (self.next() % n as u64) as usize }
    }
    fn chance(&mut self, p: u32) -> bool {
        self.below(100) < p as usize
    }
}

const INTERESTING: [u64; 16] = [
    0,
    1,
    2,
    3,
    7,
    0x7f,
    0x80,
    0xff,
    0xffff,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_ffff,
    1 << 32,
    1 << 40,
    i64::MAX as u64,
    u64::MAX,
];

/// Mutates `b` in place, mostly within its first `hot` bytes (the header).
fn mutate(r: &mut Rng, b: &mut Vec<u8>, hot: usize) {
    for _ in 0..1 + r.below(4) {
        let len = b.len();
        if len == 0 {
            b.push(r.next() as u8);
            continue;
        }
        let at = if r.chance(85) { r.below(hot.clamp(1, len)) } else { r.below(len) };
        match r.below(9) {
            0 => b[at] ^= 1 << r.below(8),
            1 => b[at] = INTERESTING[r.below(8)] as u8,
            2 | 3 => {
                let w = [4, 8][r.below(2)];
                if at + w <= len {
                    let v = if r.chance(70) {
                        INTERESTING[r.below(INTERESTING.len())]
                    } else {
                        let old = u64::from_le_bytes(
                            b[at..at + 8.min(len - at)]
                                .iter()
                                .copied()
                                .chain([0; 8])
                                .take(8)
                                .collect::<Vec<_>>()
                                .try_into()
                                .unwrap(),
                        );
                        old.wrapping_add((r.below(65) as u64).wrapping_sub(32))
                    };
                    b[at..at + w].copy_from_slice(&v.to_le_bytes()[..w]);
                }
            }
            4 => b.truncate(at),
            5 => {
                let n = r.below(64).min(len - at);
                b.drain(at..at + n);
            }
            6 => {
                let n = 1 + r.below(16);
                let ins: Vec<u8> = (0..n).map(|_| r.next() as u8).collect();
                b.splice(at..at, ins);
            }
            7 => {
                let n = (1 + r.below(64)).min(len - at);
                let chunk = b[at..at + n].to_vec();
                let to = r.below(len);
                b.splice(to..to, chunk);
            }
            _ => {
                let to = r.below(len);
                b.swap(at, to);
            }
        }
    }
}

fn interesting_json(r: &mut Rng) -> Value {
    match r.below(14) {
        0 => json!(0),
        1 => json!(-1),
        2 => json!(u64::MAX),
        3 => json!(i64::MIN),
        4 => json!(1e308),
        5 => json!(0.5),
        6 => json!(""),
        7 => json!("\u{0}\u{fffd}"),
        8 => Value::Null,
        9 => json!([]),
        10 => json!({}),
        11 => json!(true),
        12 => json!(1u64 << 32),
        _ => json!("x".repeat(r.below(300))),
    }
}

/// Every node of `v`, as JSON pointers.
fn pointers(v: &Value, at: String, out: &mut Vec<String>) {
    out.push(at.clone());
    match v {
        Value::Object(o) => {
            for (k, c) in o {
                pointers(c, format!("{at}/{}", k.replace('~', "~0").replace('/', "~1")), out);
            }
        }
        Value::Array(a) => {
            for (i, c) in a.iter().enumerate().take(64) {
                pointers(c, format!("{at}/{i}"), out);
            }
        }
        _ => {}
    }
}

/// A structural mutation of a JSON document: a node replaced, removed, duplicated or swapped.
fn mutate_json(r: &mut Rng, v: &mut Value) {
    for _ in 0..1 + r.below(3) {
        let mut ps = Vec::new();
        pointers(v, String::new(), &mut ps);
        let p = ps[r.below(ps.len())].clone();
        let other = ps[r.below(ps.len())].clone();
        let other_v = v.pointer(&other).cloned().unwrap_or(Value::Null);
        let Some(node) = v.pointer_mut(&p) else { continue };
        match r.below(6) {
            0 | 1 => *node = interesting_json(r),
            2 => *node = other_v,
            3 => match node {
                Value::Array(a) if !a.is_empty() => {
                    let i = r.below(a.len());
                    a.remove(i);
                }
                Value::Object(o) if !o.is_empty() => {
                    let k = o.keys().nth(r.below(o.len())).unwrap().clone();
                    o.remove(&k);
                }
                _ => *node = interesting_json(r),
            },
            4 => match node {
                Value::Array(a) if !a.is_empty() => {
                    let i = r.below(a.len());
                    let x = a[i].clone();
                    a.insert(r.below(a.len()), x);
                }
                Value::Number(n) => {
                    *node = json!(n.as_i64().map_or(-1, |n| n.wrapping_add(r.below(5) as i64 - 2)));
                }
                _ => *node = interesting_json(r),
            },
            _ => match node {
                Value::Array(a) if a.len() > 1 => {
                    let (i, j) = (r.below(a.len()), r.below(a.len()));
                    a.swap(i, j);
                }
                Value::String(s) => {
                    let mut b = s.clone().into_bytes();
                    let n = b.len();
                    mutate(r, &mut b, n);
                    *s = String::from_utf8_lossy(&b).into_owned();
                }
                _ => *node = interesting_json(r),
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    Gguf,
    Safetensors,
    TokenizerJson,
    Tekken,
    Tiktoken,
    Config,
    /// A `torch.save` zip: mutated as bytes, or its pickle mutated and zipped again.
    Torch,
    /// A Demucs checkpoint (a `torch.save` zip, mutated as [`Kind::Torch`]), loaded and run.
    Demucs,
    /// The config of model folder `MODELS[i]`, loaded with its weights and run.
    Model(usize),
    /// JSON configuration `j` of the image, video or audio folder `MEDIA[i]`, loaded with its
    /// weights and run.
    Media(usize, usize),
    /// A session snapshot of `SNAPSHOT_FAMILIES[i]`, restored into its engine: its bytes or its
    /// footer mutated, the checksum computed again most of the time.
    Snapshot(usize),
    /// An encoded image (PNG, JPEG), decoded from memory and from a file.
    #[cfg(feature = "media")]
    Image(&'static str),
    /// An audio file (WAV), decoded.
    #[cfg(feature = "media")]
    Audio(&'static str),
}

/// A valid `w` x `h` RGBA PNG (its deflate stream of stored blocks).
#[cfg(feature = "media")]
fn png_valid(w: u32, h: u32) -> Vec<u8> {
    let mut raw = Vec::new();
    for y in 0..h {
        raw.push(0);
        raw.extend((0..w * 4).map(|x| (x * 7 + y * 13) as u8));
    }
    let mut z = vec![0x78, 0x01];
    for (i, c) in raw.chunks(65535).enumerate() {
        z.push((i + 1 == raw.len().div_ceil(65535)) as u8);
        z.extend_from_slice(&(c.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(c.len() as u16)).to_le_bytes());
        z.extend_from_slice(c);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &raw {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    z.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut o = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ih = w.to_be_bytes().to_vec();
    ih.extend_from_slice(&h.to_be_bytes());
    ih.extend_from_slice(&[8, 6, 0, 0, 0]);
    png_chunk(&mut o, b"IHDR", &ih);
    png_chunk(&mut o, b"IDAT", &z);
    png_chunk(&mut o, b"IEND", &[]);
    o
}

/// A 16-bit PCM WAV of `n` samples of `ch` channels at `rate`.
#[cfg(feature = "media")]
fn wav(n: usize, ch: u16, rate: u32) -> Vec<u8> {
    let data: Vec<u8> = (0..n * ch as usize)
        .flat_map(|i| (((i * 37) % 2000) as i16 - 1000).to_le_bytes())
        .collect();
    let mut o = b"RIFF".to_vec();
    o.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    o.extend_from_slice(b"WAVEfmt \x10\x00\x00\x00\x01\x00");
    o.extend_from_slice(&ch.to_le_bytes());
    o.extend_from_slice(&rate.to_le_bytes());
    o.extend_from_slice(&(rate * 2 * ch as u32).to_le_bytes());
    o.extend_from_slice(&(2 * ch).to_le_bytes());
    o.extend_from_slice(&16u16.to_le_bytes());
    o.extend_from_slice(b"data");
    o.extend_from_slice(&(data.len() as u32).to_le_bytes());
    o.extend_from_slice(&data);
    o
}

const SNAPSHOT_FAMILIES: [&str; 7] = ["llama", "qwen35moe", "qwen4", "ds4", "ds41", "mistral5", "inkling"];

/// The model folders of the `Kind::Model` seeds.
static MODELS: std::sync::OnceLock<Vec<(&'static str, PathBuf)>> = std::sync::OnceLock::new();

/// A folder of [`media_dirs`] with its JSON configurations.
type MediaSeed = (&'static str, PathBuf, MediaRun, Vec<PathBuf>);

thread_local! {
    /// The image, video and audio folders of the `Kind::Media` seeds (the fuzz run is one
    /// thread).
    static MEDIA: std::cell::RefCell<Vec<MediaSeed>> = const { std::cell::RefCell::new(Vec::new()) };
}

struct Seed {
    kind: Kind,
    name: String,
    bytes: Vec<u8>,
    /// The header's length: where most mutations go.
    hot: usize,
}

fn gguf_hot(b: &[u8]) -> usize {
    gguf::parse_header(b, b.len())
        .ok()
        .and_then(|h| h.tensors.iter().map(|t| t.start).min())
        .unwrap_or(b.len())
}

fn st_hot(b: &[u8]) -> usize {
    8 + b
        .get(..8)
        .map_or(0, |n| u64::from_le_bytes(n.try_into().unwrap()) as usize)
        .min(b.len())
}

/// The fixtures of the families' tests, written once.
fn seeds() -> Vec<Seed> {
    let mut out = Vec::new();
    let mut add = |kind: Kind, name: String, bytes: Vec<u8>| {
        let hot = match kind {
            Kind::Gguf => gguf_hot(&bytes),
            Kind::Safetensors => st_hot(&bytes),
            _ => bytes.len(),
        };
        out.push(Seed { kind, name, bytes, hot });
    };
    add(Kind::Gguf, "llama".into(), llama_gguf());
    add(Kind::Safetensors, "small".into(), st_valid());
    // torch.save zips: opened by the same reader as the safetensors files.
    for f in ["tiny.pt", "htdemucs_tiny.th"] {
        let pt = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(f)).unwrap();
        add(Kind::Torch, f.into(), pt);
    }
    add(Kind::Demucs, "demucs".into(), demucs_tiny());
    add(
        Kind::Torch,
        "state-dict.pt".into(),
        pt_archive(&pk_state_dict(6, 0, &[2, 3], &[3, 1]), &[0; 24]),
    );
    let add_dir = |add: &mut dyn FnMut(Kind, String, Vec<u8>), tag: &str, dir: &Path| {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
        entries.sort();
        for p in entries {
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            let kind = match name.as_str() {
                n if n.ends_with(".gguf") => Kind::Gguf,
                n if n.ends_with(".safetensors") => Kind::Safetensors,
                "tokenizer.json" => Kind::TokenizerJson,
                "tekken.json" => Kind::Tekken,
                "config.json" | "params.json" => Kind::Config,
                _ => continue,
            };
            let bytes = std::fs::read(&p).unwrap();
            // (Large weight files would spend the run copying data: the tiny ones only.)
            if bytes.len() > 8 << 20 {
                continue;
            }
            add(kind, format!("{tag}/{name}"), bytes);
        }
    };
    let root = scratch("loader-fuzz-seeds");
    let m5 = root.join("mistral5");
    std::fs::create_dir_all(&m5).unwrap();
    let mut p = oxinfer::mistral5::tiny::tiny_params(oxinfer::mistral5::tiny::TINY_VOCAB, json!({}));
    // (The float experts the GGUF writer reads, as the family's GGUF test writes them.)
    p["moe"]["experts_fake_quant"] = Value::Null;
    oxinfer::mistral5::tiny::write_tiny(&m5, &p).unwrap();
    oxinfer::mistral5::tiny::write_tiny_gguf(&m5, &m5.join("pr.gguf"), false).unwrap();
    oxinfer::mistral5::tiny::write_tiny_gguf(&m5, &m5.join("fork.gguf"), true).unwrap();
    add_dir(&mut add, "mistral5", &m5);
    let ds = root.join("ds41");
    oxinfer::deepseek4::tiny::write_chat(&ds, true, json!({})).unwrap();
    oxinfer::deepseek4::tiny::write_gguf(&ds, &ds.join("v41.gguf")).unwrap();
    add_dir(&mut add, "ds41", &ds);
    let gl = root.join("glimmer");
    std::fs::create_dir_all(&gl).unwrap();
    oxinfer::glimmer::tiny::write_engine_model(&gl).unwrap();
    oxinfer::glimmer::tiny::write_tiny_gguf(&gl, &gl.join("g.gguf")).unwrap();
    add_dir(&mut add, "glimmer", &gl);
    let qm = root.join("qwen35moe");
    oxinfer::qwen::tiny::write(&qm, true, true).unwrap();
    add_dir(&mut add, "qwen35moe", &qm);
    let ll = root.join("llama");
    oxinfer::qwen::tiny::write_dense(&ll, true).unwrap();
    add_dir(&mut add, "llama", &ll);
    let nm = root.join("nemotron");
    std::fs::create_dir_all(&nm).unwrap();
    oxinfer::nemotron::tiny::write_engine_model(&nm, json!({}));
    add_dir(&mut add, "nemotron", &nm);
    let km = root.join("kimi");
    std::fs::create_dir_all(&km).unwrap();
    oxinfer::kimi::tiny::write_engine_model(&km);
    add_dir(&mut add, "kimi", &km);
    add(Kind::Tiktoken, "tiktoken".into(), tiktoken_model(40, 3).into_bytes());
    #[cfg(feature = "media")]
    {
        for f in ["jpeg_420.jpg", "jpeg_422_progressive.jpg"] {
            let b = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(f)).unwrap();
            add(Kind::Image("jpg"), f.into(), b);
        }
        add(Kind::Image("png"), "rgba.png".into(), png_valid(13, 7));
        add(Kind::Audio("wav"), "mono.wav".into(), wav(400, 1, 16000));
        add(Kind::Audio("wav"), "stereo.wav".into(), wav(300, 2, 44100));
    }
    // (Loading a model takes longer than parsing a header: the folders are seeds of their own,
    // where `LOADER_FUZZ_MODELS` is not 0.)
    if std::env::var("LOADER_FUZZ_MODELS").as_deref() != Ok("0") {
        let models = MODELS.get_or_init(model_dirs);
        for (i, (name, dir)) in models.iter().enumerate() {
            let file = ["config.json", "params.json"]
                .into_iter()
                .map(|f| dir.join(f))
                .find(|p| p.exists())
                .unwrap();
            add(Kind::Model(i), format!("model/{name}"), std::fs::read(file).unwrap());
        }
        let media: Vec<_> = media_dirs().into_iter().filter(|m| !FUZZ_SKIP.contains(&m.0)).collect();
        MEDIA.with_borrow_mut(|m| {
            *m = media
                .into_iter()
                .map(|(name, dir, run)| {
                    let files = config_files(&dir);
                    (name, dir, run, files)
                })
                .collect()
        });
        MEDIA.with_borrow(|m| {
            for (i, (name, dir, _, files)) in m.iter().enumerate() {
                for (j, f) in files.iter().enumerate() {
                    let rel = f.strip_prefix(dir).unwrap().display();
                    add(Kind::Media(i, j), format!("media/{name}/{rel}"), std::fs::read(f).unwrap());
                }
            }
        });
        for (name, b) in snapshot_seeds() {
            let i = SNAPSHOT_FAMILIES.iter().position(|f| *f == name).unwrap();
            add(Kind::Snapshot(i), format!("snapshot/{name}"), b);
        }
    }
    out
}

/// The media folders the fuzzer leaves out: the video families, whose runs take seconds even
/// unmutated. (Others whose runs are slow, Qwen-Image-Edit's VAE at its fixed 1024 x 1024 area
/// and LFM3-Omni's 75 MB codec, are fuzzed: a run is too slow against the seed's own,
/// [`too_slow`].)
const FUZZ_SKIP: [&str; 4] = ["ltx", "ltx23", "h3-video", "longcat-avatar"];

/// Whether a fuzz run that took `took` did too much work, `unit` being what a run of its seed
/// unmutated takes now (measured again when needed, under the machine's load of the moment): 10
/// s at least, and four times the seed's own run. (The fuzzer runs a slow input twice.)
fn too_slow(took: Duration, unit: impl FnOnce() -> Duration) -> bool {
    took > Duration::from_secs(10) && took > 4 * unit()
}

/// A seed's runs as the fuzzer bounds them: Qwen-Image-Edit and the LFM3-Omni codec, whose
/// unmutated runs alone take seconds in a debug build and many more on a loaded machine, are
/// fuzzed, and a run is slow against its seed's own run, not against a fixed time.
#[test]
fn fuzz_runs_are_bounded_by_their_seeds_work() {
    for name in ["qwen-image-edit", "lfm3-omni-codec"] {
        assert!(!FUZZ_SKIP.contains(&name), "{name} is not fuzzed");
    }
    let s = Duration::from_secs;
    assert!(!too_slow(s(9), || s(1)));
    assert!(too_slow(s(11), || s(1)));
    // (A seed that takes 8 s alone, on a machine that makes it 25 s: not the input's doing.)
    assert!(!too_slow(s(25), || s(8)));
    assert!(too_slow(s(40), || s(8)));
}

/// Runs every parser of `kind` on `b` (written under `dir` when the parser takes a path).
fn exercise(kind: Kind, b: &[u8], dir: &Path) {
    match kind {
        Kind::Gguf => {
            use_gguf(b);
            let p = dir.join("m.gguf");
            std::fs::write(&p, b).unwrap();
            use_weights(&p, true);
        }
        Kind::Safetensors => {
            let p = dir.join("model.safetensors");
            std::fs::write(&p, b).unwrap();
            use_weights(&p, true);
            use_weights(&p, false);
        }
        Kind::Torch => {
            let _ = oxinfer::torch::read_tensors(b);
            let _ = oxinfer::torch::read_tensors_dense(b);
            let _ = oxinfer::torch::read_object(b);
            let p = dir.join("pytorch_model.bin");
            std::fs::write(&p, b).unwrap();
            use_weights(&p, true);
        }
        Kind::Demucs => {
            if let Err(e) = guarded(|| run_demucs(b)) {
                panic!("{e}");
            }
        }
        Kind::TokenizerJson => {
            if let Ok(t) = Tokenizer::from_bytes(b) {
                use_tokenizer(&t);
            }
        }
        Kind::Tekken => {
            if let Ok(v) = serde_json::from_slice::<Value>(b)
                && let Ok(j) = oxinfer::mistral5::tekken_json(&v)
                && let Ok(t) = oxinfer::tokenizer::from_value(&j)
            {
                use_tokenizer(&t);
            }
        }
        Kind::Tiktoken => {
            std::fs::write(dir.join("tiktoken.model"), b).unwrap();
            if let Ok(t) = oxinfer::kimi::tiktoken_tokenizer(dir) {
                use_tokenizer(&t);
            }
        }
        #[cfg(feature = "media")]
        Kind::Image(ext) => {
            let m = oxinfer::media::Media::new();
            let _ = m.decode_image(b);
            let p = dir.join(format!("i.{ext}"));
            std::fs::write(&p, b).unwrap();
            let _ = m.load_image(&p);
            let _ = m.load_image_over(&p, [1, 2, 3]);
        }
        #[cfg(feature = "media")]
        Kind::Audio(ext) => {
            let p = dir.join(format!("a.{ext}"));
            std::fs::write(&p, b).unwrap();
            let _ = oxinfer::media::Media::new().load_audio(&p, 16000);
        }
        Kind::Snapshot(i) => {
            use_snapshot(SNAPSHOT_FAMILIES[i], b, dir);
        }
        Kind::Model(i) => {
            let (name, dir) = &MODELS.get().unwrap()[i];
            let file = ["config.json", "params.json"]
                .into_iter()
                .map(|f| dir.join(f))
                .find(|p| p.exists())
                .unwrap();
            let keep = std::fs::read(&file).unwrap();
            std::fs::write(&file, b).unwrap();
            let r = load_model(dir, name.ends_with("vision"));
            std::fs::write(&file, keep).unwrap();
            if let Err(e) = r {
                panic!("{e}");
            }
        }
        Kind::Media(i, j) => {
            let r = MEDIA.with_borrow(|m| {
                let (_, dir, run, files) = &m[i];
                let keep = std::fs::read(&files[j]).unwrap();
                std::fs::write(&files[j], b).unwrap();
                // (The fuzz loop bounds the time, against the seed's own run.)
                let r = guarded_within(Duration::MAX, || run(dir));
                std::fs::write(&files[j], keep).unwrap();
                r
            });
            if let Err(e) = r {
                panic!("{e}");
            }
        }
        Kind::Config => {
            for f in ["config.json", "params.json"] {
                std::fs::write(dir.join(f), b).unwrap();
            }
            let _ = oxinfer::config::model_type(dir);
            let _ = oxinfer::config::load_eos_ids(dir);
            let _ = oxinfer::config::TextConfig::load(dir);
            let _ = oxinfer::config::QwenConfig::load(dir);
            let _ = oxinfer::config::Mistral4Config::load(dir);
            let _ = oxinfer::config::DeepSeek4Config::load(dir);
            let _ = oxinfer::mistral5::Mistral5Config::load(dir);
            let _ = oxinfer::nemotron::NemotronConfig::load(dir);
            let _ = oxinfer::kimi::KimiConfig::load(dir);
            for f in ["config.json", "params.json"] {
                let _ = std::fs::remove_file(dir.join(f));
            }
        }
    }
}

#[test]
#[ignore = "a bounded fuzz run: cargo test --test loader_robustness -- --ignored"]
fn fuzz_loaders() {
    let secs: u64 = std::env::var("LOADER_FUZZ_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(60);
    let seed: u64 = std::env::var("LOADER_FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0x5eed_1234_abcd_ef01);
    let seeds = seeds();
    eprintln!(
        "{} seeds: {}",
        seeds.len(),
        seeds.iter().map(|s| s.name.as_str()).collect::<Vec<_>>().join(", ")
    );
    let work = scratch("loader-fuzz-work");
    let found = scratch("loader-fuzz-found");
    let mut r = Rng(seed);
    let deadline = Instant::now() + Duration::from_secs(secs);
    // A watchdog for inputs that hang (past 60 s, and 15 times their seed's own run when it was
    // measured): it keeps the input and ends the process.
    type Current = Option<(Instant, String, Vec<u8>, Duration)>;
    static CURRENT: std::sync::Mutex<Current> = std::sync::Mutex::new(None);
    {
        let keep = std::env::temp_dir().join("loader-fuzz-found");
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(Duration::from_secs(1));
                let c = CURRENT.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(c) = c.as_ref()
                    && c.0.elapsed() > c.3
                {
                    std::fs::create_dir_all(&keep).ok();
                    let f = keep.join(format!("hang-{}.bin", c.1));
                    std::fs::write(&f, &c.2).ok();
                    eprintln!("HANG on {} (kept as {})", c.1, f.display());
                    std::process::exit(3);
                }
            }
        });
    }
    let (mut runs, mut failures) = (0usize, Vec::new());
    // The seeds' own runs, as last measured ([`too_slow`]).
    let mut units: std::collections::HashMap<String, Duration> = Default::default();
    // Panics are expected to be caught and reported: keep the output to the summary.
    static LAST: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
    std::panic::set_hook(Box::new(|info| {
        let msg = info
            .payload()
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| info.payload().downcast_ref::<&str>().copied())
            .unwrap_or("");
        let at = info.location().map(|l| format!("{}:{}", l.file(), l.line())).unwrap_or_default();
        *LAST.lock().unwrap_or_else(|e| e.into_inner()) = format!("{at}: {msg}");
    }));
    while Instant::now() < deadline && failures.len() < 20 {
        let s = &seeds[runs % seeds.len()];
        let json = matches!(
            s.kind,
            Kind::TokenizerJson | Kind::Tekken | Kind::Config | Kind::Model(_) | Kind::Media(..)
        );
        let entries = matches!(s.kind, Kind::Torch | Kind::Demucs).then(|| zip_read(&s.bytes)).flatten();
        let b = match serde_json::from_slice::<Value>(&s.bytes) {
            _ if entries.is_some() && r.chance(80) => {
                let mut entries = entries.unwrap();
                let pkl = entries.iter_mut().find(|e| e.0.ends_with("data.pkl")).unwrap();
                let hot = pkl.1.len();
                mutate(&mut r, &mut pkl.1, hot);
                let refs: Vec<(&str, &[u8])> = entries.iter().map(|(n, d)| (n.as_str(), d.as_slice())).collect();
                zip_stored(&refs)
            }
            _ if matches!(s.kind, Kind::Snapshot(_)) => {
                let (data, meta) = snap_split(&s.bytes);
                if r.chance(30) {
                    let mut meta = meta;
                    mutate_json(&mut r, &mut meta);
                    snap_join(&data, &meta, None)
                } else {
                    let mut d = data;
                    let hot = d.len();
                    mutate(&mut r, &mut d, hot);
                    let seal = r.chance(70);
                    let sum = u64::from_le_bytes(s.bytes[s.bytes.len() - 16..s.bytes.len() - 8].try_into().unwrap());
                    snap_join(&d, &meta, (!seal).then_some(sum))
                }
            }
            Ok(mut v) if json && r.chance(80) => {
                mutate_json(&mut r, &mut v);
                serde_json::to_vec(&v).unwrap()
            }
            _ => {
                let mut b = s.bytes.clone();
                mutate(&mut r, &mut b, s.hot);
                b
            }
        };
        runs += 1;
        let hang = units
            .get(&s.name)
            .map_or(Duration::from_secs(60), |u: &Duration| (15 * *u).max(Duration::from_secs(60)));
        *CURRENT.lock().unwrap_or_else(|e| e.into_inner()) =
            Some((Instant::now(), format!("{}-{runs}", s.name.replace('/', "_")), b.clone(), hang));
        let start = Instant::now();
        let (ok, peak) = measured(|| exercise(s.kind, &b, &work));
        let took = start.elapsed();
        *CURRENT.lock().unwrap_or_else(|e| e.into_inner()) = None;
        // A run of `bytes`, timed.
        let timed = |bytes: &[u8]| {
            let t = Instant::now();
            let _ = measured(|| exercise(s.kind, bytes, &work));
            t.elapsed()
        };
        // A run too slow against its seed's (run now, under the machine's load of the moment) is
        // run again: slow again against the seed's run of that moment, the input did it, not a
        // stall of a loaded machine.
        let mut seed = None;
        let slow = |took: Duration, seed: &mut Option<Duration>| {
            let mut unit = || *seed.insert(timed(&s.bytes));
            too_slow(took, &mut unit) && too_slow(timed(&b), &mut unit)
        };
        let why = match ok {
            None => Some(format!("panic at {}", LAST.lock().unwrap_or_else(|e| e.into_inner()))),
            // (A model's own weights count, not only the config's bytes.)
            Some(())
                if peak
                    > budget(b.len()).max(
                        if matches!(s.kind, Kind::Model(_) | Kind::Snapshot(_) | Kind::Demucs | Kind::Media(..)) {
                            512 << 20
                        } else {
                            0
                        },
                    ) =>
            {
                Some(format!("allocated {peak} bytes"))
            }
            Some(()) if slow(took, &mut seed) => Some(format!("took {took:?} (and again), its seed {seed:?}")),
            _ => None,
        };
        if let Some(u) = seed {
            units.insert(s.name.clone(), u);
        }
        if let Some(why) = why {
            let f = found.join(format!("{runs}-{:?}.bin", s.kind));
            std::fs::write(&f, &b).unwrap();
            let keep = std::env::temp_dir().join("loader-fuzz-found");
            std::fs::create_dir_all(&keep).ok();
            std::fs::write(keep.join(format!("{runs}-{:?}.bin", s.kind)), &b).ok();
            let line = format!("{} ({:?}, {} bytes): {why}", s.name, s.kind, b.len());
            eprintln!("FOUND {line}");
            failures.push(line);
        }
    }
    let _ = std::panic::take_hook();
    eprintln!("{runs} runs in {secs} s, {} failures", failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[cfg(feature = "media")]
#[test]
fn audio_headers_out_of_range_do_not_crash() {
    let m = oxinfer::media::Media::new();
    let dir = scratch("loader-audio");
    let p = dir.join("a.wav");
    let base = wav(64, 1, 16000);
    std::fs::write(&p, &base).unwrap();
    assert!(m.load_audio(&p, 16000).is_ok());
    // fmt fields (channels, rate, byte rate, block align, bits) and the data size.
    for (at, w) in [(22usize, 2usize), (24, 4), (28, 4), (32, 2), (34, 2), (40, 4), (4, 4), (16, 4)] {
        for v in [0u64, 1, 3, 0xffff, 0xffff_ffff, 0x7fff_ffff] {
            let mut b = base.clone();
            b[at..at + w].copy_from_slice(&v.to_le_bytes()[..w]);
            std::fs::write(&p, &b).unwrap();
            let start = Instant::now();
            let _ = bounded("load_audio", b.len(), || m.load_audio(&p, 16000).map(|s| s.len()));
            assert!(start.elapsed() < Duration::from_secs(20), "{at} = {v}");
        }
    }
}
