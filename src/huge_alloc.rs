//! Transparent huge pages for large allocations (Linux): [`HugeAlloc`], a global allocator a
//! binary may install, and [`advise`], the hint itself.
//!
//! A prompt pass allocates its buffers anew at every layer (activations, attention operands,
//! the results a device copies back), each the allocator's own mapping, and the first write to
//! each of its 4 kB pages is a page fault. On a system that gives huge pages to the memory
//! that asks for them (`/sys/kernel/mm/transparent_hugepage/enabled` at `madvise`, the default
//! of most distributions) the hint makes that one fault per 2 MB. DeepSeek V4.1 Flash 1214
//! UD-IQ1_S streamed on a DGX Spark, a warm 2,042-token prompt, three rounds: 97.1 to 97.7 s
//! -> 68.2 to 68.4 s on the CPU and 84.9 to 85.3 s -> 55.0 to 55.4 s with CUDA
//! (docs/deepseek-v4.md); Qwen4-35B-A3B UD-Q4_K_M, which is resident there, is unchanged.
//!
//! ```no_run
//! #[global_allocator]
//! static ALLOC: oxinfer::huge_alloc::HugeAlloc = oxinfer::huge_alloc::HugeAlloc;
//! ```

use std::alloc::{GlobalAlloc, Layout, System};

/// The smallest allocation [`HugeAlloc`] hints (two huge pages of 2 MB: one whole page inside
/// it at least, wherever it starts).
pub const MIN_BYTES: usize = 4 << 20;

/// The system allocator, with [`advise`] on every allocation of [`MIN_BYTES`] or more that is
/// not a decode step's ([`hinted`]), while the system gives huge pages without a wait
/// ([`advise`]). Results are the system allocator's; elsewhere than Linux it is the system
/// allocator. `OXINFER_HUGE_PAGES=0` in the environment turns the hint off, `always` gives it
/// whatever a fault costs.
pub struct HugeAlloc;

/// Whether [`HugeAlloc`] hints an allocation of `bytes` made on this thread now: one of
/// [`MIN_BYTES`] or more, outside the steps of a decoding loop
/// ([`crate::pool::decode_scope`]) and the rounds of a speculative one
/// ([`crate::pool::round_scope`]).
///
/// A decode step's buffers are made anew every few milliseconds (the logits of a batched
/// step: 8 rows over a vocabulary of 248k are 7.9 MB), and where the system finds no free
/// huge page a hinted buffer's first write waits for memory to be compacted
/// (`/sys/kernel/mm/transparent_hugepage/defrag` at `madvise`, the default): on a machine with
/// 125 GB, 8 to 14 of them free, a step of 8 rows of Qwen3.5-0.8B on an RTX 5080 (7.4 ms)
/// took 20 to 250 ms 49 times in 3,214, while `compact_stall` of `/proc/vmstat` rose by
/// 2,772; without the hint none took 20 ms and the count did not move
/// (docs/performance.md). A prompt pass's buffers are larger, live for the pass and are
/// written once each, which is what the hint is for.
///
/// A speculative round's are a step's too (the logits of a verification pass of 9 tokens
/// over Qwen3's vocabulary of 152k are 5.5 MB, every 21 ms): Qwen3-8B Q4_K_M with its DSpark
/// draft on that card, 2000 tokens in 452 rounds, 2 rounds of a hinted first run took 79 and
/// 202 ms for a median of 21.2 beside the three that are slow in any first run
/// (`compact_stall` +161 over the run); without the hint none of 1,356 did (the slowest
/// 24.1 ms; docs/server.md, the fourth round).
pub fn hinted(bytes: usize) -> bool {
    bytes >= MIN_BYTES && !crate::pool::in_decode_scope() && !crate::pool::in_round_scope()
}

/// A first write to a hinted buffer that takes this long waited for the system to find a huge
/// page ([`advise`]): zeroing a free one's 2 MB takes about a tenth of a millisecond, and the
/// restores above waited 29 to 495 ms a huge page (9.6 to 165.8 s over 335 of them). Not
/// measured: how many waits fall between the two.
#[cfg(target_os = "linux")]
const SLOW_FAULT: std::time::Duration = std::time::Duration::from_micros(500);

/// How long the hint is left out after such a write, doubled each time the next one waits
/// again, up to [`BACKOFF_MAX`] steps.
#[cfg(target_os = "linux")]
const BACKOFF: std::time::Duration = std::time::Duration::from_secs(1);
#[cfg(target_os = "linux")]
const BACKOFF_MAX: u32 = 6;

/// How many hinted buffers waited for a huge page at their first write, in this process
/// ([`advise`]: each such wait turns the hint off for a while).
pub fn slow_faults() -> u64 {
    SLOW.load(std::sync::atomic::Ordering::Relaxed)
}

static SLOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Asks for `[p, p + bytes)` on transparent huge pages: `madvise(MADV_HUGEPAGE)` on the whole
/// 2 MB pages inside the range. A hint: nothing where the system has no such pages, for a
/// range that holds none, elsewhere than Linux, or with `OXINFER_HUGE_PAGES=0`. It allocates
/// nothing (the allocator calls it) and does not change the memory's contents.
///
/// Where the system has no huge page free, a write to hinted memory waits for memory to be
/// compacted, at every page when that fails (`/sys/kernel/mm/transparent_hugepage/defrag` at
/// `madvise`): on a machine with 125 GB, 22 of them free in pieces and 140 MB in blocks of
/// 2 MB or more, restoring a conversation of 0.67 GB from the prompt cache took 9.6 to 165.8 s
/// for 0.27 to 0.30 s, `compact_stall` of `/proc/vmstat` rising by 5,240 to 6,372
/// (docs/performance.md).
/// So the hint measures itself: the first huge page of the range is written here (the byte it
/// holds, written back), and when that takes 0.5 ms or more (`SLOW_FAULT`) the range's hint is taken back and
/// none is given for 1 s (`BACKOFF`), twice as long each time the next try waits too (64 s at
/// most). `OXINFER_HUGE_PAGES=always`: the hint whatever it costs, as before. The caller owns
/// the range (a block the allocator just made): no other thread reads it meanwhile.
pub fn advise(p: *mut u8, bytes: usize) {
    #[cfg(target_os = "linux")]
    {
        use std::ffi::{c_char, c_void};
        use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
        const HUGE: usize = 2 << 20;
        const MADV_HUGEPAGE: i32 = 14;
        const MADV_NOHUGEPAGE: i32 = 15;
        unsafe extern "C" {
            fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
            fn getenv(name: *const c_char) -> *const c_char;
        }
        // 0: not read yet, 1: on, 2: off, 3: on whatever a fault costs. (`std::env`
        // allocates; this is called while allocating.)
        static STATE: AtomicU8 = AtomicU8::new(0);
        let state = match STATE.load(Ordering::Relaxed) {
            0 => {
                // SAFETY: a NUL-terminated name; the value is read at once, before any call
                // that could change the environment.
                let s = unsafe {
                    let v = getenv(c"OXINFER_HUGE_PAGES".as_ptr());
                    if v.is_null() {
                        1
                    } else if *v == b'0' as c_char && *v.add(1) == 0 {
                        2
                    } else if std::ffi::CStr::from_ptr(v).to_bytes() == b"always" {
                        3
                    } else {
                        1
                    }
                };
                STATE.store(s, Ordering::Relaxed);
                s
            }
            s => s,
        };
        let base = p as usize;
        let (a, z) = (base.next_multiple_of(HUGE), (base + bytes) / HUGE * HUGE);
        if state == 2 || z <= a {
            return;
        }
        // Milliseconds since the first call until which no hint is given, and how many
        // times in a row a hinted buffer's first write waited.
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        static QUIET_UNTIL: AtomicU64 = AtomicU64::new(0);
        static WAITED: AtomicU32 = AtomicU32::new(0);
        // (`Instant::now` and a `OnceLock` of one allocate nothing.)
        let t0 = std::time::Instant::now();
        let now = t0.duration_since(*START.get_or_init(|| t0)).as_millis() as u64;
        if state == 1 && now < QUIET_UNTIL.load(Ordering::Relaxed) {
            return;
        }
        // SAFETY: advice on whole pages inside the caller's range; contents are unchanged.
        unsafe { madvise(a as *mut c_void, z - a, MADV_HUGEPAGE) };
        if state == 3 {
            return;
        }
        // SAFETY: `a` is inside the caller's block, which no one else reads or writes yet;
        // the byte it holds is written back.
        // (Read as bytes that may not be set yet: a block as the allocator gives it.)
        unsafe {
            let q = a as *mut std::mem::MaybeUninit<u8>;
            q.write_volatile(q.read_volatile());
        }
        if t0.elapsed() >= SLOW_FAULT {
            SLOW.fetch_add(1, Ordering::Relaxed);
            let n = WAITED.fetch_add(1, Ordering::Relaxed).min(BACKOFF_MAX);
            QUIET_UNTIL.store(now + ((BACKOFF.as_millis() as u64) << n), Ordering::Relaxed);
            // SAFETY: as above.
            unsafe { madvise(a as *mut c_void, z - a, MADV_NOHUGEPAGE) };
        } else {
            WAITED.store(0, Ordering::Relaxed);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (p, bytes);
}

// SAFETY: every call is the system allocator's, whose contract this keeps; `advise` changes
// neither the block nor its contents.
unsafe impl GlobalAlloc for HugeAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() && hinted(layout.size()) {
            advise(p, layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() && hinted(layout.size()) {
            advise(p, layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract, passed on.
        unsafe { System.dealloc(p, layout) }
    }

    unsafe fn realloc(&self, p: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let q = unsafe { System.realloc(p, layout, new_size) };
        if !q.is_null() && hinted(new_size) {
            advise(q, new_size);
        }
        q
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The allocator gives the system allocator's memory, zeroed where asked, and keeps the
    /// contents through a growth past [`MIN_BYTES`]; the hint takes any range.
    #[test]
    fn huge_alloc_is_the_system_allocator() {
        for size in [1usize, 4096, MIN_BYTES - 1, MIN_BYTES, MIN_BYTES + 12345, 3 * MIN_BYTES] {
            let layout = Layout::from_size_align(size, 64).unwrap();
            // SAFETY: a layout of nonzero size; the block is freed with the layout it has.
            unsafe {
                let p = HugeAlloc.alloc_zeroed(layout);
                assert!(!p.is_null() && (p as usize).is_multiple_of(64));
                let s = std::slice::from_raw_parts_mut(p, size);
                assert!(s.iter().all(|&b| b == 0), "{size}");
                s.iter_mut().enumerate().for_each(|(i, b)| *b = i as u8);
                let q = HugeAlloc.realloc(p, layout, 2 * size + MIN_BYTES);
                assert!(!q.is_null());
                let s = std::slice::from_raw_parts(q, size);
                assert!(s.iter().enumerate().all(|(i, &b)| b == i as u8), "{size}");
                HugeAlloc.dealloc(q, Layout::from_size_align(2 * size + MIN_BYTES, 64).unwrap());
                let p = HugeAlloc.alloc(layout);
                assert!(!p.is_null());
                HugeAlloc.dealloc(p, layout);
            }
        }
        // Nor are a speculative round's.
        {
            assert!(hinted(MIN_BYTES));
            let _round = crate::pool::round_scope();
            assert!(!hinted(3 * MIN_BYTES));
        }
        assert!(hinted(MIN_BYTES));
        // A decode step's buffers are not hinted, whatever their size; the allocator still
        // gives them.
        assert!(hinted(MIN_BYTES) && !hinted(MIN_BYTES - 1));
        {
            let _decode = crate::pool::decode_scope();
            assert!(!hinted(MIN_BYTES) && !hinted(64 * MIN_BYTES));
            let layout = Layout::from_size_align(2 * MIN_BYTES, 64).unwrap();
            // SAFETY: as above.
            unsafe {
                let p = HugeAlloc.alloc_zeroed(layout);
                assert!(!p.is_null() && std::slice::from_raw_parts(p, 2 * MIN_BYTES).iter().all(|&b| b == 0));
                HugeAlloc.dealloc(p, layout);
            }
            // (Another thread is not in this one's scope.)
            assert!(std::thread::spawn(|| hinted(MIN_BYTES)).join().unwrap());
        }
        assert!(hinted(MIN_BYTES));
        let mut v = vec![7u8; 3 * MIN_BYTES];
        advise(v.as_mut_ptr(), v.len());
        advise(v[5..].as_mut_ptr(), 100);
        advise(v.as_mut_ptr(), 0);
        assert!(v.iter().all(|&b| b == 7));
    }
}
