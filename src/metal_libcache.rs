//! The Metal kernel libraries, compiled once per machine.
//!
//! The backend's kernels are 2458 in 0.8 MB of source, and Metal's compiler takes 13.4 s for
//! them as one library on an M3 Ultra (10.3 s of them for the matrix-vector kernels of each
//! weight format); Inkling-2's own library takes 4.4 s. macOS keeps compiled libraries in a
//! cache of its own, shared by every program without a bundle and rotated by size, so a
//! start found its library there (19 ms) or did not (13.4 s) by what else had been compiled
//! since.
//!
//! [`library`] keeps each library in oxinfer's kernel cache instead (`$OXINFER_KERNEL_CACHE`,
//! default `~/.cache/oxinfer/kernels`, `0` turns it off: the directory of the CUDA modules),
//! as `metal-<key>.lib`: the library as Metal serializes it, under a header of ours. The key
//! is a hash of the source, the language version, the system's build and the GPU's name, so
//! another build of oxinfer, a system update or another GPU compiles again and leaves the
//! old file to be pruned (the 96 most recently used stay: a library a weight format, see
//! below, and one more for each on a GPU that takes fewer threads a threadgroup).
//!
//! The same code: a library read back has the function hashes of the one compiled, in the
//! same order (checked on an M3 Ultra, macOS 27.2). Compiling the kernels as several
//! libraries does not keep the hashes (115 of the first 225 kernels get another hash when
//! the others are left out of the source), so a split that goes by the model would make a
//! kernel's code depend on what else was loaded. The split that is made is fixed instead:
//! one library per weight format holds its matrix-vector kernels and, on the SIMD-group
//! path, regular dense and grouped GGUF GEMMs. That path also loads each group of media
//! kernels independently (`metal_media.rs`). Each library has the same source on every
//! start, whether loaded on demand or when opening a GGUF. [`without_kernels`] extracts the
//! common definitions and templates. Output parity is measured against a single library
//! (docs/platforms.md, "A start that takes 13 s more on a Mac").
//! `OXINFER_METAL_LIBRARIES=one` compiles the one library as before.
//!
//! A file is written under a temporary name and renamed; it is used only when its header
//! names this key, its length and checksum hold, Metal loads it and it has the count of
//! functions it was stored with. Anything else is removed and compiled again. Storing takes
//! `serializeToURL:error:` on the library, which Metal declares for dynamic libraries and
//! binary archives only: where a library does not answer to it nothing is stored and every
//! start compiles, as before.

use crate::platform::gpu::metal::{Id, Objc, Sel};
use std::ffi::{CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// The header: magic, key (16 bytes), the library's length, its checksum, its functions.
const MAGIC: &[u8; 8] = b"OXMTLIB1";
const HEADER: usize = 8 + 16 + 8 + 8 + 8;
/// The files kept: the most recently used ones.
const KEEP: usize = 96;

/// The kernel cache: `$OXINFER_KERNEL_CACHE` (`0`: none), else `~/.cache/oxinfer/kernels`
/// (on iOS in the app's Library/Caches); in the library's tests `oxinfer-test-kernels` under
/// the temporary directory, as the integration tests name it (`tests/isolate`).
pub(crate) fn dir() -> Option<PathBuf> {
    match std::env::var_os("OXINFER_KERNEL_CACHE") {
        Some(v) if v == "0" || v.is_empty() => None,
        Some(v) => Some(PathBuf::from(v)),
        #[cfg(test)]
        None => Some(std::env::temp_dir().join("oxinfer-test-kernels")),
        #[cfg(not(test))]
        None => {
            let home = PathBuf::from(std::env::var_os("HOME")?);
            Some(if cfg!(target_os = "ios") {
                home.join("Library").join("Caches").join("oxinfer").join("kernels")
            } else {
                home.join(".cache").join("oxinfer").join("kernels")
            })
        }
    }
}

/// A 64-bit checksum (xxHash64's rounds): 43 MB in a few milliseconds.
fn sum(seed: u64, b: &[u8]) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;
    const P5: u64 = 0x27D4_EB2F_1656_67C5;
    let round = |acc: u64, w: u64| acc.wrapping_add(w.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
    let (blocks, rest) = b.as_chunks::<32>();
    let mut h = if blocks.is_empty() {
        seed.wrapping_add(P5)
    } else {
        let mut v = [
            seed.wrapping_add(P1).wrapping_add(P2),
            seed.wrapping_add(P2),
            seed,
            seed.wrapping_sub(P1),
        ];
        for c in blocks {
            let (words, _) = c.as_chunks::<8>();
            for (v, w) in v.iter_mut().zip(words) {
                *v = round(*v, u64::from_le_bytes(*w));
            }
        }
        let mut h = v[0]
            .rotate_left(1)
            .wrapping_add(v[1].rotate_left(7))
            .wrapping_add(v[2].rotate_left(12))
            .wrapping_add(v[3].rotate_left(18));
        for v in v {
            h = (h ^ round(0, v)).wrapping_mul(P1).wrapping_add(P4);
        }
        h
    };
    h = h.wrapping_add(b.len() as u64);
    let (words, bytes) = rest.as_chunks::<8>();
    for w in words {
        h = (h ^ round(0, u64::from_le_bytes(*w)))
            .rotate_left(27)
            .wrapping_mul(P1)
            .wrapping_add(P4);
    }
    for &x in bytes {
        h = (h ^ u64::from(x).wrapping_mul(P5)).rotate_left(11).wrapping_mul(P1);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(P2);
    h ^= h >> 29;
    h = h.wrapping_mul(P3);
    h ^ (h >> 32)
}

/// These values are part of the on-disk cache key. Keep the original
/// language-version byte for the two existing compilation modes.
#[derive(Clone, Copy, Eq, PartialEq)]
#[repr(u8)]
enum Mode {
    Default = 0,
    Metal4 = 1,
    Precise = 2,
}

/// The key of a library: its source, compile settings, system and GPU.
fn key(src: &str, mode: Mode, system: &str, gpu: &str) -> [u8; 16] {
    let mut b = Vec::with_capacity(src.len() + system.len() + gpu.len() + 64);
    b.extend_from_slice(MAGIC);
    b.push(mode as u8);
    for part in [system, gpu, src] {
        b.extend_from_slice(&(part.len() as u64).to_le_bytes());
        b.extend_from_slice(part.as_bytes());
    }
    let mut k = [0u8; 16];
    k[..8].copy_from_slice(&sum(0, &b).to_le_bytes());
    k[8..].copy_from_slice(&sum(0x6f78_696e_6665_7200, &b).to_le_bytes());
    k
}

fn file_name(key: &[u8; 16]) -> String {
    let hex: String = key.iter().map(|b| format!("{b:02x}")).collect();
    format!("metal-{hex}.lib")
}

/// A cache file: the header and `lib`, a library of `functions` functions.
fn pack(key: &[u8; 16], functions: u64, lib: &[u8]) -> Vec<u8> {
    let mut f = Vec::with_capacity(HEADER + lib.len());
    f.extend_from_slice(MAGIC);
    f.extend_from_slice(key);
    f.extend_from_slice(&(lib.len() as u64).to_le_bytes());
    f.extend_from_slice(&sum(0, lib).to_le_bytes());
    f.extend_from_slice(&functions.to_le_bytes());
    f.extend_from_slice(lib);
    f
}

/// The library in a cache file and its count of functions; None unless the file is whole
/// and is this key's.
fn unpack<'a>(file: &'a [u8], key: &[u8; 16]) -> Option<(&'a [u8], u64)> {
    if file.len() <= HEADER || &file[..8] != MAGIC || &file[8..24] != key {
        return None;
    }
    let word = |at: usize| u64::from_le_bytes(file[at..at + 8].try_into().unwrap());
    let lib = &file[HEADER..];
    // (A Metal library starts with `MTLB`.)
    (word(24) == lib.len() as u64 && word(32) == sum(0, lib) && lib.starts_with(b"MTLB")).then_some((lib, word(40)))
}

/// `bytes` as `dir/name`, whole or not at all: written under a name of this process and
/// renamed. Then the oldest files beyond [`KEEP`] go, and what a writer that died left.
fn store(dir: &Path, name: &str, bytes: &[u8]) -> bool {
    static N: AtomicU64 = AtomicU64::new(0);
    if std::fs::create_dir_all(dir).is_err() {
        return false;
    }
    let tmp = dir.join(format!("{name}.{}-{}.tmp", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let ok = std::fs::write(&tmp, bytes).is_ok() && std::fs::rename(&tmp, dir.join(name)).is_ok();
    if !ok {
        let _ = std::fs::remove_file(&tmp);
    }
    prune(dir, name);
    ok
}

/// Removes the library files of `dir` beyond the [`KEEP`] most recently used (`keep` stays),
/// and temporary files older than an hour.
fn prune(dir: &Path, keep: &str) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let now = std::time::SystemTime::now();
    let mut libs = Vec::new();
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if !name.starts_with("metal-") {
            continue;
        }
        let Some(at) = e.metadata().ok().and_then(|m| m.modified().ok()) else {
            continue;
        };
        if name.ends_with(".tmp") || name.ends_with(".metallib") {
            if now.duration_since(at).is_ok_and(|d| d.as_secs() > 3600) {
                let _ = std::fs::remove_file(e.path());
            }
        } else if name.ends_with(".lib") && name != keep {
            libs.push((at, e.path()));
        }
    }
    libs.sort();
    let extra = (libs.len() + 1).saturating_sub(KEEP);
    for (_, p) in libs.into_iter().take(extra) {
        let _ = std::fs::remove_file(p);
    }
}

/// Marks a file as used (its modification time is what [`prune`] goes by), once a day.
fn touch(path: &Path) {
    let now = std::time::SystemTime::now();
    let fresh = std::fs::metadata(path)
        .and_then(|m| m.modified())
        .is_ok_and(|at| now.duration_since(at).is_ok_and(|d| d.as_secs() < 86400));
    if !fresh && let Ok(f) = std::fs::OpenOptions::new().write(true).open(path) {
        let _ = f.set_modified(now);
    }
}

/// Whether `code` (a line outside any braces, comments removed) is only instantiations of
/// kernel macros: `ATTN(2, 1) ATTN(2, 2)`, `GEMM(gemm_F32, F32W2, MK_GG(F32W2)) GG(F16)`.
fn only_macro_calls(code: &str) -> bool {
    let mut rest = code.trim();
    if rest.is_empty() {
        return false;
    }
    while !rest.is_empty() {
        let name = rest.len()
            - rest
                .trim_start_matches(|c: char| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
                .len();
        if name == 0 || !rest.as_bytes()[0].is_ascii_uppercase() || !rest[name..].starts_with('(') {
            return false;
        }
        // (The call's closing parenthesis: its arguments may hold calls of their own.)
        let mut open = 0usize;
        let Some(close) = rest[name..].find(|c: char| {
            match c {
                '(' => open += 1,
                ')' => open -= 1,
                _ => {}
            }
            open == 0
        }) else {
            return false;
        };
        rest = rest[name + close + 1..].trim_start().trim_start_matches(';').trim_start();
    }
    true
}

/// `src` without its kernels: the definitions `kernel void name(...) { ... }` at the top
/// level and the lines that only instantiate kernel macros go; the types, functions,
/// templates, macros and top-level pragmas stay, in their order. What a library of a weight format's
/// matvec kernels is compiled after: they need the templates of the decode source, not its
/// 550 kernels (which were 2 s of each such library's 2.2 to 2.8 s).
pub(crate) fn without_kernels(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let (mut depth, mut skipping, mut body) = (0i32, false, false);
    let mut directive = false;
    let mut pragma = false;
    for line in src.lines() {
        let t = line.trim();
        if directive || t.starts_with('#') {
            // Directives can span lines. A pragma in a removed kernel belongs
            // to that kernel. Hoisting it can change a later function's math
            // or leave a loop hint where Metal expects a declaration.
            if !directive {
                pragma = t[1..].split_ascii_whitespace().next() == Some("pragma");
            }
            directive = t.ends_with('\\');
            if !(skipping && pragma) {
                out.push_str(line);
                out.push('\n');
            }
            continue;
        }
        let code = line.split("//").next().unwrap_or("");
        if !skipping && depth == 0 {
            if t.starts_with("kernel ") {
                (skipping, body) = (true, false);
            } else if only_macro_calls(code) {
                continue;
            }
        }
        let (open, close) = (code.matches('{').count() as i32, code.matches('}').count() as i32);
        depth += open - close;
        if skipping {
            body |= open > 0;
            if body && depth == 0 {
                skipping = false;
            }
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// The Objective-C calls of this file.
struct Rt<'a> {
    o: &'a Objc,
    device: Id,
    msg0: unsafe extern "C" fn(Id, Sel) -> Id,
    msg1: unsafe extern "C" fn(Id, Sel, Id) -> Id,
    count: unsafe extern "C" fn(Id, Sel) -> u64,
    get_class: unsafe extern "C" fn(*const c_char) -> Id,
}

impl Rt<'_> {
    fn string(&self, s: &str) -> Option<Id> {
        let c = CString::new(s).ok()?;
        let f: unsafe extern "C" fn(Id, Sel, *const c_char) -> Id = self.o.msg_send();
        // SAFETY: `stringWithUTF8String:` copies the bytes of a NUL-terminated string.
        let ns = unsafe {
            f(
                (self.get_class)(c"NSString".as_ptr()),
                self.o.sel(c"stringWithUTF8String:"),
                c.as_ptr(),
            )
        };
        (!ns.is_null()).then_some(ns)
    }
    fn error(&self, err: Id) -> String {
        if err.is_null() {
            return String::new();
        }
        // SAFETY: `localizedDescription` returns an NSString owned by the NSError.
        unsafe { self.o.nsstring_to_string((self.msg0)(err, self.o.sel(c"localizedDescription"))) }
    }
    fn release(&self, obj: Id) {
        let f: unsafe extern "C" fn(Id, Sel) = self.o.msg_send();
        // SAFETY: `obj` is an object this file owns a reference of.
        unsafe { f(obj, self.o.sel(c"release")) }
    }
    /// The count of a library's functions.
    fn functions(&self, lib: Id) -> u64 {
        // SAFETY: `functionNames` returns an NSArray owned by the library.
        unsafe { (self.count)((self.msg0)(lib, self.o.sel(c"functionNames")), self.o.sel(c"count")) }
    }
    fn compile(&self, src: &str, mode: Mode) -> Result<Id, String> {
        let ns = self.string(src).ok_or("the kernels' source is not a C string")?;
        let mut opts: Id = std::ptr::null_mut();
        if mode != Mode::Default {
            // SAFETY: a class lookup by name, and alloc / init of what it returns.
            let cls = unsafe { (self.get_class)(c"MTLCompileOptions".as_ptr()) };
            if cls.is_null() {
                return Err("no MTLCompileOptions".into());
            }
            opts = unsafe { (self.msg0)((self.msg0)(cls, self.o.sel(c"alloc")), self.o.sel(c"init")) };
            if opts.is_null() {
                return Err("failed to allocate MTLCompileOptions".into());
            }
            if mode == Mode::Metal4 {
                let set_ver: unsafe extern "C" fn(Id, Sel, u64) = self.o.msg_send();
                unsafe { set_ver(opts, self.o.sel(c"setLanguageVersion:"), 0x4_0000) }; // MTLLanguageVersion4_0
            } else {
                // Equivalent to MTLMathModeSafe, also on systems predating mathMode.
                let set_fast: unsafe extern "C" fn(Id, Sel, u8) = self.o.msg_send();
                unsafe { set_fast(opts, self.o.sel(c"setFastMathEnabled:"), 0) };
            }
        }
        let new_lib: unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id = self.o.msg_send();
        let mut err: Id = std::ptr::null_mut();
        // SAFETY: the device, an NSString, options or nil, and where to put an NSError.
        let lib = unsafe { new_lib(self.device, self.o.sel(c"newLibraryWithSource:options:error:"), ns, opts, &mut err) };
        if !opts.is_null() {
            self.release(opts);
        }
        if lib.is_null() {
            return Err(self.error(err));
        }
        Ok(lib)
    }
    /// The library in `bytes` (a serialized one), or None.
    fn load(&self, bytes: &[u8]) -> Option<Id> {
        type Create = unsafe extern "C" fn(*const c_void, usize, *mut c_void, *mut c_void) -> Id;
        // SAFETY: libSystem is loaded in every process; opening it again gives its handle.
        let system = unsafe { dlsym::Library::open("/usr/lib/libSystem.B.dylib") }.ok()?;
        let create = unsafe { system.get::<Create>(c"dispatch_data_create") }.ok()?;
        let free = unsafe { system.get::<unsafe extern "C" fn(Id)>(c"dispatch_release") }.ok()?;
        // SAFETY: with no destructor the data object copies `bytes`.
        let data = unsafe { create.call((bytes.as_ptr().cast(), bytes.len(), std::ptr::null_mut(), std::ptr::null_mut())) };
        if data.is_null() {
            return None;
        }
        let new_lib: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id = self.o.msg_send();
        let mut err: Id = std::ptr::null_mut();
        // SAFETY: the device, a dispatch data object, and where to put an NSError.
        let lib = unsafe { new_lib(self.device, self.o.sel(c"newLibraryWithData:error:"), data, &mut err) };
        unsafe { free.call((data,)) };
        (!lib.is_null()).then_some(lib)
    }
    /// The bytes Metal serializes `lib` to, through a file of this process in `dir`; None
    /// where a library does not serialize.
    fn serialize(&self, lib: Id, dir: &Path, name: &str) -> Option<Vec<u8>> {
        let sel = self.o.sel(c"serializeToURL:error:");
        let responds: unsafe extern "C" fn(Id, Sel, Sel) -> u8 = self.o.msg_send();
        // SAFETY: a question every object answers.
        if unsafe { responds(lib, self.o.sel(c"respondsToSelector:"), sel) } == 0 {
            return None;
        }
        std::fs::create_dir_all(dir).ok()?;
        let tmp = dir.join(format!("{name}.{}.metallib", std::process::id()));
        let path = self.string(tmp.to_str()?)?;
        // SAFETY: `fileURLWithPath:` of an NSString.
        let url = unsafe { (self.msg1)((self.get_class)(c"NSURL".as_ptr()), self.o.sel(c"fileURLWithPath:"), path) };
        if url.is_null() {
            return None;
        }
        let write: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> u8 = self.o.msg_send();
        let mut err: Id = std::ptr::null_mut();
        // SAFETY: the selector the library answers to, with an NSURL and where to put an NSError.
        let ok = unsafe { write(lib, sel, url, &mut err) } != 0;
        let bytes = if ok { std::fs::read(&tmp).ok() } else { None };
        let _ = std::fs::remove_file(&tmp);
        bytes
    }
}

/// The library of `src` for `device` (Metal 4's language when `metal4`): from the kernel
/// cache where it is there, else compiled and stored. The error is the compiler's.
pub(crate) fn library(o: &Objc, device: Id, src: &str, metal4: bool) -> Result<Id, String> {
    library_mode(o, device, src, if metal4 { Mode::Metal4 } else { Mode::Default })
}

/// Compile without fast math. Kernels requiring separate multiply and add
/// roundings must also disable contraction in their source.
pub(super) fn precise(o: &Objc, device: Id, src: &str) -> Result<Id, String> {
    library_mode(o, device, src, Mode::Precise)
}

fn library_mode(o: &Objc, device: Id, src: &str, mode: Mode) -> Result<Id, String> {
    // `OXINFER_METAL_SALT=text`: a comment at the end of every source, so that neither this
    // cache nor macOS's has the library (to time the compiler: the code is the same).
    if let Some(salt) = std::env::var("OXINFER_METAL_SALT").ok().filter(|s| !s.contains('\n')) {
        let salted = format!("{src}\n// {salt}\n");
        return library_in(dir().as_deref(), o, device, &salted, mode).map(|(lib, _)| lib);
    }
    library_in(dir().as_deref(), o, device, src, mode).map(|(lib, _)| lib)
}

/// [`library`] with the cache at `dir` (None: no cache), and whether the library was read
/// from it.
fn library_in(dir: Option<&Path>, o: &Objc, device: Id, src: &str, mode: Mode) -> Result<(Id, bool), String> {
    let symbol = |e: dlsym::Error| e.to_string();
    // SAFETY: the Objective-C runtime's own functions, by their C signatures.
    let (get_class, push, pop) = unsafe {
        (
            o.objc
                .get::<unsafe extern "C" fn(*const c_char) -> Id>(c"objc_getClass")
                .map_err(symbol)?
                .into_inner(),
            o.objc
                .get::<unsafe extern "C" fn() -> *mut c_void>(c"objc_autoreleasePoolPush")
                .map_err(symbol)?
                .into_inner(),
            o.objc
                .get::<unsafe extern "C" fn(*mut c_void)>(c"objc_autoreleasePoolPop")
                .map_err(symbol)?
                .into_inner(),
        )
    };
    let rt = Rt {
        o,
        device,
        msg0: o.msg_send(),
        msg1: o.msg_send(),
        count: o.msg_send(),
        get_class,
    };
    // (The strings, the URL and the errors made here are released with this pool; a
    // library is the caller's.)
    // SAFETY: a pool pushed and popped on this thread, around calls that keep nothing of it.
    let pool = unsafe { push() };
    let r = cached(&rt, dir, src, mode);
    unsafe { pop(pool) };
    r
}

fn cached(rt: &Rt, dir: Option<&Path>, src: &str, mode: Mode) -> Result<(Id, bool), String> {
    let trace = std::env::var_os("OXINFER_METAL_TRACE").is_some();
    let t = std::time::Instant::now();
    let Some(dir) = dir else {
        let lib = rt.compile(src, mode)?;
        if trace {
            eprintln!(
                "[metal: a library compiled in {:.0} ms (no kernel cache)]",
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        return Ok((lib, false));
    };
    // SAFETY: property reads of the process and of the device, NSStrings they own.
    let (system, gpu) = unsafe {
        let info = (rt.msg0)((rt.get_class)(c"NSProcessInfo".as_ptr()), rt.o.sel(c"processInfo"));
        (
            rt.o.nsstring_to_string((rt.msg0)(info, rt.o.sel(c"operatingSystemVersionString"))),
            rt.o.nsstring_to_string((rt.msg0)(rt.device, rt.o.sel(c"name"))),
        )
    };
    let key = key(src, mode, &system, &gpu);
    let name = file_name(&key);
    let path = dir.join(&name);
    if let Ok(file) = std::fs::read(&path) {
        let lib = unpack(&file, &key).and_then(|(bytes, functions)| {
            let lib = rt.load(bytes)?;
            if rt.functions(lib) != functions {
                rt.release(lib);
                return None;
            }
            Some(lib)
        });
        if let Some(lib) = lib {
            touch(&path);
            if trace {
                eprintln!(
                    "[metal: a library of {:.1} MB read from {} in {:.0} ms]",
                    file.len() as f64 / 1e6,
                    path.display(),
                    t.elapsed().as_secs_f64() * 1e3
                );
            }
            return Ok((lib, true));
        }
        // Cut short, damaged, or of a Metal that does not take it: compiled again below.
        let _ = std::fs::remove_file(&path);
        if trace {
            eprintln!("[metal: {} is not a library of this build: removed]", path.display());
        }
    }
    let lib = rt.compile(src, mode)?;
    let compiled = t.elapsed().as_secs_f64() * 1e3;
    // Stored only as a file that reads back as this library.
    let functions = rt.functions(lib);
    let stored = rt.serialize(lib, dir, &name).is_some_and(|bytes| {
        let file = pack(&key, functions, &bytes);
        let whole = unpack(&file, &key).and_then(|(b, _)| rt.load(b)).is_some_and(|back| {
            let same = rt.functions(back) == functions;
            rt.release(back);
            same
        });
        whole && store(dir, &name, &file)
    });
    if trace {
        eprintln!(
            "[metal: a library of {functions} kernels compiled in {compiled:.0} ms, {} in {:.0} ms]",
            if stored {
                format!("kept as {}", path.display())
            } else {
                format!("not kept in {}", dir.display())
            },
            t.elapsed().as_secs_f64() * 1e3 - compiled
        );
    }
    Ok((lib, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kernel_local_pragma_does_not_escape_to_file_scope() {
        let src = r#"#pragma clang fp reassociate(off)
kernel void one(device float* x [[buffer(0)]]) {
    #pragma clang fp contract(off)
    # pragma unroll \
        4
    for (uint i = 0; i < 4; i++) x[i] *= x[i];
}
inline float twice(float x) { return x + x; }
"#;
        assert_eq!(
            without_kernels(src),
            "#pragma clang fp reassociate(off)\ninline float twice(float x) { return x + x; }\n"
        );
    }

    #[test]
    fn a_source_without_its_kernels_keeps_everything_else() {
        let src = "#include <metal_stdlib>\n\
                   struct P { uint n; };\n\
                   inline float f(float a) { return a * 2.f; } // not a kernel {\n\
                   #define K(N, D) \\\n\
                   kernel void N(device float* x [[buffer(0)]]) { \\\n\
                       x[0] = D; }\n\
                   kernel void one(device float* x [[buffer(0)]],\n\
                                   uint i [[thread_position_in_grid]]) {\n\
                       if (i < 4) { x[i] = f(x[i]); }\n\
                   }\n\
                   K(two, 2) K(three, 3)\n\
                   #pragma clang fp reassociate(off)\n\
                   template <typename T> inline T g(T a) {\n\
                       return a;\n\
                   }\n\
                   static const float TABLE[2] = { 1.f, 2.f };\n";
        let got = without_kernels(src);
        assert!(!got.contains("kernel void one") && !got.contains("K(two, 2)"), "{got}");
        for kept in [
            "#include <metal_stdlib>",
            "struct P { uint n; };",
            "inline float f(float a)",
            "#define K(N, D)",
            "kernel void N(device float* x [[buffer(0)]]) {",
            "x[0] = D; }",
            "#pragma clang fp reassociate(off)",
            "template <typename T> inline T g(T a) {",
            "return a;",
            "static const float TABLE[2] = { 1.f, 2.f };",
        ] {
            assert!(got.contains(kept), "{kept} is gone:\n{got}");
        }
        assert_eq!(got.lines().count(), src.lines().count() - 5);
        assert!(only_macro_calls("ATTN(2, 1) ATTN_H(16, 4);"));
        assert!(only_macro_calls("GEMM(gemm_F32, F32W2, MK_GG(F32W2)) GG(F16)"));
        assert!(!only_macro_calls("float x = F(1);") && !only_macro_calls("F(G(1)") && !only_macro_calls("f(1)"));
    }

    const SRC: &str = "#include <metal_stdlib>\nusing namespace metal;\n\
        kernel void twice(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] *= 2.0f; }\n\
        kernel void thrice(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] *= 3.0f; }\n";

    #[test]
    fn the_checksum_tells_bytes_apart() {
        let mut b: Vec<u8> = (0..1000u32).map(|i| (i * 7 + 3) as u8).collect();
        for n in [0, 1, 7, 8, 31, 32, 33, 100, 1000] {
            let h = sum(0, &b[..n]);
            assert_ne!(h, sum(1, &b[..n]), "the seed, at {n} bytes");
            if n > 0 {
                b[n / 2] ^= 0x10;
                assert_ne!(h, sum(0, &b[..n]), "a flipped bit in {n} bytes");
                b[n / 2] ^= 0x10;
                assert_ne!(h, sum(0, &b[..n - 1]), "a byte less than {n}");
            }
        }
        // (xxHash64 of nothing with seed 0: the rounds are its own.)
        assert_eq!(sum(0, &[]), 0xEF46_DB37_51D8_E999);
    }

    #[test]
    fn a_file_is_taken_whole_and_for_its_key_only() {
        let k = key("kernel", Mode::Default, "Version 27.2 (Build 26B131)", "Apple M3 Ultra");
        for (src, mode, system, gpu) in [
            ("kernel ", Mode::Default, "Version 27.2 (Build 26B131)", "Apple M3 Ultra"),
            ("kernel", Mode::Precise, "Version 27.2 (Build 26B131)", "Apple M3 Ultra"),
            ("kernel", Mode::Metal4, "Version 27.2 (Build 26B131)", "Apple M3 Ultra"),
            ("kernel", Mode::Default, "Version 27.3 (Build 26C5)", "Apple M3 Ultra"),
            ("kernel", Mode::Default, "Version 27.2 (Build 26B131)", "Apple M5 Max"),
        ] {
            assert_ne!(k, key(src, mode, system, gpu));
        }
        let lib: Vec<u8> = b"MTLB".iter().copied().chain((0..500u32).map(|i| i as u8)).collect();
        let file = pack(&k, 7, &lib);
        assert_eq!(unpack(&file, &k), Some((&lib[..], 7)));
        let other = key("another", Mode::Default, "", "");
        assert_eq!(unpack(&file, &other), None, "another key's file");
        assert_eq!(unpack(&file[..file.len() - 1], &k), None, "cut short");
        assert_eq!(unpack(&file[..HEADER], &k), None, "a header alone");
        assert_eq!(unpack(&[], &k), None);
        for at in [0, 9, 25, 33, HEADER, HEADER + 200, file.len() - 1] {
            let mut f = file.clone();
            f[at] ^= 1;
            assert_eq!(unpack(&f, &k), None, "a flipped bit at {at}");
        }
        let mut longer = file.clone();
        longer.push(0);
        assert_eq!(unpack(&longer, &k), None, "a byte more");
    }

    #[test]
    fn the_oldest_files_go() {
        let dir = crate::testdir::TestDir::new("metal-libcache-prune");
        let at = |days: u64| std::time::SystemTime::now() - std::time::Duration::from_secs(days * 86400);
        let put = |name: &str, days: u64| {
            let p = dir.join(name);
            std::fs::write(&p, b"x").unwrap();
            std::fs::File::options()
                .write(true)
                .open(&p)
                .unwrap()
                .set_modified(at(days))
                .unwrap();
        };
        for i in 0..KEEP + 3 {
            put(&format!("metal-{i:032x}.lib"), 100 - i as u64);
        }
        put("metal-old.lib.1-0.tmp", 1);
        put("metal-new.lib.1-1.tmp", 0);
        put("metal-old.lib.1.metallib", 2);
        put("cuda-module.bin", 400);
        assert!(store(&dir, "metal-new.lib", b"new"));
        let mut left: Vec<String> = std::fs::read_dir(&*dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        // The newest 15 of the 19 and the one stored; another program's file and a live
        // writer's stay.
        let mut want: Vec<String> = (4..KEEP + 3).map(|i| format!("metal-{i:032x}.lib")).collect();
        want.extend(["metal-new.lib", "metal-new.lib.1-1.tmp", "cuda-module.bin"].map(String::from));
        want.sort();
        assert_eq!(left, want);
        assert_eq!(std::fs::read(dir.join("metal-new.lib")).unwrap(), b"new");
        // A file in use is marked so, once a day.
        let old = dir.join(format!("metal-{:032x}.lib", 4));
        touch(&old);
        assert!(std::fs::metadata(&old).unwrap().modified().unwrap() > at(1));
    }

    /// A library's functions, sorted.
    fn names(rt: &Rt, lib: Id) -> Vec<String> {
        // SAFETY: `functionNames` is an NSArray of NSStrings owned by the library.
        unsafe {
            let a = (rt.msg0)(lib, rt.o.sel(c"functionNames"));
            let at: unsafe extern "C" fn(Id, Sel, u64) -> Id = rt.o.msg_send();
            let mut v: Vec<String> = (0..(rt.count)(a, rt.o.sel(c"count")))
                .map(|i| rt.o.nsstring_to_string(at(a, rt.o.sel(c"objectAtIndex:"), i)))
                .collect();
            v.sort();
            v
        }
    }

    #[test]
    fn a_library_is_compiled_once_and_a_bad_file_is_compiled_again() {
        let Ok(o) = Objc::open() else { return };
        let device = o.default_device();
        if device.is_null() {
            eprintln!("[no Metal device: skipped]");
            return;
        }
        let rt = Rt {
            o: &o,
            device,
            msg0: o.msg_send(),
            msg1: o.msg_send(),
            count: o.msg_send(),
            get_class: unsafe { o.objc.get(c"objc_getClass").unwrap().into_inner() },
        };
        let dir = crate::testdir::TestDir::new("metal-libcache");
        let files = || -> Vec<PathBuf> {
            let mut v: Vec<PathBuf> = std::fs::read_dir(dir.path())
                .map(|d| d.map(|e| e.unwrap().path()).collect())
                .unwrap_or_default();
            v.sort();
            v
        };
        let both = ["thrice".to_string(), "twice".to_string()];
        let get = |dir: Option<&Path>, src: &str| {
            let (lib, read) = library_in(dir, &o, device, src, Mode::Default).unwrap();
            (names(&rt, lib), read)
        };
        let dir = dir.path();

        // No cache: compiled, nothing written.
        assert_eq!(get(None, SRC), (both.to_vec(), false));
        assert!(files().is_empty());

        // The first use compiles and stores one file, with nothing else left beside it.
        assert_eq!(get(Some(dir), SRC), (both.to_vec(), false));
        let stored = files();
        if stored.is_empty() {
            // (A Metal whose libraries do not serialize: every start compiles.)
            eprintln!("[this Metal's libraries do not serialize: nothing is cached]");
            return;
        }
        assert_eq!(stored.len(), 1, "{stored:?}");
        let file = std::fs::read(&stored[0]).unwrap();

        // The second reads it, and its kernels are there.
        assert_eq!(get(Some(dir), SRC), (both.to_vec(), true));
        assert_eq!(files(), stored);

        // Another source is another file.
        let other = SRC.replace("thrice", "four_times");
        let others = ["four_times".to_string(), "twice".to_string()];
        assert_eq!(get(Some(dir), &other), (others.to_vec(), false));
        assert_eq!(get(Some(dir), &other), (others.to_vec(), true));
        assert_eq!(files().len(), 2);

        // A file cut short, one with a flipped bit, one that is not a library under a
        // header that holds, and one of another count of functions: each is dropped,
        // compiled again and stored whole.
        let mut flipped = file.clone();
        let mid = flipped.len() / 2;
        flipped[mid] ^= 0x40;
        let key: [u8; 16] = file[8..24].try_into().unwrap();
        let junk = pack(&key, 2, b"MTLB and nothing a library has after it");
        let miscounted = pack(&key, 3, &file[HEADER..]);
        for (what, bad) in [
            ("cut short", &file[..file.len() / 2]),
            ("empty", &[][..]),
            ("a flipped bit", &flipped[..]),
            ("not a library", &junk[..]),
            ("another count of functions", &miscounted[..]),
        ] {
            std::fs::write(&stored[0], bad).unwrap();
            assert_eq!(get(Some(dir), SRC), (both.to_vec(), false), "{what}");
            let again = std::fs::read(&stored[0]).unwrap();
            assert!(unpack(&again, &key).is_some_and(|(_, n)| n == 2), "{what}: not stored again whole");
            assert_eq!(files().len(), 2, "{what}");
            assert_eq!(get(Some(dir), SRC), (both.to_vec(), true), "{what}");
        }

        // A source that does not compile gives the compiler's words and no file.
        let e = library_in(Some(dir), &o, device, "kernel void broken( {", Mode::Default).unwrap_err();
        assert!(e.contains("error"), "{e}");
        assert_eq!(files().len(), 2);

        // A directory that cannot be made: compiled all the same.
        let blocked = stored[0].join("under-a-file");
        assert_eq!(get(Some(&blocked), &other), (others.to_vec(), false));
    }
}
