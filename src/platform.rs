//! Runtime platform detection: CPU architecture and SIMD features, core count, memory, and GPUs
//! (CUDA, Metal, Vulkan) probed by loading the vendor libraries at run time with `dlsym`, so the
//! binary never links against them and runs everywhere with the CPU path as the fallback.

use std::fmt::Write as _;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GpuKind {
    Cuda,
    Metal,
    Vulkan,
}

impl GpuKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            GpuKind::Cuda => "cuda",
            GpuKind::Metal => "metal",
            GpuKind::Vulkan => "vulkan",
        }
    }
}

#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GpuInfo {
    pub kind: GpuKind,
    pub index: usize,
    pub name: String,
    /// Device-local (or unified) memory in bytes when the API reports it.
    pub memory_bytes: Option<u64>,
    pub driver: String,
    pub unified_memory: bool,
}

impl GpuInfo {
    /// A Vulkan implementation that runs on the CPU (llvmpipe, SwiftShader).
    pub fn is_software(&self) -> bool {
        self.kind == GpuKind::Vulkan && self.driver.ends_with("(cpu)")
    }
}

#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct CpuInfo {
    pub arch: &'static str,
    pub os: &'static str,
    pub features: Vec<&'static str>,
    pub cores: usize,
    pub memory_bytes: Option<u64>,
}

#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct Platform {
    pub cpu: CpuInfo,
    pub gpus: Vec<GpuInfo>,
    /// Probes that were attempted but found nothing or failed, with the reason.
    pub notes: Vec<String>,
}

/// Which accelerator to use; `Auto` picks the first usable GPU backend (Metal or CUDA before
/// Vulkan), else the CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DevicePref {
    Auto,
    Cpu,
    Gpu(GpuKind),
}

impl DevicePref {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "auto" => DevicePref::Auto,
            "cpu" => DevicePref::Cpu,
            "cuda" => DevicePref::Gpu(GpuKind::Cuda),
            "metal" => DevicePref::Gpu(GpuKind::Metal),
            "vulkan" => DevicePref::Gpu(GpuKind::Vulkan),
            _ => return None,
        })
    }
}

pub fn cpu_features() -> Vec<&'static str> {
    #[allow(unused_mut)] // only the aarch64 and x86 detection below push features
    let mut f = Vec::new();
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::is_aarch64_feature_detected as has;
        f.push("neon");
        if has!("dotprod") {
            f.push("dotprod");
        }
        if has!("i8mm") {
            f.push("i8mm");
        }
        if has!("bf16") {
            f.push("bf16");
        }
        if has!("fp16") {
            f.push("fp16");
        }
        if has!("sve") {
            f.push("sve");
        }
        if has!("sve2") {
            f.push("sve2");
        }
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        use std::arch::is_x86_feature_detected as has;
        if has!("sse4.2") {
            f.push("sse4.2");
        }
        if has!("avx") {
            f.push("avx");
        }
        if has!("avx2") {
            f.push("avx2");
        }
        if has!("fma") {
            f.push("fma");
        }
        if has!("f16c") {
            f.push("f16c");
        }
        if has!("avx512f") {
            f.push("avx512f");
        }
        if has!("avx512bw") {
            f.push("avx512bw");
        }
        if has!("avx512vnni") {
            f.push("avx512vnni");
        }
        if has!("avxvnni") {
            f.push("avxvnni");
        }
        if has!("avx512bf16") {
            f.push("avx512bf16");
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        if cfg!(target_feature = "simd128") {
            f.push("simd128");
        }
        if cfg!(target_feature = "atomics") {
            f.push("atomics");
        }
    }
    f
}

/// Memory oxinfer always leaves to the rest of the system: 20% of the physical memory, at most
/// 2 GB. Loading decisions keep [`available_memory`] above it (see [`memory_headroom`]).
pub fn memory_reserve() -> u64 {
    reserve_for(total_memory())
}

fn reserve_for(total: Option<u64>) -> u64 {
    total.map_or(2 << 30, |t| (t / 5).min(2 << 30))
}

// Linux can still count CUDA's locked, file-backed experts as reclaimable.
// Ask the installed backend even during a host-only pass. The mappings live
// until the model releases them. Do not initialize a backend just to ask.
fn installed_locks() -> u64 {
    if cfg!(any(target_os = "linux", target_os = "fullrust")) {
        crate::gpu::installed().map_or(0, |b| b.locked_inplace())
    } else {
        0
    }
}

#[cfg(any(target_os = "linux", target_os = "fullrust", test))]
fn meminfo_bytes(s: &str, field: &str) -> Option<u64> {
    s.lines()
        .find(|l| l.starts_with(field))?
        .split_whitespace()
        .nth(1)?
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}

/// Memory the system could give a process now without swapping. On Linux this
/// is `MemAvailable` less device locks still counted as reclaimable. On iOS
/// this is the app's remaining budget, elsewhere the physical memory.
pub fn available_memory() -> Option<u64> {
    #[cfg(any(target_os = "linux", target_os = "fullrust"))]
    {
        let held = installed_locks();
        return available_from_meminfo(&std::fs::read_to_string("/proc/meminfo").ok()?, held);
    }
    #[allow(unreachable_code)]
    process_available_memory().or_else(total_memory)
}

/// Some Linux file mappings remain in the reclaimable cache counters
/// after mlock2. On GB10, Nano held 44.6 GiB in `smaps`'s Locked
/// entries while all of Unevictable was 212 MiB. Deduct only the
/// difference that cannot already be in the unevictable count.
#[cfg(any(target_os = "linux", target_os = "fullrust", test))]
fn available_from_meminfo(s: &str, held: u64) -> Option<u64> {
    let available = meminfo_bytes(s, "MemAvailable:")?;
    if held == 0 {
        return Some(available);
    }
    let missing = meminfo_bytes(s, "Unevictable:").map_or(0, |accounted| held.saturating_sub(accounted));
    Some(available.saturating_sub(missing))
}

#[test]
fn available_memory_accounts_for_only_missing_locks() {
    let gb10 = "MemAvailable: 114883864 kB\nMlocked: 208920 kB\nUnevictable: 217020 kB\n";
    let held = 46_792_716u64 * 1024;
    assert_eq!(available_from_meminfo(gb10, 0), Some(114_883_864 * 1024));
    assert_eq!(
        available_from_meminfo(gb10, held),
        Some((114_883_864 - 46_792_716 + 217_020) * 1024)
    );
    // The OS already excluded this process's locks and 1 MiB more.
    let accounted = "MemAvailable: 8192 kB\nUnevictable: 46793740 kB\n";
    assert_eq!(available_from_meminfo(accounted, held), Some(8192 * 1024));
    assert_eq!(available_from_meminfo("MemAvailable: 8 kB\nUnevictable: 1 kB", held), Some(0));
    assert_eq!(available_from_meminfo("MemAvailable: 8 kB", held), Some(8 * 1024));
    assert_eq!(available_from_meminfo("Unevictable: 8 kB", held), None);
}

/// What a load may still take for itself: [`available_memory`] minus [`memory_reserve`]. None
/// when the platform reports neither.
pub fn memory_headroom() -> Option<u64> {
    memory_headroom_after_locks(installed_locks())
}

/// Remaining room accounting for `held` bytes of locked mappings. The CUDA
/// lock path already owns the lock table and must pass its count directly.
pub(crate) fn memory_headroom_after_locks(_held: u64) -> Option<u64> {
    #[cfg(any(target_os = "linux", target_os = "fullrust"))]
    {
        // One snapshot per allocation, including the total for the reserve.
        let s = std::fs::read_to_string("/proc/meminfo").ok()?;
        return headroom_from_meminfo(&s, _held, emulated_memory());
    }
    #[allow(unreachable_code)]
    available_memory().map(|a| a.saturating_sub(memory_reserve()))
}

#[cfg(any(target_os = "linux", target_os = "fullrust", test))]
fn headroom_from_meminfo(s: &str, held: u64, emulated: Option<u64>) -> Option<u64> {
    let reserve = reserve_for(emulated.or_else(|| meminfo_bytes(s, "MemTotal:")));
    Some(available_from_meminfo(s, held)?.saturating_sub(reserve))
}

#[test]
fn allocation_headroom_counts_each_locked_page_once() {
    // Two GiB of in-place experts on a Spark. Only part of the lock
    // appeared in Unevictable, even after every page had been touched.
    let gb10 = "MemTotal: 127600588 kB\nMemAvailable: 121778120 kB\nUnevictable: 1234224 kB\n";
    assert_eq!(headroom_from_meminfo(gb10, 2 << 30, None), Some(118_818_040 * 1024));
    assert_eq!(headroom_from_meminfo(gb10, 0, None), Some(119_680_968 * 1024));
    // All of a 1 GiB lock already counted on x86-64. A small emulated
    // machine keeps its own reserve even though the kernel reports 128 GiB.
    let whole = "MemTotal: 134217728 kB\nMemAvailable: 50720884 kB\nUnevictable: 1075340 kB\n";
    assert_eq!(
        headroom_from_meminfo(whole, 1 << 30, Some(5 << 30)),
        Some(50_720_884 * 1024 - (1 << 30))
    );
    assert_eq!(headroom_from_meminfo("MemTotal: 4096 kB\nMemAvailable: 12 kB", 0, None), Some(0));
    assert_eq!(headroom_from_meminfo("MemTotal: 4096 kB", 0, None), None);
}

/// Whether `bytes` more of process memory leaves the system its reserve.
pub fn fits_in_memory(bytes: u64) -> bool {
    memory_headroom().is_none_or(|h| bytes <= h)
}

/// Memory the system has free now, counting what it can reclaim without swapping, where the
/// platform tells. On Linux this is [`available_memory`], on Apple systems `kern.memorystatus_level` (the
/// percentage of memory free) of [`total_memory`]. None elsewhere. Unlike [`available_memory`]
/// it does not fall back to the physical memory.
pub fn free_memory() -> Option<u64> {
    #[cfg(any(target_os = "linux", target_os = "fullrust"))]
    return available_memory();
    #[cfg(target_os = "android")]
    {
        let s = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
        let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
        return Some(kb * 1024);
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                old: *mut std::ffi::c_void,
                oldlen: *mut usize,
                new: *const std::ffi::c_void,
                newlen: usize,
            ) -> std::ffi::c_int;
        }
        let mut v = 0i32;
        let mut len = std::mem::size_of::<i32>();
        // SAFETY: `v` holds `len` bytes; nothing is written to the kernel.
        let rc = unsafe {
            sysctlbyname(
                c"kern.memorystatus_level".as_ptr(),
                (&raw mut v).cast(),
                &mut len,
                std::ptr::null(),
                0,
            )
        };
        if rc != 0 || len != 4 || !(0..=100).contains(&v) {
            return None;
        }
        return Some(total_memory()? / 100 * v as u64);
    }
    #[allow(unreachable_code)]
    None
}

/// The system's memory pressure where it reports one (Apple systems,
/// `kern.memorystatus_vm_pressure_level`): 1 normal, 2 warning (the system is compressing and
/// about to swap), 4 critical. None elsewhere. `OXINFER_EMULATE_MEM_PRESSURE=N` answers N: what
/// a load or a pass does about it, tried on a machine that has memory.
pub fn memory_pressure() -> Option<u32> {
    if let Some(v) = std::env::var("OXINFER_EMULATE_MEM_PRESSURE")
        .ok()
        .and_then(|v| v.trim().parse().ok())
    {
        return Some(v);
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                old: *mut std::ffi::c_void,
                oldlen: *mut usize,
                new: *const std::ffi::c_void,
                newlen: usize,
            ) -> std::ffi::c_int;
        }
        let mut v = 0i32;
        let mut len = std::mem::size_of::<i32>();
        // SAFETY: `v` holds `len` bytes; nothing is written to the kernel.
        let rc = unsafe {
            sysctlbyname(
                c"kern.memorystatus_vm_pressure_level".as_ptr(),
                (&raw mut v).cast(),
                &mut len,
                std::ptr::null(),
                0,
            )
        };
        return (rc == 0 && len == 4 && v > 0).then_some(v as u32);
    }
    #[allow(unreachable_code)]
    None
}

/// Physical memory in bytes, when the platform reports it. `OXINFER_EMULATE_MEM_GB=N` (read
/// once) answers N GiB instead: the loading decisions of a smaller machine tried on a larger one
/// (which weights are wrapped per pass, streamed, copied: see docs/platforms.md).
pub fn total_memory() -> Option<u64> {
    emulated_memory().or_else(physical_memory)
}

fn emulated_memory() -> Option<u64> {
    static EMULATED: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *EMULATED.get_or_init(|| {
        let gb = std::env::var("OXINFER_EMULATE_MEM_GB").ok()?.parse::<f64>().ok()?;
        (gb > 0.0).then_some((gb * (1u64 << 30) as f64) as u64)
    })
}

pub fn physical_memory() -> Option<u64> {
    #[cfg(any(target_os = "linux", target_os = "fullrust"))]
    {
        let s = std::fs::read_to_string("/proc/meminfo").ok()?;
        return meminfo_bytes(&s, "MemTotal:");
    }
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "gpu"))]
    {
        // sysctlbyname("hw.memsize") from the already-loaded libSystem.
        let lib = dlsym::Library::this().ok()?;
        type F = unsafe extern "C" fn(
            *const std::ffi::c_char,
            *mut std::ffi::c_void,
            *mut usize,
            *mut std::ffi::c_void,
            usize,
        ) -> std::ffi::c_int;
        let f = unsafe { lib.get::<F>(c"sysctlbyname") }.ok()?;
        let mut v: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let rc = unsafe {
            f.call((
                c"hw.memsize".as_ptr(),
                &mut v as *mut u64 as *mut _,
                &mut len,
                std::ptr::null_mut(),
                0,
            ))
        };
        return if rc == 0 { Some(v) } else { None };
    }
    #[allow(unreachable_code)]
    None
}

/// Bytes an unprivileged process may still write on the file system holding `path` (its nearest
/// existing ancestor), when the platform says: `statvfs` on Linux and Apple systems.
pub fn free_disk(path: &std::path::Path) -> Option<u64> {
    disk_space(path).map(|(free, _)| free)
}

/// `(free, total)` bytes of the file system holding `path` (its nearest existing ancestor):
/// what an unprivileged process may still write, and the size of the file system. `statvfs` on
/// Linux and Apple systems; None elsewhere.
pub fn disk_space(path: &std::path::Path) -> Option<(u64, u64)> {
    #[cfg(any(target_os = "linux", target_os = "android", target_os = "macos", target_os = "ios"))]
    {
        use std::os::unix::ffi::OsStrExt;
        unsafe extern "C" {
            fn statvfs(path: *const std::ffi::c_char, buf: *mut u64) -> std::ffi::c_int;
        }
        let dir = path.ancestors().find(|p| p.exists())?;
        let c = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
        // Larger than `struct statvfs` on every supported target, and 8-byte aligned.
        let mut buf = [0u64; 32];
        if unsafe { statvfs(c.as_ptr(), buf.as_mut_ptr()) } != 0 {
            return None;
        }
        // f_bsize, f_frsize, f_blocks, f_bfree, f_bavail: all 64-bit on 64-bit Linux; on Apple
        // systems the two sizes are 64-bit and the block counts 32-bit. Counts are in f_frsize
        // units.
        #[cfg(all(any(target_os = "linux", target_os = "android"), target_pointer_width = "64"))]
        return Some((buf[1].checked_mul(buf[4])?, buf[1].checked_mul(buf[2])?));
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        return Some((buf[1].checked_mul(buf[3] & 0xffff_ffff)?, buf[1].checked_mul(buf[2] & 0xffff_ffff)?));
        #[allow(unreachable_code)]
        None
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos", target_os = "ios")))]
    {
        let _ = path;
        None
    }
}

/// Memory this process may still allocate before the OS ends it, when the platform says: iOS's
/// `os_proc_available_memory` (the app's jetsam limit minus its footprint; raised by the
/// `com.apple.developer.kernel.increased-memory-limit` entitlement). Clean file pages (mapped
/// weights in the page cache) do not count against it.
pub fn process_available_memory() -> Option<u64> {
    #[cfg(all(target_os = "ios", feature = "gpu"))]
    {
        let lib = dlsym::Library::this().ok()?;
        type F = unsafe extern "C" fn() -> usize;
        let f = unsafe { lib.get::<F>(c"os_proc_available_memory") }.ok()?;
        let v = unsafe { f.call(()) } as u64;
        return (v > 0).then_some(v);
    }
    #[allow(unreachable_code)]
    None
}

/// [`detect`], once per process: the devices do not change, and probing them again costs a
/// driver's start.
pub fn detected() -> &'static Platform {
    static PLATFORM: std::sync::OnceLock<Platform> = std::sync::OnceLock::new();
    PLATFORM.get_or_init(detect)
}

pub fn detect() -> Platform {
    let cpu = CpuInfo {
        arch: std::env::consts::ARCH,
        // fullrust (the static release binary) is Linux underneath.
        os: if cfg!(target_os = "fullrust") {
            "linux"
        } else {
            std::env::consts::OS
        },
        features: cpu_features(),
        cores: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        memory_bytes: total_memory(),
    };
    #[allow(unused_mut)]
    let mut gpus = Vec::new();
    #[cfg(feature = "gpu")]
    let notes = {
        let mut n = Vec::new();
        gpu::probe_all(&mut gpus, &mut n);
        n
    };
    #[cfg(not(feature = "gpu"))]
    let notes = vec!["gpu feature disabled at build time".to_string()];
    Platform { cpu, gpus, notes }
}

impl Platform {
    pub fn summary(&self) -> String {
        let mut s = format!("{} {}, {} cores", self.cpu.arch, self.cpu.os, self.cpu.cores);
        if !self.cpu.features.is_empty() {
            let _ = write!(s, ", {}", self.cpu.features.join("+"));
        }
        if let Some(m) = self.cpu.memory_bytes {
            let _ = write!(s, ", {:.0} GB RAM", m as f64 / 1e9);
        }
        for g in &self.gpus {
            let _ = write!(s, "; {} #{} {}", g.kind.as_str(), g.index, g.name);
            if let Some(m) = g.memory_bytes {
                let _ = write!(s, " ({:.0} GB{})", m as f64 / 1e9, if g.unified_memory { ", unified" } else { "" });
            }
        }
        s
    }

    pub fn report(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "CPU: {} on {}, {} logical cores", self.cpu.arch, self.cpu.os, self.cpu.cores);
        let _ = writeln!(
            s,
            "  features: {}",
            if self.cpu.features.is_empty() {
                "(baseline)".to_string()
            } else {
                self.cpu.features.join(" ")
            }
        );
        #[cfg(target_arch = "x86_64")]
        let _ = writeln!(
            s,
            "  kernels: {} (OXINFER_SIMD=scalar selects the fallbacks)",
            crate::kernels::simd::level_name()
        );
        #[cfg(all(target_arch = "aarch64", any(target_os = "linux", target_os = "fullrust")))]
        let _ = writeln!(s, "  kernels: {}", crate::kernels::kernels_summary());
        if let Some(m) = self.cpu.memory_bytes {
            let _ = writeln!(s, "  memory: {:.1} GB", m as f64 / 1e9);
        }
        if self.gpus.is_empty() {
            let _ = writeln!(s, "GPU: none usable");
        }
        for g in &self.gpus {
            let _ = writeln!(s, "GPU ({} #{}): {}", g.kind.as_str(), g.index, g.name);
            if let Some(m) = g.memory_bytes {
                let _ = writeln!(
                    s,
                    "  memory: {:.1} GB{}",
                    m as f64 / 1e9,
                    if g.unified_memory { " (unified with CPU)" } else { "" }
                );
            }
            if !g.driver.is_empty() {
                let _ = writeln!(s, "  driver: {}", g.driver);
            }
        }
        for n in &self.notes {
            let _ = writeln!(s, "  note: {n}");
        }
        s
    }

    /// The devices `auto` tries, in order: the first of each backend (Metal or CUDA before
    /// Vulkan), without Vulkan's software rasterizers (slower than the CPU kernels).
    pub fn auto_order(&self) -> impl Iterator<Item = &GpuInfo> {
        self.gpus.iter().enumerate().filter_map(|(i, g)| {
            let first = !self.gpus[..i].iter().any(|x| x.kind == g.kind);
            (first && !g.is_software()).then_some(g)
        })
    }

    /// Resolves a preference to a concrete GPU, if any.
    pub fn pick(&self, pref: DevicePref) -> Option<&GpuInfo> {
        match pref {
            DevicePref::Cpu => None,
            DevicePref::Auto => self.auto_order().next(),
            DevicePref::Gpu(k) => self.gpus.iter().find(|g| g.kind == k),
        }
    }
}

#[cfg(feature = "gpu")]
pub mod gpu {
    use super::{GpuInfo, GpuKind};
    use std::ffi::{CStr, c_char, c_int, c_void};

    pub fn probe_all(gpus: &mut Vec<GpuInfo>, notes: &mut Vec<String>) {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        match metal::probe() {
            Ok(Some(g)) => gpus.push(g),
            Ok(None) => notes.push("metal: no device".into()),
            Err(e) => notes.push(format!("metal: {e}")),
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))]
        match cuda::probe() {
            Ok(v) if !v.is_empty() => gpus.extend(v),
            Ok(_) => notes.push("cuda: no device".into()),
            Err(e) => notes.push(format!("cuda: {e}")),
        }
        #[cfg(not(target_arch = "wasm32"))]
        match vulkan::probe() {
            // After the vendor backends (which `auto` prefers), and listed even when the same
            // physical GPU is already there through CUDA or Metal: `--device vulkan` picks them.
            Ok(v) if !v.is_empty() => gpus.extend(v),
            Ok(_) => notes.push("vulkan: no device".into()),
            Err(e) => notes.push(format!("vulkan: {e}")),
        }
        let _ = (&gpus, &notes);
    }

    #[allow(dead_code)]
    fn cstr(p: *const c_char) -> String {
        if p.is_null() {
            return String::new();
        }
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }

    /// CUDA driver API via libcuda / nvcuda.dll.
    #[cfg(not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))]
    pub mod cuda {
        use super::*;
        dlsym::library! {
            pub struct Cuda {
                unsafe extern "C" {
                    pub fn cuInit(flags: u32) -> c_int;
                    pub fn cuDriverGetVersion(v: *mut c_int) -> c_int;
                    pub fn cuDeviceGetCount(n: *mut c_int) -> c_int;
                    pub fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: c_int) -> c_int;
                    pub fn cuDeviceTotalMem_v2(bytes: *mut usize, dev: c_int) -> c_int;
                    #[optional]
                    pub fn cuDeviceGetAttribute(v: *mut c_int, attr: c_int, dev: c_int) -> c_int;
                }
            }
        }
        pub const CANDIDATES: &[&str] = &["libcuda.so.1", "libcuda.so", "nvcuda.dll"];

        pub fn open() -> Result<Cuda, String> {
            use dlsym::Bindings;
            let mut last = String::new();
            for c in CANDIDATES {
                match unsafe { dlsym::Library::open(c) }
                    .map_err(|e| e.to_string())
                    .and_then(|l| Cuda::load(l).map_err(|e| e.to_string()))
                {
                    Ok(l) => return Ok(l),
                    Err(e) => last = e,
                }
            }
            let _ = &last;
            Err("libcuda not installed".to_string())
        }

        pub fn probe() -> Result<Vec<GpuInfo>, String> {
            let cu = open()?;
            let rc = unsafe { cu.cuInit(0) };
            if rc != 0 {
                return Err(format!("cuInit failed ({rc})"));
            }
            let mut ver = 0;
            unsafe { cu.cuDriverGetVersion(&mut ver) };
            let mut n = 0;
            unsafe { cu.cuDeviceGetCount(&mut n) };
            let mut out = Vec::new();
            for d in 0..n {
                let mut name = [0 as c_char; 256];
                unsafe { cu.cuDeviceGetName(name.as_mut_ptr(), 256, d) };
                let mut mem = 0usize;
                unsafe { cu.cuDeviceTotalMem_v2(&mut mem, d) };
                let mut cc = String::new();
                let (mut major, mut minor) = (0, 0);
                // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR / MINOR
                if unsafe { cu.cuDeviceGetAttribute(&mut major, 75, d) }.is_some() {
                    unsafe { cu.cuDeviceGetAttribute(&mut minor, 76, d) };
                    cc = format!(", compute capability {major}.{minor}");
                }
                // CU_DEVICE_ATTRIBUTE_INTEGRATED: the device shares the system's memory (Jetson,
                // DGX Spark), and its total is the system's.
                let mut integrated = 0;
                let unified = unsafe { cu.cuDeviceGetAttribute(&mut integrated, 18, d) } == Some(0) && integrated != 0;
                out.push(GpuInfo {
                    kind: GpuKind::Cuda,
                    index: d as usize,
                    name: cstr(name.as_ptr()),
                    memory_bytes: Some(mem as u64),
                    driver: format!("CUDA driver {}.{}{cc}", ver / 1000, (ver % 1000) / 10),
                    unified_memory: unified,
                });
            }
            Ok(out)
        }
    }

    /// Metal via the Objective-C runtime (no bindings, just `objc_msgSend`).
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub mod metal {
        use super::*;
        pub type Id = *mut c_void;
        pub type Sel = *mut c_void;

        pub struct Objc {
            pub metal: dlsym::Library,
            pub objc: dlsym::Library,
        }

        impl Objc {
            pub fn open() -> Result<Self, String> {
                let metal =
                    unsafe { dlsym::Library::open("/System/Library/Frameworks/Metal.framework/Metal") }.map_err(|e| e.to_string())?;
                let objc = unsafe { dlsym::Library::open("/usr/lib/libobjc.A.dylib") }.map_err(|e| e.to_string())?;
                Ok(Self { metal, objc })
            }
            pub fn sel(&self, name: &CStr) -> Sel {
                type F = unsafe extern "C" fn(*const c_char) -> Sel;
                let f = unsafe { self.objc.get::<F>(c"sel_registerName") }.expect("sel_registerName");
                unsafe { f.call((name.as_ptr(),)) }
            }
            /// `objc_msgSend` typed for the call at hand. The caller picks the signature.
            pub fn msg_send<T: dlsym::FnPtr>(&self) -> T {
                let s = unsafe { self.objc.get::<T>(c"objc_msgSend") }.expect("objc_msgSend");
                unsafe { s.into_inner() }
            }
            pub fn default_device(&self) -> Id {
                type F = unsafe extern "C" fn() -> Id;
                match unsafe { self.metal.get::<F>(c"MTLCreateSystemDefaultDevice") } {
                    Ok(f) => unsafe { f.call(()) },
                    Err(_) => std::ptr::null_mut(),
                }
            }
            /// Copies an `NSString` into a Rust string (empty for null).
            ///
            /// # Safety
            /// `s` must be null or a valid `NSString` object pointer.
            pub unsafe fn nsstring_to_string(&self, s: Id) -> String {
                if s.is_null() {
                    return String::new();
                }
                let f: unsafe extern "C" fn(Id, Sel) -> *const c_char = self.msg_send();
                cstr(unsafe { f(s, self.sel(c"UTF8String")) })
            }
        }

        pub fn probe() -> Result<Option<GpuInfo>, String> {
            let o = Objc::open()?;
            let dev = o.default_device();
            if dev.is_null() {
                return Ok(None);
            }
            let send_id: unsafe extern "C" fn(Id, Sel) -> Id = o.msg_send();
            let send_u64: unsafe extern "C" fn(Id, Sel) -> u64 = o.msg_send();
            let send_bool: unsafe extern "C" fn(Id, Sel) -> u8 = o.msg_send();
            // SAFETY: `name` returns an NSString owned by the device.
            let name = unsafe { o.nsstring_to_string(send_id(dev, o.sel(c"name"))) };
            let mem = unsafe { send_u64(dev, o.sel(c"recommendedMaxWorkingSetSize")) };
            let unified = unsafe { send_bool(dev, o.sel(c"hasUnifiedMemory")) } != 0;
            Ok(Some(GpuInfo {
                kind: GpuKind::Metal,
                index: 0,
                name,
                memory_bytes: if mem > 0 { Some(mem) } else { None },
                driver: "Metal".to_string(),
                unified_memory: unified,
            }))
        }
    }

    /// Vulkan loader: enumerate physical devices and their device-local memory.
    #[cfg(not(target_arch = "wasm32"))]
    pub mod vulkan {
        use super::*;
        dlsym::library! {
            pub struct Vk {
                unsafe extern "C" {
                    pub fn vkCreateInstance(info: *const c_void, alloc: *const c_void, out: *mut *mut c_void) -> c_int;
                    pub fn vkDestroyInstance(inst: *mut c_void, alloc: *const c_void);
                    pub fn vkEnumeratePhysicalDevices(inst: *mut c_void, count: *mut u32, devs: *mut *mut c_void) -> c_int;
                    pub fn vkGetPhysicalDeviceProperties(dev: *mut c_void, props: *mut u8);
                    pub fn vkGetPhysicalDeviceMemoryProperties(dev: *mut c_void, props: *mut u8);
                }
            }
        }
        pub const CANDIDATES: &[&str] = &[
            "libvulkan.so.1",
            "libvulkan.so",
            "vulkan-1.dll",
            "libvulkan.1.dylib",
            "libvulkan.dylib",
            "libMoltenVK.dylib",
        ];

        /// Held while this process creates or destroys a Vulkan instance or device, one at a
        /// time. NVIDIA's driver (580.173 on a DGX Spark) can lock up when several threads do so
        /// at once: one of its own threads spins in its exit handler while `vkDestroyDevice`
        /// waits for it and every other call waits for the loader (2 of 9 runs of the test
        /// suite, whose Vulkan tests each open their own devices).
        pub fn lifecycle() -> std::sync::MutexGuard<'static, ()> {
            LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner())
        }
        static LIFECYCLE: std::sync::Mutex<()> = std::sync::Mutex::new(());

        /// Makes the process's exit wait (up to 10 s) for a Vulkan instance or device being
        /// created or destroyed on another thread ([`lifecycle`]), and start no other one.
        /// NVIDIA's driver registers exit handlers of its own when it loads (at the first
        /// instance) that tear down what such a call still uses: a probe on a background thread
        /// (the cluster's) still in `vkCreateInstance` or `vkDestroyInstance` when the process
        /// ended crashed or hung it (13 of 100 runs on an RTX 5080, driver 595.99). Exit
        /// handlers run last registered first: this one is registered once before the first
        /// instance (ahead of the libraries' own finalizers) and once after it (ahead of the
        /// driver's handlers too); the probe keeps that instance, so the driver stays loaded and
        /// registers no handler after it.
        #[cfg(unix)]
        fn exit_waits() {
            use std::sync::atomic::{AtomicBool, Ordering};
            unsafe extern "C" {
                fn atexit(f: extern "C" fn()) -> c_int;
            }
            extern "C" fn wait() {
                static DONE: AtomicBool = AtomicBool::new(false);
                if DONE.swap(true, Ordering::SeqCst) {
                    return;
                }
                let t0 = std::time::Instant::now();
                while t0.elapsed() < std::time::Duration::from_secs(10) {
                    match LIFECYCLE.try_lock() {
                        Ok(g) => return std::mem::forget(g),
                        Err(std::sync::TryLockError::Poisoned(e)) => return std::mem::forget(e.into_inner()),
                        Err(std::sync::TryLockError::WouldBlock) => std::thread::sleep(std::time::Duration::from_millis(1)),
                    }
                }
            }
            unsafe { atexit(wait) };
        }
        #[cfg(not(unix))]
        fn exit_waits() {}

        #[repr(C)]
        struct InstanceCreateInfo {
            s_type: u32,
            p_next: *const c_void,
            flags: u32,
            app_info: *const c_void,
            layer_count: u32,
            layers: *const *const c_char,
            ext_count: u32,
            exts: *const *const c_char,
        }

        pub fn probe() -> Result<Vec<GpuInfo>, String> {
            // Once per process: the devices do not change while it runs, and an instance made
            // here stays (see `exit_waits`).
            static FOUND: std::sync::OnceLock<Result<Vec<GpuInfo>, String>> = std::sync::OnceLock::new();
            let mut out = FOUND.get_or_init(enumerate).clone()?;
            // The order `--device vulkan` and `auto` take them in: `OXINFER_VULKAN_DEVICE=N` (the
            // index listed by `--devices`) first when set, then discrete devices, integrated,
            // virtual, others and software rasterizers; the larger memory first within a type.
            let forced: Option<usize> = std::env::var("OXINFER_VULKAN_DEVICE").ok().and_then(|v| v.parse().ok());
            let rank = |g: &GpuInfo| {
                let ty = ["(discrete)", "(integrated)", "(virtual)", "(other)", "(cpu)"]
                    .iter()
                    .position(|t| g.driver.ends_with(t))
                    .unwrap_or(3);
                (Some(g.index) != forced, ty, std::cmp::Reverse(g.memory_bytes.unwrap_or(0)))
            };
            out.sort_by_key(rank);
            Ok(out)
        }

        /// What the probe reads of one physical device.
        #[derive(Debug)]
        struct Dev {
            api: u32,
            dev_type: u32,
            local: u64,
            name: String,
        }

        impl Dev {
            fn info(&self, index: usize) -> GpuInfo {
                let kind_s = match self.dev_type {
                    1 => "integrated",
                    2 => "discrete",
                    3 => "virtual",
                    4 => "cpu",
                    _ => "other",
                };
                let api = self.api;
                GpuInfo {
                    kind: GpuKind::Vulkan,
                    index,
                    name: self.name.clone(),
                    memory_bytes: if self.local > 0 { Some(self.local) } else { None },
                    driver: format!("Vulkan {}.{}.{} ({kind_s})", api >> 22, (api >> 12) & 0x3ff, api & 0xfff),
                    unified_memory: self.dev_type == 1,
                }
            }
        }

        fn enumerate() -> Result<Vec<GpuInfo>, String> {
            #[cfg(target_os = "linux")]
            if let Some(found) = apart::enumerate() {
                return found.map(|devs| devs.iter().enumerate().map(|(i, d)| d.info(i)).collect());
            }
            enumerate_here()
        }

        fn open() -> Result<Vk, String> {
            use dlsym::Bindings;
            for c in CANDIDATES {
                if let Ok(l) = unsafe { dlsym::Library::open(c) }
                    .map_err(|e| e.to_string())
                    .and_then(|l| Vk::load(l).map_err(|e| e.to_string()))
                {
                    return Ok(l);
                }
            }
            Err("libvulkan not installed".to_string())
        }

        /// An instance of the loader, which loads the drivers (at the process's first).
        fn create(vk: &Vk) -> Result<*mut c_void, String> {
            let info = InstanceCreateInfo {
                s_type: 1, // VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
                p_next: std::ptr::null(),
                flags: 0,
                app_info: std::ptr::null(),
                layer_count: 0,
                layers: std::ptr::null(),
                ext_count: 0,
                exts: std::ptr::null(),
            };
            let mut inst: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { vk.vkCreateInstance(&info as *const _ as *const c_void, std::ptr::null(), &mut inst) };
            if rc != 0 || inst.is_null() {
                return Err(format!("vkCreateInstance failed ({rc})"));
            }
            Ok(inst)
        }

        fn devices(vk: &Vk, inst: *mut c_void) -> Vec<Dev> {
            let mut count = 0u32;
            unsafe { vk.vkEnumeratePhysicalDevices(inst, &mut count, std::ptr::null_mut()) };
            let mut devs = vec![std::ptr::null_mut::<c_void>(); count as usize];
            unsafe { vk.vkEnumeratePhysicalDevices(inst, &mut count, devs.as_mut_ptr()) };
            let mut out = Vec::new();
            for &d in devs.iter().take(count as usize) {
                // VkPhysicalDeviceProperties: apiVersion u32 @0, driverVersion @4, vendorID @8,
                // deviceID @12, deviceType @16, deviceName[256] @20, ... (we over-allocate).
                let mut props = vec![0u8; 2048];
                unsafe { vk.vkGetPhysicalDeviceProperties(d, props.as_mut_ptr()) };
                let api = u32::from_ne_bytes(props[0..4].try_into().unwrap());
                let dev_type = u32::from_ne_bytes(props[16..20].try_into().unwrap());
                let name = cstr(props[20..].as_ptr() as *const c_char);
                // VkPhysicalDeviceMemoryProperties: memoryTypeCount u32 @0, memoryTypes[32] (8 B each) @4,
                // memoryHeapCount u32 @260, memoryHeaps[16] (size u64, flags u32, pad) @264.
                let mut mp = vec![0u8; 1024];
                unsafe { vk.vkGetPhysicalDeviceMemoryProperties(d, mp.as_mut_ptr()) };
                let heaps = u32::from_ne_bytes(mp[260..264].try_into().unwrap()) as usize;
                let mut local = 0u64;
                for h in 0..heaps.min(16) {
                    let o = 264 + h * 16;
                    let size = u64::from_ne_bytes(mp[o..o + 8].try_into().unwrap());
                    let flags = u32::from_ne_bytes(mp[o + 8..o + 12].try_into().unwrap());
                    if flags & 1 != 0 {
                        local += size;
                    }
                }
                out.push(Dev {
                    api,
                    dev_type,
                    local,
                    name,
                });
            }
            out
        }

        /// The probe in this process: where the devices cannot be listed in a child (not Linux,
        /// no fork, or this process already has libvulkan loaded).
        fn enumerate_here() -> Result<Vec<GpuInfo>, String> {
            let vk = open()?;
            let _one = lifecycle();
            exit_waits();
            let inst = create(&vk);
            exit_waits();
            let out = devices(&vk, inst?);
            // The instance and the loader stay for the rest of the process: destroying it would
            // unload the driver, whose next load (a backend's instance) registers exit handlers
            // after `exit_waits`'s.
            std::mem::forget(vk);
            Ok(out.iter().enumerate().map(|(i, d)| d.info(i)).collect())
        }

        /// The devices listed by a child process, so that this one does not load the drivers to
        /// probe. The first instance of a process loads them, and their libraries' constructors
        /// (NVIDIA 595.99: libnvidia-gpucomp, -glvkspirv, -glcore and -glsi) register some 2,900
        /// destructors with `__cxa_atexit` as they run. A process that ends while a background
        /// thread (the cluster's) is in there runs those destructors while the constructors still
        /// run, and no exit handler can be put ahead of them: [`exit_waits`] does not cover it (3
        /// SIGSEGV in 300 runs on an RTX 5080, all in the driver's constructors on the probing
        /// thread). A child that exits with `_exit` runs no handler, and is killed if it hangs.
        #[cfg(target_os = "linux")]
        mod apart {
            use super::*;
            use std::fmt::Write as _;
            use std::time::{Duration, Instant};

            unsafe extern "C" {
                fn fork() -> c_int;
                fn pipe2(fds: *mut c_int, flags: c_int) -> c_int;
                fn read(fd: c_int, buf: *mut c_void, n: usize) -> isize;
                fn write(fd: c_int, buf: *const c_void, n: usize) -> isize;
                fn close(fd: c_int) -> c_int;
                fn poll(fds: *mut PollFd, n: std::ffi::c_ulong, timeout_ms: c_int) -> c_int;
                fn kill(pid: c_int, sig: c_int) -> c_int;
                fn waitpid(pid: c_int, status: *mut c_int, options: c_int) -> c_int;
                fn _exit(code: c_int) -> !;
            }
            #[repr(C)]
            struct PollFd {
                fd: c_int,
                events: i16,
                revents: i16,
            }
            const O_CLOEXEC: c_int = 0o2000000;
            const POLLIN: i16 = 1;
            const SIGKILL: c_int = 9;
            const EINTR: i32 = 4;
            /// A driver load takes 60-70 ms on an RTX 5080; a child past this is hung.
            const LIMIT: Duration = Duration::from_secs(30);

            /// `None` when the probe has to run in this process instead: libvulkan is already
            /// loaded here (the drivers' state would be the parent's copy in the child, and
            /// their first load is past anyway), or there is no pipe or child to be had.
            pub(super) fn enumerate() -> Option<Result<Vec<Dev>, String>> {
                // A backend creates and destroys its instances holding `lifecycle`: none is
                // halfway through one while the child is made.
                let _one = lifecycle();
                let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
                if maps.contains("libvulkan") {
                    return None;
                }
                let mut fds = [0 as c_int; 2];
                if unsafe { pipe2(fds.as_mut_ptr(), O_CLOEXEC) } != 0 {
                    return None;
                }
                let pid = unsafe { fork() };
                if pid < 0 {
                    unsafe {
                        close(fds[0]);
                        close(fds[1]);
                    }
                    return None;
                }
                if pid == 0 {
                    child(fds[1]);
                }
                unsafe { close(fds[1]) };
                let got = collect(fds[0]);
                unsafe { close(fds[0]) };
                let mut status = 0;
                if got.is_none() {
                    unsafe { kill(pid, SIGKILL) };
                }
                while unsafe { waitpid(pid, &mut status, 0) } < 0 && errno() == EINTR {}
                let Some(text) = got else {
                    return Some(Err(format!("the device listing hung (killed after {} s)", LIMIT.as_secs())));
                };
                Some(decode(&text))
            }

            /// In the child: lists the devices, writes them to `fd`, and leaves with `_exit`.
            /// No lock is taken (the parent's are copies here, possibly held).
            fn child(fd: c_int) -> ! {
                let text = match std::panic::catch_unwind(|| {
                    let vk = open()?;
                    let inst = create(&vk)?;
                    Ok::<_, String>(devices(&vk, inst))
                }) {
                    Ok(Ok(devs)) => encode(&devs),
                    Ok(Err(e)) => format!("err\t{}\n", one_line(&e)),
                    Err(_) => "err\tthe device listing panicked\n".to_string(),
                };
                let mut b = text.as_bytes();
                while !b.is_empty() {
                    let n = unsafe { write(fd, b.as_ptr() as *const c_void, b.len()) };
                    if n > 0 {
                        b = &b[n as usize..];
                    } else if n < 0 && errno() == EINTR {
                        continue;
                    } else {
                        break;
                    }
                }
                unsafe { _exit(0) }
            }

            /// Everything the child writes until it closes the pipe, or `None` past [`LIMIT`].
            fn collect(fd: c_int) -> Option<String> {
                let t0 = Instant::now();
                let mut out = Vec::new();
                let mut buf = [0u8; 4096];
                loop {
                    let left = LIMIT.checked_sub(t0.elapsed())?;
                    let mut p = PollFd {
                        fd,
                        events: POLLIN,
                        revents: 0,
                    };
                    let r = unsafe { poll(&mut p, 1, left.as_millis().clamp(1, i32::MAX as u128) as c_int) };
                    if r < 0 && errno() == EINTR {
                        continue;
                    }
                    if r < 0 {
                        return None;
                    }
                    if r == 0 {
                        continue;
                    }
                    let n = unsafe { read(fd, buf.as_mut_ptr() as *mut c_void, buf.len()) };
                    match n {
                        0 => return Some(String::from_utf8_lossy(&out).into_owned()),
                        n if n > 0 => out.extend_from_slice(&buf[..n as usize]),
                        _ if errno() == EINTR => {}
                        _ => return None,
                    }
                }
            }

            fn errno() -> i32 {
                std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
            }

            fn one_line(s: &str) -> String {
                s.replace(['\t', '\n', '\r'], " ")
            }

            /// `ok` and then a line per device: API version, type, device-local bytes, name.
            fn encode(devs: &[Dev]) -> String {
                let mut s = String::from("ok\n");
                for d in devs {
                    let _ = writeln!(s, "{}\t{}\t{}\t{}", d.api, d.dev_type, d.local, one_line(&d.name));
                }
                s
            }

            fn decode(text: &str) -> Result<Vec<Dev>, String> {
                let mut lines = text.lines();
                match lines.next() {
                    Some("ok") => {}
                    Some(l) if l.starts_with("err\t") => return Err(l[4..].to_string()),
                    _ => return Err("the device listing ended early".to_string()),
                }
                lines
                    .map(|l| {
                        let f: Vec<&str> = l.splitn(4, '\t').collect();
                        let bad = || format!("bad device line {l:?}");
                        if f.len() != 4 {
                            return Err(bad());
                        }
                        Ok(Dev {
                            api: f[0].parse().map_err(|_| bad())?,
                            dev_type: f[1].parse().map_err(|_| bad())?,
                            local: f[2].parse().map_err(|_| bad())?,
                            name: f[3].to_string(),
                        })
                    })
                    .collect()
            }

            #[cfg(test)]
            mod tests {
                use super::*;

                #[test]
                fn listing_round_trips() {
                    let devs = vec![
                        Dev {
                            api: (1 << 22) | (4 << 12) | 329,
                            dev_type: 2,
                            local: 17_094_475_776,
                            name: "NVIDIA GeForce RTX 5080".into(),
                        },
                        Dev {
                            api: 1 << 22,
                            dev_type: 4,
                            local: 0,
                            name: "llvmpipe\t(LLVM)".into(),
                        },
                    ];
                    let back = decode(&encode(&devs)).unwrap();
                    assert_eq!(back.len(), 2);
                    assert_eq!(back[0].info(0).driver, "Vulkan 1.4.329 (discrete)");
                    assert_eq!(back[0].info(0).memory_bytes, Some(17_094_475_776));
                    assert_eq!(back[1].name, "llvmpipe (LLVM)");
                    assert!(back[1].info(1).is_software());
                    assert_eq!(
                        decode("err\tvkCreateInstance failed (-9)\n").unwrap_err(),
                        "vkCreateInstance failed (-9)"
                    );
                    assert!(decode("").is_err());
                    assert!(decode("ok\n1\t2\n").is_err());
                }
            }
        }
    }
}
