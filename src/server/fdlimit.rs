//! The process's open descriptors: how many it may have, how many it has.
//!
//! A server holds one per connection (a client's, a cluster link's, a forwarded request's) and
//! per mapped file, and the usual soft limit of a shell is 1024. [`raise`] lifts the soft limit
//! to the hard one when the server starts, which needs no privilege, so that nobody has to run
//! `ulimit -n` first.
//!
//! - Linux, macOS and the other Unix systems: `getrlimit` / `setrlimit` through the `libc`
//!   crate.
//! - The static Linux build (`target_os = "fullrust"`, no libc): the `prlimit64` system call.
//! - Windows: nothing to do, sockets are handles and are not limited per process this way.
//! - WebAssembly: no listener, nothing to do.

/// `(soft, hard)` limit of open descriptors (None where there is no such limit, or it cannot be
/// read). An unlimited value is `u64::MAX`.
pub fn limits() -> Option<(u64, u64)> {
    sys::get()
}

/// The descriptors this process has open (Linux: the entries of `/proc/self/fd`; None elsewhere).
pub fn open_files() -> Option<u64> {
    #[cfg(any(target_os = "linux", target_os = "android", target_os = "fullrust"))]
    {
        // (The listing itself holds one while it is read.)
        let n = std::fs::read_dir("/proc/self/fd").ok()?.count() as u64;
        Some(n.saturating_sub(1))
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", target_os = "fullrust")))]
    None
}

/// Lifts the soft limit of open descriptors to the hard limit (on macOS to what the kernel
/// takes of it). Returns the soft limit before and after; None where there is none to lift.
pub fn raise() -> Option<(u64, u64)> {
    let (soft, hard) = sys::get()?;
    if soft >= hard {
        return Some((soft, soft));
    }
    for want in sys::targets(hard) {
        if want > soft && sys::set(want, hard) {
            break;
        }
    }
    Some((soft, sys::get().map_or(soft, |l| l.0)))
}

/// Sets the soft limit, the hard one at most (for tests: a low one, to run out of descriptors).
#[doc(hidden)]
pub fn set_soft(soft: u64) -> bool {
    sys::get().is_some_and(|(_, hard)| sys::set(soft.min(hard), hard))
}

/// A soft limit under this is worth a line when it could not be lifted.
const LOW: u64 = 4096;

/// [`raise`], once per process, when a server starts. It says nothing, unless the limit stays
/// low.
pub(crate) fn raise_for_server() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if let Some((_, after)) = raise()
            && after < LOW
        {
            eprintln!(
                "[WARNING: this process may hold {after} open files and connections only, and the limit could not \
                 be raised (the hard limit: `ulimit -Hn`): a busy server may refuse connections]"
            );
        }
    });
}

/// Whether `e` says that no descriptor is left: for this process (`EMFILE`) or the whole system
/// (`ENFILE`); `WSAEMFILE` on Windows.
pub fn exhausted(e: &std::io::Error) -> bool {
    let codes: &[i32] = if cfg!(windows) { &[10024] } else { &[23, 24] };
    e.raw_os_error().is_some_and(|c| codes.contains(&c))
}

#[cfg(unix)]
mod sys {
    // (`rlim_t` is not `u64` on every Unix.)
    #[allow(clippy::unnecessary_cast)]
    const fn wide(v: libc::rlim_t) -> u64 {
        if v == libc::RLIM_INFINITY { u64::MAX } else { v as u64 }
    }

    pub fn get() -> Option<(u64, u64)> {
        let mut l = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        // SAFETY: `l` is a valid `struct rlimit` to write to.
        (unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut l) } == 0).then(|| (wide(l.rlim_cur), wide(l.rlim_max)))
    }

    pub fn set(soft: u64, hard: u64) -> bool {
        #[allow(clippy::unnecessary_cast)]
        let narrow = |v: u64| if v == u64::MAX { libc::RLIM_INFINITY } else { v as libc::rlim_t };
        let l = libc::rlimit {
            rlim_cur: narrow(soft),
            rlim_max: narrow(hard),
        };
        // SAFETY: `l` is a valid `struct rlimit`; the hard limit is the one read, unchanged.
        unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &l) == 0 }
    }

    /// The soft limits to try, the best first. Apple's kernels refuse one above
    /// `kern.maxfilesperproc` (and so an unlimited one); 10240 is their `OPEN_MAX`.
    pub fn targets(hard: u64) -> Vec<u64> {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let mut out = vec![hard];
            let mut max: libc::c_int = 0;
            let mut len = std::mem::size_of::<libc::c_int>();
            // SAFETY: the name is NUL-terminated; `max` and `len` are valid and `len` is its size.
            let r = unsafe {
                libc::sysctlbyname(
                    c"kern.maxfilesperproc".as_ptr(),
                    (&raw mut max).cast(),
                    &mut len,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if r == 0 && max > 0 {
                out.push((max as u64).min(hard));
            }
            out.push(10240.min(hard));
            out
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        vec![hard]
    }
}

#[cfg(target_os = "fullrust")]
mod sys {
    use std::os::fullrust::syscall::{nr, syscall4};

    /// `RLIMIT_NOFILE` (the same number on every Linux architecture this is built for).
    const RLIMIT_NOFILE: usize = 7;

    /// `prlimit64(0, RLIMIT_NOFILE, new, old)`: `struct rlimit64` is two `u64`, the soft limit
    /// first; `RLIM64_INFINITY` is `u64::MAX`.
    fn prlimit(new: Option<&[u64; 2]>) -> Option<[u64; 2]> {
        let mut old = [0u64; 2];
        let new = new.map_or(0, |n| n.as_ptr() as usize);
        // SAFETY: pid 0 is this process; `new` is null or points to a `struct rlimit64` that is
        // read only; `old` is one to write to.
        unsafe { syscall4(nr::PRLIMIT64, 0, RLIMIT_NOFILE, new, old.as_mut_ptr() as usize) }.ok()?;
        Some(old)
    }

    pub fn get() -> Option<(u64, u64)> {
        prlimit(None).map(|l| (l[0], l[1]))
    }

    pub fn set(soft: u64, hard: u64) -> bool {
        prlimit(Some(&[soft, hard])).is_some()
    }

    pub fn targets(hard: u64) -> Vec<u64> {
        vec![hard]
    }
}

#[cfg(not(any(unix, target_os = "fullrust")))]
mod sys {
    pub fn get() -> Option<(u64, u64)> {
        None
    }

    pub fn set(_soft: u64, _hard: u64) -> bool {
        false
    }

    pub fn targets(_hard: u64) -> Vec<u64> {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The limit after [`raise`] is no lower than before, and is the hard limit where the
    /// system lets a process have it (Linux; Apple's kernels cap it lower).
    #[test]
    fn the_soft_limit_is_raised_to_the_hard_one() {
        let limited = cfg!(any(unix, target_os = "fullrust"));
        let Some((soft, hard)) = limits() else {
            assert!(!limited && raise().is_none(), "no limit could be read");
            return;
        };
        let (before, after) = raise().unwrap();
        assert_eq!(before, soft);
        assert!(after >= before, "{before} -> {after}");
        assert_eq!(limits().unwrap(), (after, hard));
        if cfg!(any(target_os = "linux", target_os = "android", target_os = "fullrust")) {
            assert_eq!(after, hard);
        } else if hard > 10240 {
            assert!(after >= 10240.max(soft), "{soft} -> {after} (hard {hard})");
        } else {
            assert_eq!(after, hard);
        }
        // (Again: nothing left to do.)
        assert_eq!(raise().unwrap(), (after, after));
    }

    #[test]
    fn open_files_are_counted() {
        let counted = cfg!(target_os = "linux");
        let Some(n) = open_files() else {
            assert!(!counted, "/proc/self/fd could not be listed");
            return;
        };
        // (Other tests open and close files at the same time: only that these are seen.)
        let held: Vec<_> = (0..64).map(|_| std::fs::File::open("/proc/self/stat").unwrap()).collect();
        assert!(n >= 3 && open_files().unwrap() >= 64, "{n}");
        drop(held);
    }

    #[test]
    fn exhaustion_is_told_apart() {
        let code = if cfg!(windows) { 10024 } else { 24 };
        assert!(exhausted(&std::io::Error::from_raw_os_error(code)));
        assert!(!exhausted(&std::io::Error::from_raw_os_error(111)));
        assert!(!exhausted(&std::io::Error::other("x")));
    }
}
