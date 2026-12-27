//! SIGHUP restarts `oxinfer serve` / `oxinfer web` into the executable now on disk, with the
//! same arguments on the same address (docs/web.md#updates): after the binary was replaced, by
//! hand or by a package, `kill -HUP PID` puts the new one in place of the running one.
//!
//! No signal handler: SIGHUP is blocked in the main thread before any other thread exists
//! ([`block`]), so every thread of the process blocks it, and one thread takes it with
//! `sigwait` ([`watch`]). The same then works in the static Linux build, which has no libc
//! (raw `rt_sigprocmask` / `rt_sigtimedwait` there). The mask is kept across the restart's
//! `exec`, so a SIGHUP that comes while the new executable starts waits for it; the programs the
//! server starts itself get it unblocked ([`unblocked`]). A SIGHUP that comes because the terminal
//! the server runs in went away still ends the server, as before; one ignored when the server
//! started (`nohup`) stays ignored.

use oxinfer::server::Api;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// SIGHUP is blocked in every thread, for [`watch`] to take.
static BLOCKED: AtomicBool = AtomicBool::new(false);
/// SIGHUP was ignored when the process started (`nohup`).
static IGNORED: AtomicBool = AtomicBool::new(false);

/// How long the new executable has to say its version ([`check`]).
const CHECK_TIMEOUT: Duration = Duration::from_secs(10);

/// Blocks SIGHUP in this thread, and so in every thread started from it. Called first in `main`
/// for `serve` and `web`, while no other thread exists: a thread that did not block it would
/// take the signal's default action (the end of the process). Nothing changes when the signal
/// is ignored (the server was started under `nohup`).
pub fn block() {
    if sys::ignored() {
        IGNORED.store(true, Ordering::Relaxed);
        return;
    }
    if sys::block() {
        BLOCKED.store(true, Ordering::Relaxed);
    }
}

/// The path this program was started from: where the executable that replaces it is. On Linux
/// the link of a file that was replaced (renamed over) reads `PATH (deleted)`: that is cut.
pub fn exe_path() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let s = exe.to_string_lossy();
    Some(match s.strip_suffix(" (deleted)") {
        Some(p) => PathBuf::from(p),
        None => exe,
    })
}

/// From now on, a SIGHUP restarts the server `api` into the executable at `exe`
/// ([`oxinfer::server::web::restart_asked`]), once `exe` has said its version; a second one
/// while the restart waits for the work running restarts at once. Nothing when [`block`] did
/// not block the signal.
pub fn watch(api: &Arc<Api>, exe: PathBuf) {
    if IGNORED.load(Ordering::Relaxed) {
        eprintln!("[SIGHUP is ignored (nohup): it does not restart this server]");
        return;
    }
    if !BLOCKED.load(Ordering::Relaxed) {
        return;
    }
    // (A terminal that goes away sends SIGHUP too: then the server ends, as it did.)
    let had_tty = std::fs::File::open("/dev/tty").is_ok();
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    let taken = std::thread::Builder::new().name("oxinfer-sighup".into()).spawn(move || {
        loop {
            sys::wait();
            if tx.send(()).is_err() {
                break;
            }
        }
    });
    if let Err(e) = taken {
        eprintln!("[SIGHUP: no thread to take it ({e}): it does not restart this server]");
        return;
    }
    let api = Arc::downgrade(api);
    let _ = std::thread::Builder::new().name("oxinfer-restart".into()).spawn(move || {
        while rx.recv().is_ok() {
            if had_tty {
                // (The kernel clears the terminal of the session around the signal.)
                std::thread::sleep(Duration::from_millis(100));
                if std::fs::File::open("/dev/tty").is_err() {
                    eprintln!("[SIGHUP: the terminal is gone: exiting]");
                    sys::die();
                }
            }
            let Some(api) = api.upgrade() else { break };
            eprintln!("[SIGHUP: restarting into {}]", exe.display());
            let version = match check(&exe) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!(
                        "[SIGHUP: not restarting: {e}; this server runs on as oxinfer {}]",
                        env!("CARGO_PKG_VERSION")
                    );
                    continue;
                }
            };
            eprintln!("[SIGHUP: oxinfer {} -> {version}]", env!("CARGO_PKG_VERSION"));
            let mut again = || rx.try_recv().is_ok();
            let wait = oxinfer::server::web::ASKED_RESTART_WAIT;
            if let Err(e) = oxinfer::server::web::restart_asked(&api, &exe, wait, &mut again) {
                eprintln!(
                    "[SIGHUP: the restart failed: {e:#}; this server runs on as oxinfer {}]",
                    env!("CARGO_PKG_VERSION")
                );
            }
        }
    });
}

/// `cmd`'s process takes SIGHUP as any program does: not blocked, as it is in the server's
/// threads (a mask is inherited by the processes they start, and kept across `exec`, which the
/// restart relies on).
pub fn unblocked(cmd: &mut std::process::Command) -> &mut std::process::Command {
    use std::os::unix::process::CommandExt;
    // SAFETY: the closure makes one async-signal-safe call (the signal mask's).
    unsafe {
        cmd.pre_exec(|| {
            sys::unblock();
            Ok(())
        })
    }
}

/// Runs `exe --version` (at most [`CHECK_TIMEOUT`]): the version it says, or why it is not
/// one to restart into (missing, not executable, crashing, hanging, not oxinfer).
fn check(exe: &Path) -> anyhow::Result<String> {
    use std::io::Read;
    let mut child = std::process::Command::new(exe)
        .arg("--version")
        .env_remove(oxinfer::server::web::RESTART_ENV)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| anyhow::anyhow!("{} cannot be run: {e}", exe.display()))?;
    let t0 = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if t0.elapsed() < CHECK_TIMEOUT => std::thread::sleep(Duration::from_millis(20)),
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                anyhow::bail!("{} --version did not answer in {} s", exe.display(), CHECK_TIMEOUT.as_secs());
            }
            Err(e) => anyhow::bail!("{} --version: {e}", exe.display()),
        }
    };
    let mut out = String::new();
    if let Some(mut o) = child.stdout.take() {
        let _ = o.read_to_string(&mut out);
    }
    if !status.success() {
        anyhow::bail!("{} --version failed ({status})", exe.display());
    }
    match out.trim().strip_prefix("oxinfer ") {
        Some(v) if !v.is_empty() && !v.contains(char::is_whitespace) => Ok(v.to_string()),
        _ => anyhow::bail!("{} --version said {:?}, not an oxinfer version", exe.display(), out.trim()),
    }
}

#[cfg(unix)]
mod sys {
    fn set() -> libc::sigset_t {
        let mut s = std::mem::MaybeUninit::<libc::sigset_t>::uninit();
        // SAFETY: sigemptyset initializes the set; SIGHUP is a valid signal.
        unsafe {
            libc::sigemptyset(s.as_mut_ptr());
            libc::sigaddset(s.as_mut_ptr(), libc::SIGHUP);
            s.assume_init()
        }
    }

    pub fn ignored() -> bool {
        // SAFETY: a null new action only reads the current one into `old`.
        unsafe {
            let mut old: libc::sigaction = std::mem::zeroed();
            libc::sigaction(libc::SIGHUP, std::ptr::null(), &mut old) == 0 && old.sa_sigaction == libc::SIG_IGN
        }
    }

    pub fn block() -> bool {
        let s = set();
        // SAFETY: the set is initialized; no old mask is asked for.
        unsafe { libc::pthread_sigmask(libc::SIG_BLOCK, &s, std::ptr::null_mut()) == 0 }
    }

    pub fn unblock() {
        let s = set();
        // SAFETY: the set is initialized; no old mask is asked for.
        unsafe { libc::pthread_sigmask(libc::SIG_UNBLOCK, &s, std::ptr::null_mut()) };
    }

    /// Until a SIGHUP is taken.
    pub fn wait() {
        let s = set();
        loop {
            let mut sig = 0;
            // SAFETY: the set is initialized, `sig` is written.
            if unsafe { libc::sigwait(&s, &mut sig) } == 0 && sig == libc::SIGHUP {
                return;
            }
        }
    }

    /// Ends the process as a SIGHUP not taken would have (its default action).
    pub fn die() -> ! {
        unblock();
        // SAFETY: sends SIGHUP to this thread, which no longer blocks it: its default action
        // ends the process.
        unsafe { libc::raise(libc::SIGHUP) };
        std::process::exit(129)
    }
}

/// The static Linux build: no libc, the kernel's calls themselves.
#[cfg(target_os = "fullrust")]
mod sys {
    use std::os::fullrust::syscall::{nr, syscall0, syscall3, syscall4};

    const SIGHUP: usize = 1;
    /// (A static: the calls take its address.)
    static MASK: u64 = 1 << (SIGHUP - 1);
    const SIG_BLOCK: usize = 0;
    const SIG_UNBLOCK: usize = 1;
    const SIG_IGN: usize = 1;

    /// The kernel's `struct sigaction` (with `sa_restorer`).
    #[repr(C)]
    struct KernelSigaction {
        handler: usize,
        flags: usize,
        restorer: usize,
        mask: u64,
    }

    pub fn ignored() -> bool {
        let mut old = KernelSigaction {
            handler: 0,
            flags: 0,
            restorer: 0,
            mask: 0,
        };
        // SAFETY: a null new action only reads the current one into `old` (8: the size of the
        // kernel's signal set).
        let r = unsafe { syscall4(nr::RT_SIGACTION, SIGHUP, 0, (&raw mut old).expose_provenance(), 8) };
        r.is_ok() && old.handler == SIG_IGN
    }

    pub fn block() -> bool {
        // SAFETY: the mask is a valid 8-byte signal set; no old mask is asked for.
        unsafe { syscall4(nr::RT_SIGPROCMASK, SIG_BLOCK, (&raw const MASK).expose_provenance(), 0, 8) }.is_ok()
    }

    pub fn unblock() {
        // SAFETY: the mask is a valid 8-byte signal set; no old mask is asked for.
        let _ = unsafe { syscall4(nr::RT_SIGPROCMASK, SIG_UNBLOCK, (&raw const MASK).expose_provenance(), 0, 8) };
    }

    /// Until a SIGHUP is taken.
    pub fn wait() {
        loop {
            // SAFETY: the mask is valid; no siginfo and no timeout (wait until one comes).
            let r = unsafe { syscall4(nr::RT_SIGTIMEDWAIT, (&raw const MASK).expose_provenance(), 0, 0, 8) };
            if matches!(r, Ok(SIGHUP)) {
                return;
            }
        }
    }

    /// Ends the process as a SIGHUP not taken would have (its default action).
    pub fn die() -> ! {
        unblock();
        // SAFETY: sends SIGHUP to this thread, which no longer blocks it: its default action
        // ends the process.
        unsafe {
            let pid = syscall0(nr::GETPID).unwrap_or(0);
            let tid = syscall0(nr::GETTID).unwrap_or(0);
            let _ = syscall3(nr::TGKILL, pid, tid, SIGHUP);
        }
        std::process::exit(129)
    }
}
