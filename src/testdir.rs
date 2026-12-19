//! Where the tests (the library's, the integration tests', the examples' tiny checkpoints) put
//! their scratch files: under one parent, `temp_dir()/oxinfer-tests/`, each entry named
//! `<pid>-<name>`, and removed when the test that made it ends, passed or not.
//!
//! Before, each test made `temp_dir()/oxinfer-<name>-<pid>` and removed it as its last
//! statement: a test that failed, or a process that was killed, left it behind, and a day of
//! runs left thousands of them loose in the temporary directory.
//!
//! * [`path`]: a path under the parent (nothing is created: a test makes its directory or its
//!   file as it did), removed with what is in it when the thread that asked for it ends. A
//!   test is a thread: its paths go when it ends, also when it panics.
//! * [`shared`]: the same for what the tests of a process share, removed when the process
//!   ends.
//! * [`TestDir`]: a directory under the parent, made at once and removed when the value is
//!   dropped, for what must outlive a thread or end before it.
//! * What a killed process leaves is removed by the next process that asks for a path: the
//!   entries whose process is gone and that are older than a day ([`sweep`]).
//!
//! What the library and the server write for a moment outside the tests (an upload a decoder
//! reads from a file, an image handed to an engine by its path) has one parent as well,
//! `temp_dir()/oxinfer/` ([`runtime`]), named and swept the same way: each of those files is
//! removed by what wrote it, and what a process that was killed left goes after a day.
//!
//! Not part of the API: public for the integration tests and the examples only.

use std::path::{Path, PathBuf};
use std::sync::Once;
use std::time::{Duration, SystemTime};

/// The parent's name in the temporary directory.
const PARENT: &str = "oxinfer-tests";

/// How old an entry of a process that is gone must be before another process removes it.
const STALE: Duration = Duration::from_secs(24 * 3600);

/// The parent of every test's files, made if it is not there (and, once in a process, swept of
/// what processes that are gone left: [`sweep`]). When it cannot be made (a temporary
/// directory where another user made it first), the temporary directory itself.
pub fn parent() -> PathBuf {
    let dir = std::env::temp_dir().join(PARENT);
    static START: Once = Once::new();
    START.call_once(|| {
        let _ = std::fs::create_dir_all(&dir);
        // (A test process holds a descriptor per mapped fixture of every test running at once:
        // more than the 256 a macOS shell allows, on a machine with many cores.)
        #[cfg(all(feature = "server", not(target_family = "wasm")))]
        let _ = crate::server::fdlimit::raise();
        if cfg!(not(target_family = "wasm")) {
            sweep(&dir, STALE);
        }
    });
    if dir.is_dir() || std::fs::create_dir_all(&dir).is_ok() {
        dir
    } else {
        std::env::temp_dir()
    }
}

/// `temp_dir()/oxinfer/<pid>-<name>`: a path for a file the library or the server writes for
/// a moment, outside the tests. The parent is made if it is not there (and, once in a process,
/// swept of what processes that are gone left a day ago); the file is the caller's to write
/// and to remove.
pub fn runtime(name: &str) -> std::io::Result<PathBuf> {
    let dir = std::env::temp_dir().join("oxinfer");
    std::fs::create_dir_all(&dir)?;
    static START: Once = Once::new();
    START.call_once(|| {
        if cfg!(not(target_family = "wasm")) {
            sweep(&dir, STALE);
        }
    });
    Ok(dir.join(format!("{}-{name}", std::process::id())))
}

fn entry(name: &str) -> PathBuf {
    parent().join(format!("{}-{name}", std::process::id()))
}

/// `parent()/<pid>-<name>`: a path for a test's directory or file, not created, and removed
/// (a file, or a directory with all that is in it) when the calling thread ends. `name` is
/// the test's own, unique among the tests of the process as it was in the temporary directory.
pub fn path(name: &str) -> PathBuf {
    /// The paths of this thread, removed with it.
    struct Mine(Vec<PathBuf>);
    impl Drop for Mine {
        fn drop(&mut self) {
            for p in &self.0 {
                remove(p);
            }
        }
    }
    thread_local! {
        static MINE: std::cell::RefCell<Mine> = const { std::cell::RefCell::new(Mine(Vec::new())) };
    }
    let p = entry(name);
    // (A thread that is ending has no list any more: the path is the next sweep's then.)
    let _ = MINE.try_with(|m| {
        let mut m = m.borrow_mut();
        if !m.0.contains(&p) {
            m.0.push(p.clone());
        }
    });
    p
}

/// `parent()/<pid>-<name>`, as [`path`], for what several tests of a process share (a tiny
/// checkpoint written once and kept in a `static`): not removed when the thread that asked
/// ends, but when the process does (on Unix, at its exit; elsewhere, and when the process is
/// killed, by a later process's [`sweep`]).
pub fn shared(name: &str) -> PathBuf {
    static KEPT: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(Vec::new());
    #[cfg(unix)]
    {
        extern "C" fn at_exit() {
            // (try_lock: a thread that holds the list while the process exits keeps it.)
            if let Ok(kept) = KEPT.try_lock() {
                for p in kept.iter() {
                    remove(p);
                }
            }
        }
        unsafe extern "C" {
            fn atexit(f: extern "C" fn()) -> i32;
        }
        static HOOK: Once = Once::new();
        // SAFETY: `atexit` of the C library, with a function that takes and returns nothing
        // and does not unwind (it removes files, and ignores what fails).
        HOOK.call_once(|| unsafe {
            atexit(at_exit);
        });
    }
    let p = entry(name);
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    if !kept.contains(&p) {
        kept.push(p.clone());
    }
    p
}

/// Removes a file, or a directory with all that is in it; nothing when it is not there.
fn remove(p: &Path) {
    match std::fs::symlink_metadata(p) {
        Ok(m) if m.is_dir() => {
            let _ = std::fs::remove_dir_all(p);
        }
        Ok(_) => {
            let _ = std::fs::remove_file(p);
        }
        Err(_) => {}
    }
}

/// A directory of one test under the parent, `<pid>-<name>`: made empty by [`TestDir::new`],
/// removed with all that is in it when dropped.
#[derive(Debug)]
pub struct TestDir(PathBuf);

impl TestDir {
    /// Makes the directory, empty (what an earlier value of the same name left is removed).
    pub fn new(name: &str) -> TestDir {
        let dir = entry(name);
        remove(&dir);
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("create {}: {e}", dir.display()));
        TestDir(dir)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        remove(&self.0);
    }
}

impl std::ops::Deref for TestDir {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for TestDir {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

/// Whether process `pid` is there (None: this system does not say without more than the
/// standard library).
fn alive(pid: u32) -> Option<bool> {
    #[cfg(any(target_os = "linux", target_os = "android", target_os = "fullrust"))]
    {
        // (Without /proc, nothing says so.)
        Path::new("/proc/self")
            .exists()
            .then(|| Path::new("/proc").join(pid.to_string()).exists())
    }
    #[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
    {
        unsafe extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        /// "No such process", on every unix.
        const ESRCH: i32 = 3;
        let Ok(pid) = i32::try_from(pid) else { return Some(false) };
        // SAFETY: signal 0 sends nothing: the call only says whether the process is there.
        let there = unsafe { kill(pid, 0) } == 0 || std::io::Error::last_os_error().raw_os_error() != Some(ESRCH);
        Some(there)
    }
    #[cfg(not(any(unix, target_os = "linux", target_os = "android", target_os = "fullrust")))]
    {
        let _ = pid;
        None
    }
}

/// Removes from `dir` the entries `<pid>-<name>` whose process is gone and that were last
/// changed more than `older` ago (where the system does not say whether a process is there,
/// the age alone: no test process lasts a day). Best effort: an entry that cannot be read or
/// removed is left, and so is one whose name does not start with a process id.
pub fn sweep(dir: &Path, older: Duration) -> usize {
    let Ok(entries) = std::fs::read_dir(dir) else { return 0 };
    let now = SystemTime::now();
    let mut removed = 0;
    for e in entries.flatten() {
        let name = e.file_name();
        let Some(pid) = name
            .to_str()
            .and_then(|n| n.split_once('-'))
            .and_then(|(p, _)| p.parse::<u32>().ok())
        else {
            continue;
        };
        if pid == std::process::id() || alive(pid) == Some(true) {
            continue;
        }
        let old = e
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| now.duration_since(t).ok())
            .is_some_and(|age| age >= older);
        if old {
            remove(&e.path());
            removed += !e.path().exists() as usize;
        }
    }
    removed
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A thread's paths are under the parent, named by the process, and go when the thread
    /// ends, a directory with its files and a file alike, also when the thread panics; a path
    /// that was never made is no error.
    #[test]
    fn a_threads_paths_go_with_it() {
        let made = std::thread::spawn(|| {
            let (dir, file, never) = (path("testdir-dir"), path("testdir-file.bin"), path("testdir-never"));
            std::fs::create_dir_all(dir.join("sub")).unwrap();
            std::fs::write(dir.join("sub/x"), b"x").unwrap();
            std::fs::write(&file, b"y").unwrap();
            assert_eq!(path("testdir-dir"), dir);
            (dir, file, never)
        })
        .join()
        .unwrap();
        let pid = std::process::id();
        assert_eq!(made.0, std::env::temp_dir().join(PARENT).join(format!("{pid}-testdir-dir")));
        assert!(!made.0.exists() && !made.1.exists() && !made.2.exists(), "{made:?}");
        let (tx, rx) = std::sync::mpsc::channel();
        let failed = std::thread::spawn(move || {
            let dir = path("testdir-panics");
            std::fs::create_dir_all(&dir).unwrap();
            tx.send(dir).unwrap();
            panic!("a test that fails (expected)");
        })
        .join();
        assert!(failed.is_err() && !rx.recv().unwrap().exists());
    }

    /// What the tests of a process share outlives the thread that made it.
    #[test]
    fn what_is_shared_stays() {
        let dir = std::thread::spawn(|| {
            let dir = shared("testdir-shared");
            std::fs::create_dir_all(&dir).unwrap();
            dir
        })
        .join()
        .unwrap();
        assert!(dir.is_dir() && dir.starts_with(parent()));
        assert_eq!(shared("testdir-shared"), dir);
    }

    /// A directory that is a value: there while it lives, empty when made again.
    #[test]
    fn a_directory_goes_with_its_value() {
        let d = TestDir::new("testdir-value");
        assert!(d.is_dir() && d.starts_with(parent()));
        std::fs::write(d.join("x"), b"x").unwrap();
        let p = d.path().to_path_buf();
        let again = TestDir::new("testdir-value");
        assert!(!p.join("x").exists());
        std::mem::forget(d);
        drop(again);
        assert!(!p.exists());
    }

    /// What a process that is gone left a day ago is removed; what it left a moment ago, what
    /// a process that runs left, and what is not an entry of a process, stay.
    #[test]
    fn what_a_process_that_is_gone_left() {
        let d = TestDir::new("testdir-sweep");
        // (No process has this id: above every system's limit.)
        let gone = d.join("4294967294-left");
        let (mine, other) = (d.join(format!("{}-mine", std::process::id())), d.join("notes"));
        for p in [&gone, &mine, &other] {
            std::fs::create_dir_all(p.join("sub")).unwrap();
            std::fs::write(p.join("sub/x"), b"x").unwrap();
        }
        let file = d.join("4294967294-file.gguf");
        std::fs::write(&file, b"x").unwrap();
        assert_eq!(sweep(&d, STALE), 0, "nothing is a day old");
        assert!(gone.exists() && file.exists());
        // (Older than no time at all: every entry is.)
        assert_eq!(sweep(&d, Duration::ZERO), 2);
        assert!(!gone.exists() && !file.exists() && mine.exists() && other.exists());
    }
}
