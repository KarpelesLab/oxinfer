//! One writer of a cache file at a time, in this process and across processes.
//!
//! A download writes `<name>.rsurlpart` beside the final name, keeps its resume state at the
//! end of that file, and renames it into place when it is whole. Two downloads of one file that
//! run together share all of it: the one that finishes first renames the part file away from
//! under the other, whose next save of its resume state makes a new, empty part file under the
//! old name and whose own end renames that over the finished file: the right size, and zeros.
//!
//! So whoever fetches `name` into a cache folder holds its lock ([`hold`]) from before it looks
//! at the part file until the final name is there. The lock is an advisory lock of the
//! operating system (`flock`, `LockFileEx` on Windows) on an empty file of the folder's
//! [`DIR`]: it goes with the process that holds it, however that ends, so a lock file left
//! behind blocks nobody, and the files are never removed (removing a lock file that another
//! process is about to lock would let two hold "the" lock). Threads of one process are kept
//! apart by a set of the names in flight as well, which does not depend on the file system.

use anyhow::{Context, Result};
use std::collections::BTreeSet;
use std::fs::{File, TryLockError};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

/// The folder, in a repository's cache folder, of the lock files and of the temporary files of
/// [`write_atomic`]. Not part of the repository: the cache's own listing leaves it out.
pub(super) const DIR: &str = ".oxinfer-locks";

/// How often a waiter looks again (and lets its caller cancel).
const POLL: Duration = Duration::from_millis(100);

/// The lock files held by this process.
static HELD: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());
static FREED: Condvar = Condvar::new();

/// The lock of one cache file, until dropped.
pub(super) struct Held {
    key: PathBuf,
    file: Option<File>,
}

impl Drop for Held {
    fn drop(&mut self) {
        if let Some(f) = self.file.take() {
            let _ = f.unlock();
        }
        HELD.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.key);
        FREED.notify_all();
    }
}

/// `name` (a repository path) as one file name.
fn flat(name: &str) -> String {
    name.replace(['/', '\\'], "--")
}

/// The lock file of `name` in the cache folder `dir`.
pub(super) fn path(dir: &Path, name: &str) -> PathBuf {
    dir.join(DIR).join(format!("{}.lock", flat(name)))
}

/// Where a download of `name` that is checked before it gets its final name is made: a file of
/// the folder of the locks (the same file system), one per name, so that an interrupted one is
/// carried on from. Whoever writes it holds the lock of `name`.
pub(super) fn stage(dir: &Path, name: &str) -> PathBuf {
    dir.join(DIR).join(format!("{}.fetch", flat(name)))
}

/// Takes the lock of file `name` of the cache folder `dir`, waiting for whoever holds it.
/// `wait(first)` is called when the wait starts (`first`) and then every [`POLL`]; it may
/// unwind to give up. A file system without locks (some network mounts) is said once and
/// leaves the threads of this process alone kept apart.
pub(super) fn hold(dir: &Path, name: &str, wait: &mut dyn FnMut(bool)) -> Result<Held> {
    let key = path(dir, name);
    let mut waited = false;
    loop {
        {
            let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
            if held.insert(key.clone()) {
                break;
            }
            // (The guard is not held while `wait` runs: it may unwind.)
            drop(FREED.wait_timeout(held, POLL));
        }
        wait(!waited);
        waited = true;
    }
    let mut me = Held { key, file: None };
    let parent = dir.join(DIR);
    std::fs::create_dir_all(&parent).with_context(|| format!("create {}", parent.display()))?;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&me.key)
        .with_context(|| format!("open {}", me.key.display()))?;
    loop {
        match file.try_lock() {
            Ok(()) => {
                me.file = Some(file);
                break;
            }
            Err(TryLockError::WouldBlock) => {
                wait(!waited);
                waited = true;
                std::thread::sleep(POLL);
            }
            Err(TryLockError::Error(e)) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(TryLockError::Error(e)) => {
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Ordering::Relaxed) {
                    eprintln!(
                        "note: no file locks in {} ({e}); two oxinfer processes that download the same file there at once are not kept apart",
                        parent.display()
                    );
                }
                break;
            }
        }
    }
    Ok(me)
}

/// Writes `bytes` as file `name` of the cache folder `dir` so that the name only ever holds
/// the whole of them: into a file of [`DIR`] (the same file system), renamed into place.
pub(super) fn write_atomic(dir: &Path, name: &str, bytes: &[u8]) -> Result<()> {
    static N: AtomicU64 = AtomicU64::new(0);
    let parent = dir.join(DIR);
    std::fs::create_dir_all(&parent).with_context(|| format!("create {}", parent.display()))?;
    let tmp = parent.join(format!(
        "{}.{}-{}.tmp",
        flat(name),
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let path = dir.join(name);
    let r = std::fs::write(&tmp, bytes)
        .with_context(|| format!("write {}", tmp.display()))
        .and_then(|()| std::fs::rename(&tmp, &path).with_context(|| format!("write {}", path.display())));
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    fn folder(test: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("oxinfer-hf-lock-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A second thread waits for the first one's lock, is told once that it waits, and has
    /// the lock when the first lets go; other names and other folders are not held up.
    #[test]
    fn threads_take_turns() {
        let dir = folder("threads");
        let first = hold(&dir, "sub/file.bin", &mut |_| panic!("nobody holds it")).unwrap();
        drop(hold(&dir, "sub/other.bin", &mut |_| panic!("another name")).unwrap());
        drop(hold(&dir.join("elsewhere"), "sub/file.bin", &mut |_| panic!("another folder")).unwrap());
        let (tx, rx) = mpsc::channel();
        let at = dir.clone();
        let second = std::thread::spawn(move || {
            let mut firsts = 0;
            let held = hold(&at, "sub/file.bin", &mut |first| {
                firsts += usize::from(first);
                let _ = tx.send(());
            })
            .unwrap();
            drop(held);
            firsts
        });
        // It waits: only then is the lock let go.
        rx.recv().unwrap();
        rx.recv().unwrap();
        drop(first);
        assert_eq!(second.join().unwrap(), 1);
        drop(hold(&dir, "sub/file.bin", &mut |_| panic!("both let go")).unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The operating system's lock, as another process holds it: taken on the lock file
    /// through a handle of its own, it makes [`hold`] wait, and closing that handle (all a
    /// process that dies does) lets it through. A lock file that is merely there holds nobody.
    #[test]
    fn a_lock_of_the_system_is_waited_for() {
        let dir = folder("system");
        std::fs::create_dir_all(dir.join(DIR)).unwrap();
        let other = File::create(path(&dir, "file.bin")).unwrap();
        drop(hold(&dir, "file.bin", &mut |_| panic!("an unlocked lock file")).unwrap());
        match other.try_lock() {
            Ok(()) => {}
            // (A file system without locks: nothing to wait for.)
            Err(TryLockError::Error(_)) => return,
            Err(TryLockError::WouldBlock) => panic!("nobody holds it"),
        }
        let (tx, rx) = mpsc::channel();
        let at = dir.clone();
        let waiter = std::thread::spawn(move || {
            drop(
                hold(&at, "file.bin", &mut |_| {
                    let _ = tx.send(());
                })
                .unwrap(),
            )
        });
        rx.recv().unwrap();
        drop(other);
        waiter.join().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A waiter that gives up (a cancelled download unwinds out of `wait`) leaves nothing held.
    #[test]
    fn giving_up_holds_nothing() {
        let dir = folder("unwind");
        let first = hold(&dir, "file.bin", &mut |_| {}).unwrap();
        let at = dir.clone();
        let gave_up = std::thread::spawn(move || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = hold(&at, "file.bin", &mut |_| std::panic::resume_unwind(Box::new(())));
            }))
            .is_err()
        });
        assert!(gave_up.join().unwrap());
        drop(first);
        drop(hold(&dir, "file.bin", &mut |_| panic!("nobody holds it")).unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn atomic_write_replaces_whole() {
        let dir = folder("atomic");
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        write_atomic(&dir, "sub/a.json", b"one").unwrap();
        write_atomic(&dir, "sub/a.json", b"second").unwrap();
        assert_eq!(std::fs::read(dir.join("sub/a.json")).unwrap(), b"second");
        // No temporary file stays.
        assert_eq!(std::fs::read_dir(dir.join(DIR)).unwrap().count(), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
