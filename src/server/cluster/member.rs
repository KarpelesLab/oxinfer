//! One member per state directory (docs/cluster.md, "One member per state directory").
//!
//! The state directory holds a node's key: two processes that both ran as the member of one
//! directory would be one node id at two cluster ports, each writing the membership the other
//! reads. So the process that is the member holds [`FILE`] of the directory locked for as long
//! as it is: an advisory lock of the operating system (`flock`, `LockFileEx` on Windows) on an
//! empty file, asked for without ever waiting in the system. It goes with the process that
//! holds it, however that ends (and with an `exec`: the file is close-on-exec), so a lock file
//! left behind keeps nobody out, and the file is never removed (removing a lock file that
//! another process is about to lock would let two hold "the" lock).

use std::fs::{File, TryLockError};
use std::path::Path;
use std::time::{Duration, Instant};

/// The lock file of a state directory.
pub(super) const FILE: &str = "member.lock";

/// This process as the member of a state directory, until dropped.
pub(super) struct Claim {
    /// None on a file system without locks, or in a directory that cannot be written.
    _file: Option<File>,
}

/// Makes this process the member of the state directory `dir`. None when another process (or
/// another server of this one) is, and still is after `patience`: the lock is asked for again
/// every twentieth of that, for the server this one replaces, on its way out. A directory in
/// which nothing can be locked is said and taken as free, as it was before there was a lock.
pub(super) fn claim(dir: &Path, patience: Duration) -> Option<Claim> {
    let path = dir.join(FILE);
    let unlocked = |e: String| {
        eprintln!(
            "[cluster: no lock on {} ({e}): a second server started on this state directory is not kept out of the cluster]",
            path.display()
        );
        Some(Claim { _file: None })
    };
    let mut o = std::fs::OpenOptions::new();
    o.read(true).write(true).create(true).truncate(false);
    #[cfg(any(unix, target_os = "fullrust"))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    let file = match crate::snapshot::private_dir(dir)
        .map_err(|e| format!("{e:#}"))
        .and_then(|()| o.open(&path).map_err(|e| e.to_string()))
    {
        Ok(f) => f,
        Err(e) => return unlocked(e),
    };
    let until = Instant::now() + patience;
    loop {
        match file.try_lock() {
            Ok(()) => return Some(Claim { _file: Some(file) }),
            Err(TryLockError::WouldBlock) => {
                let now = Instant::now();
                if now >= until {
                    return None;
                }
                std::thread::sleep((patience / 20).max(Duration::from_millis(10)).min(until - now));
            }
            Err(TryLockError::Error(e)) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(TryLockError::Error(e)) => return unlocked(e.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lock as another process holds it (a handle of its own on the lock file): the
    /// directory is taken, for as long as the patience says and no longer; closing the handle
    /// (all a process that ends does) frees it. A lock file that is merely there holds nobody.
    #[test]
    fn one_claim_of_a_directory() {
        let tmp = super::super::super::keys::tests::TempDir::new("cluster-member-lock");
        let dir = tmp.0.join("state");
        let first = claim(&dir, Duration::ZERO).expect("nobody holds it");
        if first._file.is_none() {
            // (A file system without locks: nothing to keep apart.)
            return;
        }
        let t0 = Instant::now();
        assert!(claim(&dir, Duration::from_millis(300)).is_none());
        assert!(t0.elapsed() >= Duration::from_millis(300), "{:?}", t0.elapsed());
        assert!(t0.elapsed() < Duration::from_secs(5), "{:?}", t0.elapsed());
        // The holder lets go while the next one waits: it gets the directory.
        let waiter = {
            let dir = dir.clone();
            std::thread::spawn(move || claim(&dir, Duration::from_secs(20)).is_some())
        };
        std::thread::sleep(Duration::from_millis(100));
        drop(first);
        assert!(waiter.join().unwrap());
        assert!(dir.join(FILE).exists());
        assert_eq!(std::fs::metadata(dir.join(FILE)).unwrap().len(), 0);
        drop(claim(&dir, Duration::ZERO).expect("a lock file left behind holds nobody"));
    }
}
