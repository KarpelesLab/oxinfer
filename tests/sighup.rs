//! SIGHUP to a running `oxinfer serve` (docs/web.md#updates): the process restarts into the
//! executable now at its path, keeping its pid, arguments and port; an executable there that
//! does not run as oxinfer, or none, leaves the running server as it was.
//!
//! The server runs from a hard link to the built binary in a directory of its own, so that
//! the binary can be replaced there by a rename, as an update or a package does, while it runs.

#![cfg(all(feature = "server", unix))]

mod isolate;

use serde_json::Value;
use std::io::{Read, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

struct Server {
    child: Child,
    addr: SocketAddr,
    dir: PathBuf,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Server {
    fn log(&self) -> String {
        std::fs::read_to_string(self.dir.join("serve.log")).unwrap_or_default()
    }

    /// Waits for `ok`, at most a minute; then fails with the server's log.
    fn wait(&self, what: &str, mut ok: impl FnMut() -> bool) {
        let t0 = Instant::now();
        while !ok() {
            if t0.elapsed() > Duration::from_secs(60) {
                panic!("{what}: not after 60 s\n{}", self.log());
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// `GET /api/web/activity`, when the server answers.
    fn activity(&self) -> Option<Value> {
        let mut s = std::net::TcpStream::connect(self.addr).ok()?;
        s.set_read_timeout(Some(Duration::from_secs(30))).ok()?;
        write!(s, "GET /api/web/activity HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").ok()?;
        let mut raw = String::new();
        s.read_to_string(&mut raw).ok()?;
        if !raw.starts_with("HTTP/1.1 200") {
            return None;
        }
        let body = &raw[raw.find("\r\n\r\n")? + 4..];
        serde_json::from_str(&body[body.find('{')?..=body.rfind('}')?]).ok()
    }

    /// The pid and start time (Unix seconds) the server says, once it answers.
    fn answers(&self) -> (u64, u64) {
        let mut seen = None;
        self.wait("the server answers", || {
            seen = self.activity();
            seen.is_some()
        });
        let v = seen.unwrap();
        (v["process"]["pid"].as_u64().unwrap(), v["started"].as_u64().unwrap())
    }

    fn hup(&self) {
        let ok = Command::new("kill").args(["-HUP", &self.child.id().to_string()]).status().unwrap();
        assert!(ok.success());
    }

    fn count(&self, line: &str) -> usize {
        self.log().matches(line).count()
    }
}

/// Puts `from` at `to` by a rename, as an update does (the running file stays, unlinked).
fn replace(from: &Path, to: &Path) {
    let new = to.with_extension("new");
    let _ = std::fs::remove_file(&new);
    std::fs::hard_link(from, &new)
        .or_else(|_| std::fs::copy(from, &new).map(|_| ()))
        .unwrap();
    std::fs::rename(&new, to).unwrap();
}

#[test]
fn sighup_restarts_into_the_binary_on_disk() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("sighup-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("cluster")).unwrap();
    let built = PathBuf::from(env!("CARGO_BIN_EXE_oxinfer"));
    let exe = dir.join("oxinfer");
    replace(&built, &exe);
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let log = std::fs::File::create(dir.join("serve.log")).unwrap();
    let child = Command::new(&exe)
        .arg("serve")
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .args(["--cluster-dir", &dir.join("cluster").display().to_string()])
        .args(["--keys-dir", "none", "--no-update-check", "--learn-dir", "none", "--no-tls"])
        .args(["--prompt-cache", "none"])
        .env("OXINFER_CACHE", dir.join("hub"))
        .env("HF_HOME", dir.join("hf"))
        .env_remove("HF_TOKEN")
        .env_remove("OXINFER_API_KEY")
        .env_remove("OXINFER_CLUSTER_SECRET")
        .stdin(Stdio::null())
        .stdout(log.try_clone().unwrap())
        .stderr(log)
        .spawn()
        .unwrap();
    let s = Server {
        child,
        addr: SocketAddr::from(([127, 0, 0, 1], port)),
        dir: dir.clone(),
    };
    let (pid, started) = s.answers();
    assert_eq!(pid, s.child.id() as u64);
    assert!(!s.log().contains("[cluster"), "{}", s.log());

    // Replaced by a rename while it runs (its link now says "(deleted)"), then SIGHUP: the same
    // process answers again on the same port, started anew. (A second apart: a new start time.)
    replace(&built, &exe);
    std::thread::sleep(Duration::from_millis(1100));
    s.hup();
    s.wait("the restart", || s.count("[restarted as oxinfer") == 1);
    let (pid2, started2) = s.answers();
    assert_eq!(pid2, pid, "the same process");
    assert!(started2 > started, "a new start: {started} then {started2}");
    let log = s.log();
    assert!(log.contains("[SIGHUP: restarting into"), "{log}");
    assert!(
        log.contains(&format!("[SIGHUP: oxinfer {v} -> {v}]", v = env!("CARGO_PKG_VERSION"))),
        "{log}"
    );
    assert!(!log.contains("(deleted)"), "{log}");

    // A file there that does not run as oxinfer: the server runs on, not restarted.
    let bad = dir.join("broken.sh");
    std::fs::write(&bad, "#!/bin/sh\nexit 3\n").unwrap();
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&bad, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    replace(&bad, &exe);
    s.hup();
    s.wait("the broken binary refused", || s.count("[SIGHUP: not restarting") == 1);
    assert_eq!(s.answers(), (pid, started2), "{}", s.log());

    // None at all: the same.
    std::fs::remove_file(&exe).unwrap();
    s.hup();
    s.wait("the missing binary refused", || s.count("[SIGHUP: not restarting") == 2);
    assert_eq!(s.answers(), (pid, started2), "{}", s.log());
    assert_eq!(s.count("[restarted as oxinfer"), 1, "{}", s.log());
}
