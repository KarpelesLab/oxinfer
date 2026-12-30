//! `mod isolate;` in an integration test: what the library stores by default goes to the
//! temporary directory, never to the user's caches. The integration tests link the library
//! as any program does, so its own tests' directories (`snapshot::test_dir`) do not apply:
//! before `main`, this points
//!
//! - `OXINFER_PROMPT_CACHE` (the default prompt cache, and the keys, certificates and learn
//!   directories beside it) at `oxinfer-test-<pid>/prompt-cache` under `$TMPDIR`, removed
//!   when the process exits;
//! - `OXINFER_KERNEL_CACHE` (the kernel modules a CUDA device compiles, the kernel libraries
//!   Metal compiles) at `oxinfer-test-kernels` under `$TMPDIR`, the directory of the
//!   library's tests, kept from one run to the next (a module takes seconds to compile).
//!
//! - `OXINFER_REQUIRE_PLAN_ROOM` at 30 (seconds): a decode plan that finds no room on the
//!   device waits that long and then panics with "no room on the device for the decode plan
//!   (N MB free)", instead of decoding on the host.
//!
//! - `OXINFER_PROMPT_TIME` at the time the process started (seconds since the epoch): the
//!   date a prompt gives (the default system prompt's, Llama 3's and Muse Glimmer's
//!   templates') is one for the whole run, so two replies a test compares are replies to
//!   one prompt when the day changes between them.
//!
//! A variable that is set already stays (a run that names its own directory, or `0`), and
//! the processes a test starts inherit them.

use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::OnceLock;

/// The caller's choices, before the test binary installs its defaults.
static OVERRIDES: OnceLock<[Option<OsString>; 2]> = OnceLock::new();

/// The directory of this test process.
fn dir() -> PathBuf {
    std::env::temp_dir().join(format!("oxinfer-test-{}", std::process::id()))
}

#[cfg(unix)]
extern "C" fn remove() {
    let _ = std::fs::remove_dir_all(dir());
}

extern "C" fn init() {
    let set = |name: &str, path: PathBuf| {
        let previous = std::env::var_os(name);
        if previous.is_none() {
            // SAFETY: before `main`, no other thread reads or writes the environment.
            unsafe { std::env::set_var(name, path) };
        }
        previous
    };
    if std::env::var_os("OXINFER_PROMPT_CACHE").is_none() {
        #[cfg(unix)]
        {
            unsafe extern "C" {
                fn atexit(f: extern "C" fn()) -> std::ffi::c_int;
            }
            // SAFETY: `remove` is a plain function that lives as long as the process.
            unsafe { atexit(remove) };
        }
    }
    let _ = OVERRIDES.set([
        set("OXINFER_PROMPT_CACHE", dir().join("prompt-cache")),
        set("OXINFER_KERNEL_CACHE", std::env::temp_dir().join("oxinfer-test-kernels")),
    ]);
    // A decode plan that finds no room on the device (another process holds the card) waits
    // 30 s for it and then fails the test saying so, instead of leaving its steps to the
    // host, whose replies are other bits than the device's (`gpu::decode::with_room`).
    if std::env::var_os("OXINFER_REQUIRE_PLAN_ROOM").is_none() {
        // SAFETY: as above.
        unsafe { std::env::set_var("OXINFER_REQUIRE_PLAN_ROOM", "30") };
    }
    // One date for the prompts of this process and of those it starts: read from the wall
    // clock at each prompt, a reply computed after midnight is a reply to another prompt
    // than the one of before it (`oxinfer::clock::prompt_time`).
    if std::env::var_os("OXINFER_PROMPT_TIME").is_none() {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
        // SAFETY: as above.
        unsafe { std::env::set_var("OXINFER_PROMPT_TIME", now.map_or(0, |d| d.as_secs()).to_string()) };
    }
}

/// Runs [`init`] when the test binary is loaded.
#[used]
#[cfg_attr(any(target_os = "linux", target_os = "android"), unsafe(link_section = ".init_array"))]
#[cfg_attr(any(target_os = "macos", target_os = "ios"), unsafe(link_section = "__DATA,__mod_init_func"))]
#[cfg_attr(windows, unsafe(link_section = ".CRT$XCU"))]
static INIT: extern "C" fn() = init;

/// Check the test process's cache locations. Defaults must be temporary,
/// and caller-supplied paths (including a disabled kernel cache) must survive.
#[allow(dead_code)]
pub fn checked_dirs() -> [PathBuf; 2] {
    let dirs = ["OXINFER_PROMPT_CACHE", "OXINFER_KERNEL_CACHE"]
        .map(|name| PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name} is not set"))));
    let tmp = std::env::temp_dir();
    for (path, previous) in dirs.iter().zip(OVERRIDES.get().expect("test cache initialization")) {
        match previous {
            Some(value) => assert_eq!(path.as_os_str(), value),
            None => assert!(path.starts_with(&tmp), "{path:?} outside {tmp:?}"),
        }
    }
    dirs
}
