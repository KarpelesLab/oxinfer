//! Monotonic time. `std::time::Instant` is unavailable on `wasm32-unknown-unknown` (it panics), so
//! there the host supplies a millisecond clock through the `host_now_ms` import. The same goes
//! for `std::time::SystemTime`: [`unix_time`] is the wall clock on every target.

/// The time since the Unix epoch. On `wasm32-unknown-unknown` it is the host's clock
/// (`performance.timeOrigin + performance.now()` in `web/src/lib/oxinfer.js`).
pub fn unix_time() -> std::time::Duration {
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        #[cfg(test)]
        let now = now + std::time::Duration::from_secs(LATER.with(|l| l.get()));
        now
    }
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    {
        web::unix_time()
    }
}

#[cfg(test)]
thread_local! {
    /// Seconds [`unix_time`] is ahead of the wall clock on this thread ([`later`]).
    static LATER: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// While the guard lives, [`unix_time`] is `secs` seconds ahead of the wall clock on this
/// thread: a test's change of date.
#[cfg(test)]
pub(crate) fn later(secs: u64) -> Later {
    Later(LATER.with(|l| l.replace(secs)))
}

/// See [`later`].
#[cfg(test)]
pub(crate) struct Later(u64);

#[cfg(test)]
impl Drop for Later {
    fn drop(&mut self) {
        LATER.with(|l| l.set(self.0));
    }
}

/// The time a prompt is dated with, in seconds since the Unix epoch: the day the default
/// system prompt gives (`tools::default_system_prompt`) and the day a chat template writes
/// in its system message (Llama 3's `Today Date`, Muse Glimmer's `Current date`).
///
/// Within [`prompt_dated`] it is the time given there: the day a conversation started on, so
/// that its later turns are rendered as its first one was and find their cache
/// (`Engine::chat` and the engine's other calls date each conversation so; the command line
/// dates a whole run). Otherwise [`today`].
pub fn prompt_time() -> i64 {
    DATED.with(|d| d.get()).unwrap_or_else(today)
}

/// The time a new conversation is dated with: the wall clock ([`unix_time`]), unless it is
/// pinned: by `OXINFER_PROMPT_TIME` (seconds since the epoch, read once), to give a request
/// the prompt, and so the reply, it had on another day; in the library's own tests, to the
/// time of the process' first prompt.
///
/// A test that compares two replies compares two prompts written at two times. Read from
/// the wall clock, they are two texts when the day changes between them: on December 20,
/// 2026 at 00:00:00 UTC a CI run's `a_reply_does_not_depend_on_what_its_session_held` found
/// Muse Glimmer's reply on a new session other than the one it had computed seconds before,
/// on December 19 (the runner's local time is UTC). `tests/isolate` sets the variable for
/// the integration tests and the processes they start.
pub fn today() -> i64 {
    static PINNED: std::sync::OnceLock<Option<i64>> = std::sync::OnceLock::new();
    let now = || unix_time().as_secs() as i64;
    let pinned = PINNED.get_or_init(|| pinned_prompt_time(std::env::var("OXINFER_PROMPT_TIME").ok().as_deref(), cfg!(test), now()));
    pinned.unwrap_or_else(now)
}

thread_local! {
    /// The time of the prompts rendered on this thread ([`prompt_dated`]).
    static DATED: std::cell::Cell<Option<i64>> = const { std::cell::Cell::new(None) };
}

/// While the guard lives, the prompts rendered on this thread are dated `secs`
/// ([`prompt_time`]): the date of the conversation they belong to. Within another one, this
/// one changes nothing: a conversation's date is given once, by the outermost caller (a part
/// of a conversation rendered on its own, an earlier turn, has the date of the whole).
pub fn prompt_dated(secs: i64) -> PromptDated {
    prompt_dated_with(|| secs)
}

/// An inner rendering inherits the outer date. Avoid hashing the conversation
/// again just to look up a date the outer caller already supplied.
pub(crate) fn prompt_dated_with(secs: impl FnOnce() -> i64) -> PromptDated {
    let outermost = DATED.with(|d| d.get().is_none().then(|| d.set(Some(secs()))).is_some());
    PromptDated(outermost, std::marker::PhantomData)
}

/// See [`prompt_dated`].
#[must_use = "the prompts are dated while the guard lives"]
pub struct PromptDated(bool, std::marker::PhantomData<*const ()>);

impl Drop for PromptDated {
    fn drop(&mut self) {
        if self.0 {
            DATED.with(|d| d.set(None));
        }
    }
}

/// The clock an engine dates its new conversations with (`EngineOptions::prompt_clock`, a
/// server's `ServerOptions::prompt_clock`): [`today`] by default, or a time of its own that
/// every copy of the clock sets and reads ([`PromptClock::at`]: a test's change of day, a
/// replay of another day's requests).
#[derive(Clone, Debug, Default)]
pub struct PromptClock(Option<std::sync::Arc<std::sync::atomic::AtomicI64>>);

impl PromptClock {
    /// A clock that stands at `secs` seconds since the Unix epoch until it is [set](Self::set).
    pub fn at(secs: i64) -> Self {
        Self(Some(std::sync::Arc::new(std::sync::atomic::AtomicI64::new(secs))))
    }

    /// Moves the clock, and its copies, to `secs` (a clock made by [`PromptClock::at`]; the
    /// default one follows [`today`] and stays as it is).
    pub fn set(&self, secs: i64) {
        if let Some(t) = &self.0 {
            t.store(secs, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The time a conversation that starts now is dated with.
    pub fn now(&self) -> i64 {
        match &self.0 {
            Some(t) => t.load(std::sync::atomic::Ordering::Relaxed),
            None => today(),
        }
    }
}

/// What pins [`prompt_time`] for the life of a process, read at `now`: the variable's value
/// (`env`: seconds since the epoch; anything else is no value), else `now` itself in the
/// library's tests (`test`), else nothing (the wall clock at each prompt).
fn pinned_prompt_time(env: Option<&str>, test: bool, now: i64) -> Option<i64> {
    env.and_then(|v| v.trim().parse().ok()).or(test.then_some(now))
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub use std::time::Instant;

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
pub use web::Instant;

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
mod web {
    use std::time::Duration;

    #[link(wasm_import_module = "env")]
    unsafe extern "C" {
        fn host_now_ms() -> f64;
    }

    #[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
    pub struct Instant(f64);

    pub fn unix_time() -> Duration {
        Duration::from_secs_f64((unsafe { host_now_ms() } / 1e3).max(0.0))
    }

    impl Instant {
        pub fn now() -> Self {
            Instant(unsafe { host_now_ms() })
        }
        pub fn elapsed(&self) -> Duration {
            Self::now().duration_since(*self)
        }
        pub fn duration_since(&self, earlier: Instant) -> Duration {
            Duration::from_secs_f64(((self.0 - earlier.0) / 1e3).max(0.0))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The time of a prompt is the variable's, else the first prompt's in the library's
    /// tests, else the wall clock's at each prompt; and in this process it does not follow
    /// the wall clock ([`later`] moves it on this thread only).
    #[test]
    fn prompt_time_is_pinned_by_the_variable_and_in_the_tests() {
        assert_eq!(pinned_prompt_time(Some("1800000000"), false, 5), Some(1_800_000_000));
        assert_eq!(pinned_prompt_time(Some(" 1800000000\n"), true, 5), Some(1_800_000_000));
        assert_eq!(pinned_prompt_time(Some("-86400"), false, 5), Some(-86400));
        for other in ["", "tomorrow", "2026-12-20", "1.5"] {
            assert_eq!(pinned_prompt_time(Some(other), false, 5), None, "{other:?}");
            assert_eq!(pinned_prompt_time(Some(other), true, 5), Some(5), "{other:?}");
        }
        assert_eq!(pinned_prompt_time(None, false, 5), None);
        assert_eq!(pinned_prompt_time(None, true, 5), Some(5));

        let (wall, prompt) = (unix_time().as_secs(), prompt_time());
        {
            let _two_days = later(2 * 86400);
            let ahead = unix_time().as_secs();
            assert!((wall + 2 * 86400..wall + 2 * 86400 + 60).contains(&ahead), "{wall} {ahead}");
            assert_eq!(std::thread::spawn(|| LATER.with(|l| l.get())).join().unwrap(), 0);
            assert_eq!(prompt_time(), prompt);
        }
        assert!(unix_time().as_secs() < wall + 60);
        assert_eq!(prompt_time(), prompt);
    }

    /// A conversation's date is the outermost one given on the thread, and a clock of its
    /// own is one for its copies.
    #[test]
    fn prompts_are_dated_by_the_outermost_caller() {
        let now = today();
        assert_eq!(prompt_time(), now);
        {
            let _a = prompt_dated(86400);
            assert_eq!(prompt_time(), 86400);
            {
                let _b = prompt_dated(5);
                assert_eq!(prompt_time(), 86400);
            }
            assert_eq!(prompt_time(), 86400);
            assert_eq!((today(), std::thread::spawn(prompt_time).join().unwrap()), (now, now));
        }
        assert_eq!(prompt_time(), now);
        let clock = PromptClock::at(7);
        let copy = clock.clone();
        copy.set(9);
        assert_eq!((clock.now(), PromptClock::default().now()), (9, now));
        PromptClock::default().set(3);
        assert_eq!(PromptClock::default().now(), now);
    }
}
