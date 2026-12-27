//! `--profile` for LTX ([`set`]): each part of a run (the prompt's encoders, the transformer's
//! stages, the decoders), where its passes ran and how long it took, so that a run's log shows
//! which parts the device took. A part is what ran between two `begin`s on the thread that
//! runs the pipeline; the parts' code says at each place that has a device path whether it ran
//! there or on the host (`ran`). The record is the thread's own.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);

/// A part: its name, its device and host runs, its time.
struct Part {
    name: &'static str,
    device: usize,
    host: usize,
    secs: f64,
}

thread_local! {
    static COUNTS: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    static OPEN: Cell<Option<(&'static str, crate::clock::Instant)>> = const { Cell::new(None) };
    static PARTS: RefCell<Vec<Part>> = const { RefCell::new(Vec::new()) };
}

/// Turns the record on (the command line's `--profile`) or off. Process-wide; off by default.
pub fn set(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Says that a place with a device path ran on the device (`true`: a whole pass of the
/// accelerator's session) or on the host (its CPU path, whose matrix products may still go to
/// the device one by one).
pub(crate) fn ran(on_device: bool) {
    if on() {
        COUNTS.with(|c| {
            let (d, h) = c.get();
            c.set(if on_device { (d + 1, h) } else { (d, h + 1) });
        });
    }
}

/// Ends the part that is open, if any, and starts `name`.
pub(crate) fn begin(name: &'static str) {
    if on() {
        end();
        COUNTS.with(|c| c.set((0, 0)));
        OPEN.with(|o| o.set(Some((name, crate::clock::Instant::now()))));
    }
}

/// Ends the part that is open, if any.
pub(crate) fn end() {
    let Some((name, t0)) = OPEN.with(|o| o.take()) else {
        return;
    };
    let (device, host) = COUNTS.with(|c| c.replace((0, 0)));
    let secs = crate::clock::Instant::now().duration_since(t0).as_secs_f64();
    PARTS.with(|p| p.borrow_mut().push(Part { name, device, host, secs }));
}

/// The parts this thread recorded since its last report, one line each (empty when none), and
/// forgets them.
pub fn report() -> String {
    end();
    let gpu = crate::gpu::active().map_or("the GPU".to_string(), |b| b.name().to_string());
    let es = |n: usize| if n == 1 { "" } else { "es" };
    let mut s = String::new();
    for p in PARTS.with(|p| std::mem::take(&mut *p.borrow_mut())) {
        let at = match (p.device, p.host) {
            (0, 0) => "the host".to_string(),
            (0, h) => format!("the host ({h} pass{})", es(h)),
            (d, 0) => format!("{gpu} ({d} whole pass{})", es(d)),
            (d, h) => format!("{gpu} ({d} whole pass{}) and the host ({h})", es(d)),
        };
        s.push_str(&format!("  {:34} {:9.2} s  on {at}\n", p.name, p.secs));
    }
    s
}
