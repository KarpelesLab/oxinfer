//! Synchronization common to the CUDA KV budget tests.
use oxinfer::{batch, engine::EnginePool};
use std::time::{Duration, Instant};

/// The first two requests both need to be decoding when their callbacks
/// pause. An uncontended request can enter a device chain and still own
/// the compute lock at the pause, preventing the second from ever starting.
/// Join before either prompt runs. The third request arrives independently.
pub fn pair(pool: &EnginePool, i: usize) -> Option<batch::Member> {
    if i >= 2 {
        return None;
    }
    let member = batch::join(pool.group(), 0);
    let start = Instant::now();
    while !batch::contended() {
        assert!(start.elapsed() < Duration::from_secs(30), "second KV holder did not join");
        std::thread::sleep(Duration::from_millis(1));
    }
    Some(member)
}
