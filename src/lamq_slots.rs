//! Slot ownership shared by the CUDA and Metal cold-expert caches.
//! The buffers and the transfers stay with each backend.

use std::collections::{BTreeSet, HashMap};

type Key = (u32, u32);

pub(crate) struct ExpertSlots {
    owner: Vec<Option<Key>>,
    map: HashMap<Key, usize>,
    clock: u64,
    stamp: Vec<u64>,
    /// Oldest first, then lowest slot number. Free slots have stamp zero.
    by_use: BTreeSet<(u64, usize)>,
}

impl ExpertSlots {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            owner: vec![None; n],
            map: HashMap::with_capacity(n),
            clock: 0,
            stamp: vec![0; n],
            by_use: (0..n).map(|s| (0, s)).collect(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.owner.len()
    }

    pub(crate) fn advance(&mut self) {
        self.clock += 1;
    }

    fn mark(&mut self, s: usize, time: u64) {
        if self.stamp[s] != time {
            self.by_use.remove(&(self.stamp[s], s));
            self.stamp[s] = time;
            self.by_use.insert((time, s));
        }
    }

    /// Mark a whole batch's hits before its first miss. Otherwise a miss can
    /// evict a later hit and force another read of the same expert.
    pub(crate) fn protect(&mut self, layer: usize, experts: impl Iterator<Item = usize>) {
        for e in experts {
            if let Some(&s) = self.map.get(&(layer as u32, e as u32)) {
                self.mark(s, self.clock);
            }
        }
    }

    /// Returns (slot, needs a read). The current pass owns its slots until
    /// the next advance. Metal prefetch also keeps the previous pass in flight.
    pub(crate) fn claim(&mut self, key: Key, keep_previous: bool) -> Option<(usize, bool)> {
        if let Some(&s) = self.map.get(&key) {
            self.mark(s, self.clock);
            return Some((s, false));
        }
        let &(time, s) = self.by_use.first()?;
        if time != 0 && time >= self.clock - u64::from(keep_previous) {
            return None;
        }
        if let Some(old) = self.owner[s].replace(key) {
            self.map.remove(&old);
        }
        self.map.insert(key, s);
        self.mark(s, self.clock);
        Some((s, true))
    }

    /// Failed reads or copies must never become cache hits.
    pub(crate) fn discard(&mut self, need: &[(usize, usize, usize)]) {
        for &(s, _, _) in need {
            if let Some(old) = self.owner[s].take() {
                self.map.remove(&old);
            }
            self.mark(s, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn early_miss_keeps_later_hits_and_the_in_flight_pass() {
        let mut c = ExpertSlots::new(4);
        assert_eq!(c.len(), 4);
        c.advance();
        for e in 1..=3 {
            assert_eq!(c.claim((0, e), false), Some((e as usize - 1, true)));
        }
        c.advance();
        assert_eq!(c.claim((1, 0), false), Some((3, true)));
        c.advance();
        c.protect(0, [0, 1, 2].into_iter());
        assert_eq!(c.claim((0, 0), true), Some((2, true)));
        assert_eq!(c.claim((0, 1), true), Some((0, false)));
        assert_eq!(c.claim((0, 2), true), Some((1, false)));
        assert_eq!(c.claim((0, 3), true), None);
        // Once the previous pass finishes, its slot is the only victim.
        assert_eq!(c.claim((0, 3), false), Some((3, true)));
        assert_eq!(c.claim((1, 0), false), None);
    }

    #[test]
    fn failed_transfers_release_every_claim() {
        let mut c = ExpertSlots::new(3);
        c.advance();
        for e in 0..3 {
            assert_eq!(c.claim((0, e), true), Some((e as usize, true)));
        }
        c.discard(&[(0, 0, 7), (2, 2, 7)]);
        assert_eq!(c.claim((0, 2), true), Some((0, true)));
        assert_eq!(c.claim((0, 0), true), Some((2, true)));
        assert_eq!(c.claim((0, 1), true), Some((1, false)));
    }
}
