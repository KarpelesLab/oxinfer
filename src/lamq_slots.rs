//! Slot ownership shared by the CUDA and Metal cold-expert caches.
//! The buffers and the transfers stay with each backend.

use std::collections::{BTreeSet, HashMap};

type Key = (u32, u32);

pub(crate) struct ExpertSlots {
    owner: Vec<Option<Key>>,
    map: HashMap<Key, usize>,
    clock: u64,
    stamp: Vec<u64>,
    /// Free slots (0), prompt scratch space (1), then LRU. Break ties by slot.
    by_use: BTreeSet<(u64, usize)>,
}

impl ExpertSlots {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            owner: vec![None; n],
            map: HashMap::with_capacity(n),
            clock: 1,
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

    /// A prompt chunk can visit almost every cold expert, layer by layer.
    /// Plain LRU then evicts the next chunk's hits just before they are needed.
    /// Keep each layer's busiest experts at normal priority. Reuse the other
    /// slots first, leaving room for up to a layer (at most half the cache).
    /// Nothing is pinned. A decode hit restores normal LRU priority.
    pub(crate) fn finish_prompt(&mut self, layer: usize, layers: usize, by: &[Vec<(u32, f32)>]) {
        let scratch = by.len().min(self.len() / 2);
        let keep = (self.len() - scratch) / layers;
        if keep == 0 || keep >= by.len() {
            return;
        }
        let mut used: Vec<_> = by
            .iter()
            .enumerate()
            .filter(|(_, rows)| !rows.is_empty())
            .filter_map(|(e, rows)| {
                let &s = self.map.get(&(layer as u32, e as u32))?;
                Some((std::cmp::Reverse(rows.len()), e, s))
            })
            .collect();
        if used.len() > keep {
            used.select_nth_unstable(keep);
            for &(_, _, s) in &used[keep..] {
                self.mark(s, 1);
            }
        }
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
    fn prompts_keep_the_busiest_experts_across_layers() {
        let mut c = ExpertSlots::new(12);
        let by = [1, 1, 3, 1, 4, 1].map(|n| vec![(0, 1.0); n]);
        for layer in 0..3 {
            c.advance();
            for e in 0..6 {
                c.claim((layer, e), false).unwrap();
            }
            c.finish_prompt(layer as usize, 3, &by);
        }
        // Twelve slots leave six for scratch and two per layer for reuse.
        for layer in 0..3 {
            c.advance();
            c.protect(layer, 0..6);
            for e in 0..6 {
                let (_, read) = c.claim((layer as u32, e), false).unwrap();
                if e == 2 || e == 4 {
                    assert!(!read);
                }
            }
            c.finish_prompt(layer, 3, &by);
        }
        // Normal decode can still take the whole cache.
        c.advance();
        for e in 0..12 {
            assert!(c.claim((4, e), false).unwrap().1);
        }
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
