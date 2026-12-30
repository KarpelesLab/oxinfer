//! Slot ownership shared by the CUDA and Metal cold-expert caches.
//! The buffers and the transfers stay with each backend.

use std::collections::{BTreeSet, HashMap};

type Key = (u32, u32);

/// One lease per plan, regardless of how many prompt or decode sessions
/// share it. Failed builds and dropped plans release their counts.
pub(crate) struct Allocation {
    store: std::sync::Weak<super::ColdStore>,
    size: super::DeviceCacheStats,
}

impl Allocation {
    pub(crate) fn new(store: &std::sync::Arc<super::ColdStore>, bytes: usize, slots: usize, preload: bool) -> Self {
        let size = super::DeviceCacheStats {
            bytes: bytes as u64,
            slots: slots as u64,
            preloaded: if preload { slots as u64 } else { 0 },
        };
        let mut total = store.device.lock().unwrap();
        total.bytes += size.bytes;
        total.slots += size.slots;
        total.preloaded += size.preloaded;
        Self {
            store: std::sync::Arc::downgrade(store),
            size,
        }
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if let Some(store) = self.store.upgrade() {
            let mut total = store.device.lock().unwrap_or_else(|e| e.into_inner());
            total.bytes -= self.size.bytes;
            total.slots -= self.size.slots;
            total.preloaded -= self.size.preloaded;
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Slot {
    /// Slots in one group are interchangeable. Uniform caches have just group zero.
    group: usize,
    owner: Option<Key>,
    /// Actual use controls when the GPU can safely give up the slot.
    used: u64,
    /// Eviction priority may extend beyond the most recent use.
    priority: u64,
}

pub(crate) struct ExpertSlots {
    slots: Vec<Slot>,
    map: HashMap<Key, usize>,
    clock: u64,
    /// For small caches only, last decode use and recent count by cold
    /// expert. Entries outlive eviction and are bounded by the pack's experts.
    recent: HashMap<Key, (u64, u8)>,
    /// Free slots (0), prompt scratch space (1), then reuse priority.
    by_use: BTreeSet<(usize, u64, usize)>,
}

impl ExpertSlots {
    pub(crate) fn new(n: usize) -> Self {
        Self::grouped(std::iter::repeat_n(0, n))
    }

    pub(crate) fn grouped(groups: impl Iterator<Item = usize>) -> Self {
        let slots: Vec<_> = groups.map(|group| Slot { group, ..Slot::default() }).collect();
        Self {
            by_use: slots.iter().enumerate().map(|(s, slot)| (slot.group, 0, s)).collect(),
            map: HashMap::with_capacity(slots.len()),
            slots,
            clock: 1,
            recent: HashMap::new(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn advance(&mut self) {
        self.clock += 1;
    }

    fn prioritize(&mut self, s: usize, priority: u64) {
        let slot = &mut self.slots[s];
        if slot.priority != priority {
            self.by_use.remove(&(slot.group, slot.priority, s));
            slot.priority = priority;
            self.by_use.insert((slot.group, priority, s));
        }
    }

    fn touch(&mut self, s: usize) {
        self.slots[s].used = self.clock;
        self.prioritize(s, self.slots[s].priority.max(self.clock));
    }

    /// Mark a whole batch's hits before its first miss. Otherwise a miss can
    /// evict a later hit and force another read of the same expert.
    pub(crate) fn protect(&mut self, layer: usize, experts: impl Iterator<Item = usize>) {
        for e in experts {
            if let Some(&s) = self.map.get(&(layer as u32, e as u32)) {
                self.touch(s);
            }
        }
    }

    /// Returns (slot, needs a read). The current pass owns its slots until
    /// the next advance. Metal prefetch also keeps the previous pass in flight.
    pub(crate) fn claim(&mut self, key: Key, keep_previous: bool) -> Option<(usize, bool)> {
        self.claim_group(key, 0, keep_previous)
    }

    /// Claim only a slot with the requested layout. Packed GPU caches group slots by byte
    /// length, so another group's eviction candidate may be too small for this expert.
    pub(crate) fn claim_group(&mut self, key: Key, group: usize, keep_previous: bool) -> Option<(usize, bool)> {
        if let Some(&s) = self.map.get(&key) {
            if self.slots[s].group != group {
                return None;
            }
            self.touch(s);
            return Some((s, false));
        }
        let keep = self.clock - u64::from(keep_previous);
        let &(_, _, s) = self
            .by_use
            .range((group, 0, 0)..=(group, u64::MAX, usize::MAX))
            .find(|&&(_, _, s)| self.slots[s].used < keep)?;
        if let Some(old) = self.slots[s].owner.replace(key) {
            self.map.remove(&old);
        }
        self.map.insert(key, s);
        self.slots[s].used = self.clock;
        self.prioritize(s, self.clock);
        Some((s, true))
    }

    /// A prompt chunk can visit almost every cold expert, layer by layer.
    /// Plain LRU then evicts the next chunk's hits just before they are needed.
    /// Keep each layer's busiest experts at normal priority. Reuse the other
    /// slots first, leaving room for up to a layer (at most half the cache).
    /// Nothing is pinned. A decode hit gives at least normal LRU priority.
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
        let active = used.len();
        if used.len() > keep {
            used.select_nth_unstable(keep);
            for &(_, _, s) in &used[keep..] {
                self.prioritize(s, 1);
            }
            used.truncate(keep);
        }
        // In mixed-size caches each group has fewer eviction candidates, and
        // some groups can be crowded even while others have spare slots. Give
        // the busiest entries up to eight extra passes within their own group.
        // In trace replays, retaining old priorities could crowd out new hits
        // if a layer could keep less than a fifth of its active experts.
        if active.div_ceil(5) <= keep && self.slots.first().is_some_and(|s| s.group != 0) {
            for (std::cmp::Reverse(count), _, s) in used {
                let extra = (count - 1).min(8) * layers;
                self.prioritize(s, self.slots[s].priority.max(self.clock + extra as u64));
            }
        }
    }

    /// A cache smaller than a decode step can cycle through every slot
    /// before reaching the same layer again. Give a repeated expert an extra
    /// pass of priority per recent use, up to eight. Halve the count for
    /// every four passes absent. Only actual routes count, not predictions.
    pub(crate) fn decoded(&mut self, layer: usize, layers: usize, chosen: &[(u32, f32)]) {
        if self.len() >= layers * chosen.len() {
            return;
        }
        let pass = layers as u64;
        for &(e, _) in chosen {
            let key = (layer as u32, e);
            let Some(&s) = self.map.get(&key) else { continue };
            let (last, count) = self.recent.entry(key).or_default();
            let periods = (self.clock - *last) / (4 * pass);
            let repeats = *count >> periods.min(7);
            *last = self.clock;
            *count = (repeats + 1).min(8);
            self.prioritize(s, self.clock + pass * u64::from(repeats));
        }
    }

    /// Failed reads or copies must never become cache hits.
    pub(crate) fn discard(&mut self, need: &[(usize, usize, usize)]) {
        for &(s, _, _) in need {
            if let Some(old) = self.slots[s].owner.take() {
                self.map.remove(&old);
            }
            self.slots[s].used = 0;
            self.prioritize(s, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_prompt_routes_break_a_tie_in_a_crowded_group() {
        let mut c = ExpertSlots::grouped([4, 4, 8, 8, 8, 8, 8, 8].into_iter());
        c.advance();
        c.claim_group((0, 0), 4, false).unwrap();
        c.claim_group((0, 1), 4, false).unwrap();
        let by = vec![vec![(0, 1.0); 5], vec![(0, 1.0)], vec![], vec![]];
        c.finish_prompt(0, 2, &by);
        c.advance();
        assert_eq!(c.claim_group((1, 2), 4, false), Some((1, true)));
        assert_eq!(c.claim_group((0, 0), 4, false), Some((0, false)));
        for _ in 0..20 {
            c.advance();
        }
        c.claim_group((1, 2), 4, false).unwrap();
        assert_eq!(c.claim_group((1, 3), 4, false), Some((0, true)));
    }

    #[test]
    fn groups_evict_only_their_own_slots() {
        let mut c = ExpertSlots::grouped([4, 8, 8].into_iter());
        c.advance();
        assert_eq!(c.claim_group((1, 2), 4, false), Some((0, true)));
        assert_eq!(c.claim_group((1, 2), 8, false), None);
        assert_eq!(c.claim_group((1, 3), 4, false), None);
        assert_eq!(c.claim_group((1, 4), 8, false), Some((1, true)));
        c.advance();
        assert_eq!(c.claim_group((1, 3), 4, false), Some((0, true)));
        assert_eq!(c.claim_group((1, 4), 8, false), Some((1, false)));
        c.discard(&[(0, 3, 4)]);
        assert_eq!(c.claim_group((1, 3), 4, false), Some((0, true)));
    }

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
    fn a_small_cache_keeps_frequent_routes_without_overwriting_active_slots() {
        let mut c = ExpertSlots::new(3);
        for _ in 0..2 {
            c.advance();
            c.claim((0, 0), false).unwrap();
            c.decoded(0, 4, &[(0, 1.0)]);
            for layer in 1..4 {
                c.advance();
                c.claim((layer, 0), false).unwrap();
            }
        }
        c.advance();
        assert!(!c.claim((0, 0), false).unwrap().1);
        // The previous layer and the current one are still protected, even
        // when their eviction order differs from their actual use.
        assert!(c.claim((0, 1), true).unwrap().1);
        assert!(c.claim((0, 2), true).is_none());
        assert!(c.claim((0, 2), false).unwrap().1);
        assert!(c.claim((0, 3), false).is_none());
        for _ in 0..32 {
            c.advance();
        }
        c.decoded(0, 4, &[(0, 1.0)]);
        assert_eq!(c.recent[&(0, 0)].1, 1);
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
