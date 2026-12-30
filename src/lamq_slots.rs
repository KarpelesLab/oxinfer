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

/// Reserve room in each size group for a whole layer when possible.
/// Smaller caches still need space for a decode and its in-flight work.
/// If that too would exceed the budget, use uniform slots.
fn cold_slot_sizes(layers: impl Iterator<Item = impl Iterator<Item = usize>>, budget: usize, minimum: usize) -> Option<Vec<usize>> {
    let mut counts = std::collections::BTreeMap::<usize, (usize, usize)>::new();
    for layer in layers {
        let mut here = std::collections::BTreeMap::<usize, usize>::new();
        for bytes in layer {
            *here.entry(bytes.checked_next_multiple_of(4096)?).or_default() += 1;
        }
        for (size, n) in here {
            let (peak, total) = counts.entry(size).or_default();
            *peak = (*peak).max(n);
            *total += n;
        }
    }
    if counts.len() < 2 {
        return None;
    }
    let (mut reserve, mut all) = (0usize, 0usize);
    for (&size, &(peak, total)) in &counts {
        reserve = reserve.checked_add(size.checked_mul(peak)?)?;
        all = all.checked_add(size.checked_mul(total)?)?;
    }
    if reserve > budget {
        reserve = 0;
        for (&size, (peak, _)) in &mut counts {
            *peak = (*peak).min(minimum);
            reserve = reserve.checked_add(size.checked_mul(*peak)?)?;
        }
        // If most of the budget goes to the per-group minima, the
        // common layouts have too little room after rare ones take
        // their share. Keep a single eviction queue for tiny caches.
        if reserve > budget / 2 {
            return None;
        }
    }
    let extra = budget.min(all).checked_sub(reserve)?;
    let mut sizes = Vec::new();
    for (size, (peak, total)) in counts {
        let more = (extra as u128 * (total - peak) as u128 / (all - reserve).max(1) as u128) as usize;
        sizes.extend(std::iter::repeat_n(size, peak + more));
    }
    Some(sizes)
}

#[derive(Clone, Copy, Default)]
struct Slot {
    /// Slots in one group are interchangeable. Uniform caches have just group zero.
    group: usize,
    /// Byte offset in the Metal or CUDA cache.
    offset: usize,
    owner: Option<Key>,
    /// Actual use controls when the GPU can safely give up the slot.
    used: u64,
    /// Eviction priority may extend beyond the most recent use.
    priority: u64,
}

pub(crate) struct ExpertSlots {
    slots: Vec<Slot>,
    /// Number of slots per layout, including group zero for uniform slots.
    capacities: HashMap<usize, usize>,
    map: HashMap<Key, usize>,
    clock: u64,
    /// Last decode use and a rolling history per cold expert. Entries
    /// outlive eviction but are bounded by the pack's experts.
    recent: HashMap<Key, (u64, u32)>,
    /// Free slots (0), prompt scratch space (1), then reuse priority.
    by_use: BTreeSet<(usize, u64, usize)>,
}

impl ExpertSlots {
    fn new(n: usize) -> Self {
        Self::grouped(std::iter::repeat_n(0, n))
    }

    fn grouped(groups: impl Iterator<Item = usize>) -> Self {
        let slots: Vec<_> = groups.map(|group| Slot { group, ..Slot::default() }).collect();
        let mut capacities = HashMap::new();
        for slot in &slots {
            *capacities.entry(slot.group).or_default() += 1;
        }
        Self {
            capacities,
            by_use: slots.iter().enumerate().map(|(s, slot)| (slot.group, 0, s)).collect(),
            map: HashMap::with_capacity(slots.len()),
            slots,
            clock: 1,
            recent: HashMap::new(),
        }
    }

    /// Choose a compact layout if it holds at least as many experts as
    /// uniform slots and can fit a decode step. Both layouts reserve all
    /// slots before issuing reads or assigning device addresses.
    /// `minimum` is the floor for the entire cache. `per_group` counts
    /// experts that might be in use at once in a single size class.
    pub(crate) fn for_budget(
        layers: impl Iterator<Item = impl Iterator<Item = usize>>,
        budget: usize,
        slot: usize,
        minimum: usize,
        per_group: usize,
        count: usize,
    ) -> Option<(Self, usize)> {
        let n = (budget / slot.max(1)).max(minimum).min(count);
        let sizes = cold_slot_sizes(layers, budget, per_group);
        let mut slots = if let Some(sizes) = sizes.filter(|v| v.len() >= n || v.len() == count) {
            Self::grouped(sizes.into_iter())
        } else {
            Self::new(n)
        };
        let mut bytes = 0usize;
        for entry in &mut slots.slots {
            entry.offset = bytes;
            bytes = bytes.checked_add(if entry.group == 0 { slot } else { entry.group })?;
        }
        Some((slots, bytes))
    }

    pub(crate) fn offset(&self, slot: usize) -> usize {
        self.slots[slot].offset
    }

    pub(crate) fn mixed(&self) -> bool {
        self.slots.first().is_some_and(|s| s.group != 0)
    }

    fn group(&self, bytes: usize) -> Option<usize> {
        if self.mixed() {
            bytes.checked_next_multiple_of(4096)
        } else {
            Some(0)
        }
    }

    pub(crate) fn claim_bytes(&mut self, layer: usize, e: usize, bytes: usize, keep_previous: bool) -> Option<(usize, bool)> {
        self.claim_group((layer as u32, e as u32), self.group(bytes)?, keep_previous)
    }

    /// Keep experts in ascending order so the sums stay identical. A batch
    /// ends just before the first cold expert that would exceed its group's capacity.
    /// Resident experts (no cold bytes) need no slot.
    pub(crate) fn prompt_batches<'a>(
        cache: Option<&Self>,
        used: &'a [usize],
        cold_bytes: impl Fn(usize) -> Option<usize>,
    ) -> Option<Vec<&'a [usize]>> {
        let mut batches = Vec::new();
        let mut counts = HashMap::new();
        let mut start = 0;
        for (i, &e) in used.iter().enumerate() {
            let Some(bytes) = cold_bytes(e) else { continue };
            let slots = cache?;
            let group = slots.group(bytes)?;
            if counts.get(&group) == Some(slots.capacities.get(&group)?) {
                batches.push(&used[start..i]);
                counts.clear();
                start = i;
            }
            *counts.entry(group).or_default() += 1;
        }
        if start < used.len() {
            batches.push(&used[start..]);
        }
        Some(batches)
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
    #[cfg(test)]
    fn claim(&mut self, key: Key, keep_previous: bool) -> Option<(usize, bool)> {
        self.claim_group(key, 0, keep_previous)
    }

    /// Claim only a slot with the requested layout. Packed GPU caches group slots by byte
    /// length, so another group's eviction candidate may be too small for this expert.
    fn claim_group(&mut self, key: Key, group: usize, keep_previous: bool) -> Option<(usize, bool)> {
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
        if active.div_ceil(5) <= keep && self.mixed() {
            for (std::cmp::Reverse(count), _, s) in used {
                let extra = (count - 1).min(8) * layers;
                self.prioritize(s, self.slots[s].priority.max(self.clock + extra as u64));
            }
        }
    }

    /// Even when a decode step fits, its next routes can push out hot
    /// experts just before their layer runs. As in the CPU streamer, each
    /// pair of preceding visits in 32 passes earns one pass of priority,
    /// with the last three counted twice. Preserve a longer prompt bonus.
    /// Predictions never earn a bonus.
    pub(crate) fn decoded(&mut self, layer: usize, layers: usize, chosen: &[(u32, f32)]) {
        let pass = layers as u64;
        for &(e, _) in chosen {
            let key = (layer as u32, e);
            let Some(&s) = self.map.get(&key) else { continue };
            let (last, visits) = self.recent.entry(key).or_default();
            let age = ((self.clock - *last) / pass).clamp(1, u32::BITS as u64);
            *last = self.clock;
            *visits = visits.checked_shl(age as u32).unwrap_or(0) | 1;
            let past = *visits >> 1;
            let bonus = ((past.count_ones() + (past & 7).count_ones()) / 2).min(16);
            self.prioritize(s, self.slots[s].priority.max(self.clock + pass * u64::from(bonus)));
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
    fn mixed_slots_fit_the_budget_and_any_layer() {
        let sizes = |pages| {
            cold_slot_sizes(
                [[4095, 4095, 4097], [4095, 4097, 4097]].into_iter().map(|l| l.into_iter()),
                pages * 4096,
                2,
            )
        };
        assert_eq!(sizes(5), None);
        assert_eq!(sizes(6), Some(vec![4096, 4096, 8192, 8192]));
        assert_eq!(sizes(9), Some(vec![4096, 4096, 4096, 8192, 8192, 8192]));
        assert_eq!(sizes(20), sizes(9));
        for pages in 6..=9 {
            let sizes = sizes(pages).unwrap();
            assert!(sizes.iter().sum::<usize>() <= pages * 4096);
            for n in [4096, 8192] {
                assert!(sizes.iter().filter(|&&s| s == n).count() >= 2);
            }
        }
        assert_eq!(cold_slot_sizes(std::iter::once([4000, 4001].into_iter()), 8192, 2), None);
    }

    #[test]
    fn prompt_batches_fit_small_mixed_caches_without_reordering() {
        let layers = [[4096, 4096, 4096, 4096, 4096, 8192], [8192, 8192, 8192, 8192, 8192, 4096]];
        let (mut c, bytes) = ExpertSlots::for_budget(layers.into_iter().map(|l| l.into_iter()), 12 * 4096, 8192, 2, 2, 12).unwrap();
        assert!(c.mixed());
        assert_eq!((c.len(), bytes), (8, 12 * 4096));
        let used = [0, 1, 2, 3, 4, 5, 6];
        for (l, sizes) in layers.iter().enumerate() {
            let cold = |e: usize| e.checked_sub(1).map(|i| sizes[i]);
            let batches = ExpertSlots::prompt_batches(Some(&c), &used, cold).unwrap();
            assert_eq!(batches, [&used[..5], &used[5..]]);
            for batch in batches {
                c.advance();
                for &e in batch {
                    if let Some(n) = cold(e) {
                        assert!(c.claim_bytes(l, e, n, false).unwrap().1);
                    }
                }
            }
        }
        assert!(ExpertSlots::prompt_batches(None, &used, |_| Some(4096)).is_none());
        assert_eq!(ExpertSlots::prompt_batches(None, &used, |_| None).unwrap(), [&used[..]]);
        let uniform = ExpertSlots::new(3);
        let batches = ExpertSlots::prompt_batches(Some(&uniform), &used, |_| Some(4096)).unwrap();
        assert_eq!(batches, [&used[..3], &used[3..6], &used[6..]]);
    }

    #[test]
    fn synchronous_uploads_can_reserve_just_the_current_top_k_per_group() {
        // Two experts per step. Six slots in total, but no prediction
        // or previous layer to keep in each group for a synchronous copy.
        let build = |budget, group| {
            ExpertSlots::for_budget(
                [[4096; 8], [8192; 8]].into_iter().map(|l| l.into_iter()),
                budget,
                8192,
                6,
                group,
                16,
            )
            .unwrap()
        };
        let (mut c, bytes) = build(12 * 4096, 2);
        assert!(c.mixed());
        assert_eq!((c.len(), bytes), (8, 12 * 4096));
        for layer in 0..2 {
            for step in 0..4 {
                c.advance();
                for e in 2 * step..2 * step + 2 {
                    assert!(c.claim_bytes(layer, e, 4096 << layer, false).unwrap().1);
                }
            }
        }
        let (prefetch, _) = build(12 * 4096, 6);
        assert!(!prefetch.mixed());
        assert_eq!(prefetch.len(), 6);
        let (tiny, bytes) = build(0, 2);
        assert_eq!((tiny.len(), bytes), (6, 6 * 8192));
    }

    #[test]
    fn mixed_offsets_are_disjoint_and_protect_prefetches() {
        let fits = |pages: usize| {
            ExpertSlots::for_budget(
                [[4095, 4095, 4097], [4095, 4097, 4097]].into_iter().map(|l| l.into_iter()),
                pages * 4096,
                8192,
                2,
                2,
                6,
            )
            .unwrap()
        };
        let (small, bytes) = fits(3);
        assert!(!small.mixed());
        assert_eq!((small.len(), small.offset(1), bytes), (2, 8192, 16384));
        let (mut slots, bytes) = fits(6);
        assert!(slots.mixed());
        assert_eq!(bytes, 6 * 4096);
        assert_eq!((0..4).map(|i| slots.offset(i)).collect::<Vec<_>>(), [0, 4096, 8192, 16384]);
        slots.advance();
        slots.claim_bytes(0, 0, 4095, false).unwrap();
        slots.claim_bytes(0, 1, 4095, false).unwrap();
        slots.claim_bytes(0, 2, 4097, false).unwrap();
        slots.advance();
        assert_eq!(slots.claim_bytes(1, 0, 4095, true), None);
        assert_eq!(slots.claim_bytes(1, 1, 4097, true), Some((3, true)));
        assert_eq!(slots.claim_bytes(1, 0, 4095, false), Some((0, true)));
        assert_eq!(slots.claim_bytes(1, 1, 4097, false), Some((3, false)));
        assert_eq!(slots.claim_bytes(1, 2, 4097, false), Some((2, true)));
    }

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
        // Age the routes by a full history of 32 four-layer passes.
        for _ in 0..32 * 4 {
            c.advance();
        }
        c.decoded(0, 4, &[(0, 1.0)]);
        assert_eq!(c.recent[&(0, 0)].1, 1);
    }

    #[test]
    fn rolling_priority_preserves_hot_experts_even_when_one_step_fits() {
        let mut c = ExpertSlots::new(3);
        let chosen = &[(0, 1.0)];
        for i in 0..3 {
            c.advance();
            c.claim((0, 0), false).unwrap();
            c.decoded(0, 2, chosen);
            c.advance();
            c.claim((1, i), false).unwrap();
        }
        c.advance();
        c.claim((0, 1), false).unwrap();
        c.advance();
        c.claim((1, 3), false).unwrap();
        c.advance();
        assert!(!c.claim((0, 0), false).unwrap().1);
        for _ in 0..64 {
            c.advance();
        }
        let (slot, _) = c.claim((0, 0), false).unwrap();
        c.decoded(0, 2, chosen);
        assert_eq!(c.slots[slot].priority, c.clock);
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
