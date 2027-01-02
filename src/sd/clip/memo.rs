//! Small exact cache scoped to one set of immutable CLIP weights. A text
//! LoRA owns a different ClipText, so changing it also changes the cache.
use std::collections::VecDeque;
use std::sync::Mutex;

type Embeddings = (Vec<f32>, Vec<f32>);

#[derive(Clone, Copy, PartialEq)]
struct Mode {
    backend: Option<usize>,
    penultimate: bool,
    clip_skip: usize,
    exact: bool,
    exact_attention: bool,
}

struct Entry {
    mode: Mode,
    ids: Vec<u32>,
    embeddings: Embeddings,
}

#[derive(Default)]
pub(super) struct Memo {
    // None only remembers the public empty conditioning of guided SD.
    capacity: Option<usize>,
    recent: Mutex<VecDeque<Entry>>,
}

impl Memo {
    pub fn configure(&mut self, capacity: Option<usize>) {
        if self.capacity != capacity {
            self.capacity = capacity;
            self.recent.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    pub fn capacity(&self) -> Option<usize> {
        self.capacity
    }

    // Never hold the queue lock through the encode. Simultaneous misses may
    // duplicate work but cannot store duplicates or block unrelated prompts.
    pub fn encode(
        &self,
        ids: &[u32],
        empty: bool,
        penultimate: bool,
        clip_skip: usize,
        device_passes: bool,
        compute: impl FnOnce() -> (Embeddings, bool),
    ) -> Embeddings {
        let capacity = self.capacity.unwrap_or(usize::from(empty));
        if capacity == 0 || ids.len() > 512 {
            return compute().0;
        }
        let backend = crate::gpu::active().map(|b| std::ptr::from_ref(b).cast::<()>() as usize);
        if backend.is_some() && (!device_passes || crate::sd::ops::gpu_check::on()) {
            return compute().0;
        }
        let mode = Mode {
            backend,
            penultimate,
            clip_skip,
            exact: crate::gpu::exact(),
            exact_attention: crate::gpu::exact_attention(),
        };
        let matches = |e: &Entry| e.mode == mode && e.ids == ids;
        {
            let mut q = self.recent.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(i) = q.iter().position(matches) {
                let hit = q.remove(i).unwrap();
                let value = hit.embeddings.clone();
                q.push_back(hit);
                return value;
            }
        }
        let (embeddings, device) = compute();
        // A declined device pass may have run some layers on the host.
        // Retry on the next request instead of pinning a transient fallback.
        if device == backend.is_some() && embeddings.0.len() + embeddings.1.len() <= (1 << 18) {
            let mut q = self.recent.lock().unwrap_or_else(|e| e.into_inner());
            if !q.iter().any(matches) {
                if q.len() >= capacity {
                    q.pop_front();
                }
                q.push_back(Entry {
                    mode,
                    ids: ids.to_vec(),
                    embeddings: embeddings.clone(),
                });
            }
        }
        embeddings
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.recent.lock().unwrap().len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_only_the_empty_prompt_by_default_and_respect_lru_and_projection() {
        crate::gpu::on_cpu(|| {
            let mut memo = Memo::default();
            let encode = |m: &Memo, id: u32, pen: bool, x: f32| m.encode(&[id], id == 0, pen, 1, true, || ((vec![x], vec![]), false)).0[0];
            assert_eq!(encode(&memo, 1, false, 1.), 1.);
            assert_eq!(encode(&memo, 1, false, 2.), 2.);
            assert_eq!(memo.len(), 0);
            assert_eq!(encode(&memo, 0, false, 3.), 3.);
            assert_eq!(encode(&memo, 0, false, 4.), 3.);
            memo.configure(Some(2));
            assert_eq!(encode(&memo, 1, false, 1.), 1.);
            assert_eq!(encode(&memo, 1, true, 2.), 2.);
            assert_eq!(encode(&memo, 1, false, 3.), 1.);
            assert_eq!(encode(&memo, 2, false, 3.), 3.);
            assert_eq!(encode(&memo, 1, true, 4.), 4.);
            assert_eq!(memo.len(), 2);
            memo.configure(Some(0));
            assert_eq!(memo.len(), 0);
            assert_eq!(encode(&memo, 0, false, 5.), 5.);
            assert_eq!(encode(&memo, 0, false, 6.), 6.);
        });
    }
}
