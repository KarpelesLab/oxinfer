//! Immutable factors use their own storage buffers. A single adapter can
//! exceed both the activation arena cap and maxStorageBufferRange.
use super::*;
use crate::gpu::decode::{LORA_CHUNK, LORA_MAX_RANK, lora_chunks};

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(super) struct Lora {
    up: u32,
    x: u32,
    y: u32,
    weight: u32,
    n: u32,
    rank: u32,
    chunks: u32,
    ids: u32,
    strengths: u32,
    gate: u32,
}
const _: () = assert!(size_of::<Lora>() <= size_of::<Params>() && LORA_CHUNK == 1024 && LORA_MAX_RANK <= 256);

impl Lora {
    pub(super) fn groups(&self) -> (u32, u32) {
        if self.up == 0 {
            (self.chunks, self.rank)
        } else {
            (self.n.div_ceil(256), 1)
        }
    }
}

#[derive(Default)]
pub(super) struct Factors {
    pub(super) buffers: Vec<Allocation>,
    pending: Vec<f32>,
}

impl Factors {
    // Group adjacent factors into a few allocations. Upload at most one
    // buffer at a time so a plan never needs a second host adapter copy.
    pub(super) fn flush(&mut self, be: &VulkanBackend) -> Option<()> {
        if self.pending.is_empty() {
            return Some(());
        }
        let dst = Allocation::new(be, self.pending.len())?;
        be.fill(&mut be.st.lock().unwrap(), &dst.buf, &[(0, bytes(&self.pending))])
            .then_some(())?;
        self.buffers.push(dst);
        self.pending.clear();
        Some(())
    }

    fn push(&mut self, be: &VulkanBackend, w: &[f32]) -> Option<(usize, u32)> {
        let limit = (be.range_limit.min(be.alloc_limit) / 4).min(16 << 20) as usize;
        if w.len() > limit {
            return None;
        }
        if self.pending.len() + w.len() > limit {
            self.flush(be)?;
        }
        let offset = self.pending.len() as u32;
        self.pending.extend_from_slice(w);
        Some((self.buffers.len(), offset))
    }
}

impl Builder<'_> {
    pub(super) fn lora(&mut self, op: &Op) -> Option<()> {
        let (w, x, y, n, rank, n_in) = match op {
            Op::LoraDown { a, x, u, r, n_in } => (a, x, u, *n_in, *r, *n_in),
            Op::LoraUp {
                bt, u, y, r, n_in, n_out, ..
            } => (bt, u, y, *n_out, *r, *n_in),
            _ => return None,
        };
        if self.be.pipelines[LORA_PIPELINE] == 0 || !(1..=LORA_MAX_RANK).contains(&rank) || w.len() != n.checked_mul(rank)? {
            return None;
        }
        let chunks = lora_chunks(n_in);
        let parts = chunks.checked_mul(rank)?;
        let mut p = Lora {
            n: n.try_into().ok()?,
            rank: rank as u32,
            chunks: chunks.try_into().ok()?,
            ..Default::default()
        };
        if let Op::LoraUp { scale, gate, .. } = op {
            if scale.len() != rank || scale.iter().any(|&id| id as usize >= self.n_strengths || id > 1 << 24) {
                return None;
            }
            p.up = 1;
            p.x = self.view(*x, parts)?;
            p.y = self.view(*y, n)?;
            p.gate = match gate {
                Some(v) => self.view(*v, 1)?,
                None => u32::MAX,
            };
            p.strengths = self.strengths;
            // Exactly representable in f32. IDs never change after planning.
            p.ids = self.add(rank, Some(&scale.iter().map(|&i| i as f32).collect::<Vec<_>>()))?;
        } else {
            p.x = self.view(*x, n)?;
            p.y = self.view(*y, parts)?;
        }
        let (gx, gy) = p.groups();
        if gx > self.be.max_groups[0] || gy > self.be.max_groups[1] {
            return None;
        }
        let (buffer, offset) = self.factors.push(self.be, w)?;
        p.weight = offset;
        self.ops.push(Command::Lora { p, buffer });
        self.nsets += 1;
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lora::{LoraDelta, unit_gain};
    use std::sync::atomic::Ordering;

    #[test]
    fn stacked_lora_changes_strength_without_replanning() {
        let (width, n, r) = (2069, 259, 3);
        let x: Vec<f32> = (0..width).map(|j| (j % 7) as f32 - 3.).collect();
        let a: Vec<f32> = (0..r * width).map(|i| (i % 13) as f32 - 6.).collect();
        let bt: Vec<f32> = (0..r * n).map(|i| (i % 17) as f32 - 8.).collect();
        let u: Vec<f32> = a
            .chunks_exact(width)
            .map(|row| row.iter().zip(&x).map(|(v, x)| v * x).sum())
            .collect();
        for be in super::super::super::tests::backends() {
            for gated in [false, true] {
                let mut graph = Graph::new();
                graph.n_input = width;
                graph.n_hidden = n;
                graph.input = graph.buf(width);
                graph.hidden = graph.buf(n);
                let partial = graph.buf(r * lora_chunks(width));
                let gains = [unit_gain(), unit_gain()];
                for gain in &gains {
                    let d = LoraDelta::fixed(vec![1.], &[1.], 1, 1, 1).with_gain(gain.clone());
                    graph.strength_id(d.strength_handle());
                }
                graph.ops.push(Op::Ew {
                    kind: Ew::Scale(1.),
                    a: graph.input,
                    b: None,
                    out: graph.hidden,
                    n,
                });
                graph.ops.push(Op::LoraDown {
                    a: (&a[..]).into(),
                    x: graph.input,
                    u: partial,
                    r,
                    n_in: width,
                });
                graph.ops.push(Op::LoraUp {
                    bt: (&bt[..]).into(),
                    scale: vec![0, 1, 0],
                    u: partial,
                    y: graph.hidden,
                    gate: gated.then(|| graph.input.at(3)),
                    r,
                    n_in: width,
                    n_out: n,
                });
                graph.head_from = graph.ops.len();
                let plan = Plan::new(&be, &graph).unwrap();
                assert_eq!(plan.factors.len(), 1);
                assert!(plan.device_bytes().unwrap().0 >= 4 * (a.len() + bt.len()));
                let mut slot = Slot(None);
                let mut out = vec![0.; n];
                for (pos, [g0, g1]) in [[1f32, 0.], [-0.5, 0.25], [0., 0.]].into_iter().enumerate() {
                    gains[0].store(g0.to_bits(), Ordering::Relaxed);
                    gains[1].store(g1.to_bits(), Ordering::Relaxed);
                    assert!(plan.step(
                        &mut slot,
                        Step {
                            pos,
                            t: 1,
                            x: &x,
                            x2: &[],
                            rope_cs: &[],
                            kv: &mut [],
                            states: &mut [],
                            hidden: &mut out,
                            logits: None,
                            params: None,
                            capture: None,
                            scratch: false,
                            states_kept: false
                        }
                    ));
                    for j in 0..n {
                        let delta: f32 = [g0, g1, g0].iter().enumerate().map(|(k, scale)| u[k] * scale * bt[k * n + j]).sum();
                        assert_eq!(out[j], x[j] + delta * if gated { 0.5 } else { 1. });
                    }
                }
                if let Op::LoraUp { scale, .. } = &mut graph.ops[2] {
                    scale[1] = 2;
                }
                assert!(Plan::new(&be, &graph).is_none());
            }
        }
    }
}
