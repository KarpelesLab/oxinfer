//! A resident bank per expert projection. One slot per (token, chosen
//! expert). Gather in the gate/up kernel, then activate, project down and
//! reduce in the router's order without a host round trip.
use super::*;
use crate::ggml::GgmlType;
use crate::gpu::MoeAct;

type Pipeline = OnceLock<Option<H>>;

pub(super) struct Pipelines {
    grouped: [Pipeline; GgmlType::MXFP4 as usize + 1],
    projection: [Pipeline; GgmlType::MXFP4 as usize + 1],
    mix: Pipeline,
}
impl Default for Pipelines {
    fn default() -> Self {
        Self {
            grouped: std::array::from_fn(|_| OnceLock::new()),
            projection: std::array::from_fn(|_| OnceLock::new()),
            mix: OnceLock::new(),
        }
    }
}
impl Pipelines {
    pub(super) fn handles(&self) -> impl Iterator<Item = H> + '_ {
        self.projection
            .iter()
            .chain(&self.grouped)
            .chain([&self.mix])
            .filter_map(|slot| slot.get().copied().flatten())
    }
}

// A Bank can outlive the backend. The allocation keeps Core alive, and
// only that backend can use its pipeline (checked by Layer::matches).
struct Bank {
    weights: Allocation,
    pipeline: H,
    grouped: Option<H>,
    matrix: Push,
}
pub(super) struct Layer {
    gate: Bank,
    up: Option<Bank>,
    down: Bank,
    mix: H,
    count: usize,
    act: u32,
    limit: f32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Routed {
    matrix: Push,
    x0: u32,
    stride: u32,
    down: u32,
    list: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Mix {
    width: u32,
    offsets: u32,
    x0: u32,
    op: u32,
    limit: f32,
}
const _: () = assert!(size_of::<Routed>() <= size_of::<decode::Params>() && size_of::<Mix>() <= size_of::<decode::Params>());

impl VulkanBackend {
    // Lazy creation keeps device startup independent of these optional
    // shaders, including on drivers which fail to compile one of them.
    fn expert_pipeline(&self, slot: &Pipeline, code: &[u8], kind: Option<GgmlType>) -> Option<H> {
        *slot.get_or_init(|| {
            let module = self.shader_module(code).ok()?;
            let kind = kind.filter(|_| self.specialize).map(|k| k as u32);
            let result = match self.compile(module, kind) {
                Err(_) if kind.is_some() => self.compile(module, None),
                result => result,
            };
            unsafe { self.core.vk.vkDestroyShaderModule(self.core.dev, module, std::ptr::null()) };
            result.ok()
        })
    }

    fn expert_bank(&self, weights: &[WeightRef], rows: usize, cols: usize, row0: usize) -> Option<Bank> {
        use GgmlType::*;
        let WeightRef::Gguf(first) = weights.first()? else { return None };
        let kind = first.kind;
        let table = iq_grid(kind);
        let shader: &[u8] = match kind {
            _ if !table.is_empty() => include_bytes!("routed_iq.spv"),
            F32 | F16 | BF16 | Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q2_K | Q3_K | Q4_K | Q5_K | Q6_K | IQ4_NL | IQ4_XS | MXFP4 => {
                include_bytes!("routed_gguf.spv")
            }
            _ => return None,
        };
        if !cols.is_multiple_of(kind.block_size()) || rows / MV_ROWS > self.max_groups[0] as usize {
            return None;
        }
        let stride = (cols / kind.block_size()).checked_mul(kind.type_size())?;
        let bytes = rows.checked_mul(stride)?;
        let end = bytes.checked_mul(weights.len())?;
        let size = end.checked_add(table.len())?;
        if size > u32::MAX as usize || size as u64 > self.range_limit.min(self.alloc_limit) {
            return None;
        }
        let mut parts = Vec::with_capacity(weights.len() + 1);
        let mut interleaved = false;
        for (i, w) in weights.iter().enumerate() {
            let WeightRef::Gguf(m) = w else { return None };
            if m.kind != kind
                || m.block_scales.is_some()
                || (m.x4 && !crate::ggml::can_interleave(kind, rows, cols))
                || m.data.len() != bytes
                || (m.n_out, m.n_in) != (rows, cols)
            {
                return None;
            }
            interleaved |= m.x4;
            parts.push(((i * bytes) as u64, &m.data[..]));
        }
        parts.push((end as u64, table));
        let pipeline = self.expert_pipeline(&self.routed.projection[kind as usize], shader, Some(kind))?;
        let grouped_shader: &[u8] = if table.is_empty() {
            include_bytes!("grouped_gguf.spv")
        } else {
            include_bytes!("grouped_iq.spv")
        };
        let grouped = self.expert_pipeline(&self.routed.grouped[kind as usize], grouped_shader, Some(kind));
        let (usage, place) = if self.staged {
            (USAGE_STORAGE | USAGE_TRANSFER_DST, Place::Device)
        } else {
            (USAGE_STORAGE, Place::Shared)
        };
        let buf = self.core.create_buf(size as u64, usage, place, !self.staged, Some(VRAM_RESERVE))?;
        let allocation = Allocation {
            core: self.core.clone(),
            buf,
        };
        let upload = |parts: &[(u64, &[u8])]| {
            let mut st = self.st.lock().unwrap();
            self.fill(&mut st, &allocation.buf, parts).then_some(())
        };
        if interleaved {
            // Restore CPU-packed rows in one bounded window without
            // holding the queue lock while workers unpack them.
            let per_window = UPLOAD_STAGE as usize / stride / 4 * 4;
            if per_window == 0 {
                return None;
            }
            let mut plain = Vec::new();
            for (i, w) in weights.iter().enumerate() {
                let WeightRef::Gguf(m) = w else { unreachable!() };
                let start = i * bytes;
                if !m.x4 {
                    upload(&parts[i..=i])?;
                    continue;
                }
                for first in (0..rows).step_by(per_window) {
                    plain.resize((rows - first).min(per_window) * stride, 0);
                    crate::ggml::repack::restore_rows(m, first, &mut plain);
                    upload(&[((start + first * stride) as u64, &plain)])?;
                }
            }
            if !table.is_empty() {
                upload(&parts[weights.len()..])?;
            }
        } else {
            upload(&parts)?;
        }
        let matrix = Push {
            n_out: rows as u32,
            n_in: cols as u32,
            row0: row0 as u32,
            s_base: (end / 4) as u32,
            o_base: 0,
            gpr: stride as u32,
            gk: kind as u32,
        };
        Some(Bank {
            weights: allocation,
            pipeline,
            grouped,
            matrix,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn upload_experts(
        &self,
        gate: &[WeightRef],
        up: Option<&[WeightRef]>,
        down: &[WeightRef],
        h: usize,
        mi: usize,
        act: MoeAct,
    ) -> Option<DeviceWeight> {
        if !self.experts
            || !crate::gpu::moe_offload()
            || gate.is_empty()
            || gate.len() != down.len()
            || up.is_some_and(|u| u.len() != gate.len())
            || [h, mi]
                .into_iter()
                .any(|n| n == 0 || n > u32::MAX as usize / 2 || !n.is_multiple_of(32))
        {
            return None;
        }
        let (act, limit) = match act {
            MoeAct::Silu => (0, 0.),
            MoeAct::GeluTanh => (1, 0.),
            MoeAct::SiluClamp(l) if l.is_finite() && l > 0. => (2, l),
            _ => return None,
        };
        let mix = self.expert_pipeline(&self.routed.mix, include_bytes!("moe.spv"), None)?;
        Some(Box::new(Layer {
            count: gate.len(),
            gate: self.expert_bank(gate, if up.is_some() { mi } else { 2 * mi }, h, 0)?,
            up: match up {
                Some(u) => Some(self.expert_bank(u, mi, h, mi)?),
                None => None,
            },
            down: self.expert_bank(down, h, mi, 0)?,
            mix,
            act,
            limit,
        }))
    }
}

impl Layer {
    pub(super) fn matches(&self, be: &VulkanBackend, h: usize, mi: usize) -> bool {
        let p = self.down.matrix;
        (p.n_out as usize, p.n_in as usize) == (h, mi) && Arc::ptr_eq(&self.down.weights.core, &be.core)
    }

    pub(super) fn run(&self, be: &VulkanBackend, x: &[f32], routes: &[Vec<(usize, f32)>], y: &mut [f32]) -> bool {
        let h = self.down.matrix.n_out as usize;
        let mi = self.down.matrix.n_in as usize;
        let t = routes.len();
        let slots = routes.iter().map(Vec::len).sum::<usize>();
        if t == 0
            || slots == 0
            || slots.max(t) > be.max_groups[1] as usize
            || t > x.len() / h
            || t > y.len() / h
            || routes.iter().flatten().any(|&(e, _)| e >= self.count)
        {
            return false;
        }
        // Three words per routing slot, then a half-open slot range per
        // token. X and Y exchange roles between projections and epilogues.
        let offsets = 3 * slots;
        let list = offsets + t + 1;
        // One tiled projection covers 32 tokens of the same expert by
        // 64 output rows. On sparse routes filling the tile costs more
        // than doing the GEMVs. Keep joined decode rows on GEMV too.
        let width = 32;
        let grouped = crate::gpu::asked_rows(t) >= 24
            && slots >= 2 * self.count
            && h.is_multiple_of(64)
            && mi.is_multiple_of(64)
            && self.gate.grouped.is_some()
            && self.down.grouped.is_some()
            && self.up.as_ref().is_none_or(|b| b.grouped.is_some());
        let mut groups = 0;
        let mut group_list = Vec::new();
        if grouped {
            let mut next = vec![0usize; self.count];
            for &(e, _) in routes.iter().flatten() {
                next[e] += 1;
            }
            for n in &mut next {
                let start = groups * width;
                groups += (*n).div_ceil(width);
                *n = start;
            }
            group_list.resize(groups * width, u32::MAX);
            for (i, &(e, _)) in routes.iter().flatten().enumerate() {
                group_list[next[e]] = i as u32;
                next[e] += 1;
            }
        }
        let x0 = list + group_list.len();
        let count = t * h;
        let x_bytes = (x0 as u64 + (count as u64).max(slots as u64 * mi as u64)) * 4;
        let y_bytes = slots as u64 * h.max(2 * mi) as u64 * 4;
        if x_bytes.max(y_bytes) > be.range_limit.min(be.alloc_limit) {
            return false;
        }
        let mut meta = Vec::<u32>::with_capacity(x0);
        for (token, choices) in routes.iter().enumerate() {
            for &(expert, scale) in choices {
                meta.extend([expert as u32, token as u32, scale.to_bits()]);
            }
        }
        let mut first = 0;
        meta.push(first);
        for row in routes {
            first += row.len() as u32;
            meta.push(first);
        }
        meta.extend(group_list);
        let mut st = be.st.lock().unwrap();
        let t0 = Instant::now();
        let n_sets = if self.up.is_none() { 2 } else { 3 };
        // Only the route table and one [tokens, hidden] block cross the
        // bus. Never mirror the large per-expert scratch on a staged host.
        let host = if be.staged {
            [((x0 + count) * 4) as u64, 0]
        } else {
            [x_bytes, y_bytes]
        };
        let device = if be.staged { [x_bytes, y_bytes] } else { [0, 0] };
        if !be.ensure_sets(&mut st, n_sets) || !be.ensure_buffers(&mut st, host, device) {
            return false;
        }
        // SAFETY: the mapped X buffer has at least x0 + count words.
        // Both copies end before this submission can access them.
        unsafe {
            std::ptr::copy_nonoverlapping(meta.as_ptr(), st.xh.ptr.cast(), meta.len());
            std::ptr::copy_nonoverlapping(x.as_ptr(), st.xh.ptr.cast::<f32>().add(x0), count);
        }
        let (xb, yb) = if be.staged { (&st.xd, &st.yd) } else { (&st.xh, &st.yh) };
        let mut infos = Vec::with_capacity(n_sets * 3);
        for b in [&self.gate, &self.down].into_iter().chain(&self.up) {
            infos.extend([
                DescriptorBufferInfo {
                    buffer: b.weights.buf.buffer,
                    offset: 0,
                    range: b.weights.buf.size,
                },
                DescriptorBufferInfo {
                    buffer: xb.buffer,
                    offset: 0,
                    range: x_bytes,
                },
                DescriptorBufferInfo {
                    buffer: yb.buffer,
                    offset: 0,
                    range: y_bytes,
                },
            ]);
        }
        be.update_sets(&mut st, &infos);
        if !be.begin(&st) {
            return false;
        }
        let vk = &be.core.vk;
        let compute = (PIPELINE_STAGE_COMPUTE, ACCESS_SHADER_READ | ACCESS_SHADER_WRITE);
        if be.staged {
            let copy = BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: ((x0 + count) * 4) as u64,
            };
            unsafe { vk.vkCmdCopyBuffer(st.cmd, st.xh.buffer, st.xd.buffer, 1, &copy) };
            be.barrier(&st, (PIPELINE_STAGE_TRANSFER, ACCESS_TRANSFER_WRITE), compute);
        }
        let issue = |pipe: H, set: usize, params: *const c_void, size: usize, groups: usize, rows: usize| {
            // SAFETY: the caller supplies the complete, repr(C) push block
            // for this pipeline. Vulkan copies it before returning.
            unsafe {
                vk.vkCmdBindPipeline(st.cmd, BIND_POINT_COMPUTE, pipe);
                vk.vkCmdBindDescriptorSets(st.cmd, BIND_POINT_COMPUTE, be.layout, 0, 1, &st.sets[set], 0, std::ptr::null());
                vk.vkCmdPushConstants(st.cmd, be.layout, STAGE_COMPUTE, 0, size as u32, params);
                vk.vkCmdDispatch(st.cmd, groups as u32, rows as u32, 1);
            }
        };
        let matrix = |bank: &Bank, set: usize, down: bool| {
            let p = Routed {
                matrix: bank.matrix,
                x0: x0 as u32,
                stride: (if down { h } else { 2 * mi }) as u32,
                down: u32::from(down),
                list: list as u32,
            };
            issue(
                if grouped { bank.grouped.unwrap() } else { bank.pipeline },
                set,
                (&raw const p).cast(),
                size_of::<Routed>(),
                p.matrix.n_out as usize / if grouped { 64 } else { MV_ROWS },
                if grouped { groups } else { slots },
            );
        };
        let mix = |width: usize, rows: usize, op: u32| {
            let p = Mix {
                width: width as u32,
                offsets: offsets as u32,
                x0: x0 as u32,
                op,
                limit: self.limit,
            };
            issue(self.mix, 0, (&raw const p).cast(), size_of::<Mix>(), width.div_ceil(256), rows);
        };
        // Split projections write disjoint halves of each slot. Everything
        // after them reuses the previous stage's inputs as outputs.
        matrix(&self.gate, 0, false);
        if let Some(up) = &self.up {
            matrix(up, 2, false);
        }
        be.barrier(&st, compute, compute);
        mix(mi, slots, self.act);
        be.barrier(&st, compute, compute);
        matrix(&self.down, 1, true);
        be.barrier(&st, compute, compute);
        mix(h, t, 3);
        if be.staged {
            let copy = BufferCopy {
                src_offset: (x0 * 4) as u64,
                dst_offset: (x0 * 4) as u64,
                size: (count * 4) as u64,
            };
            be.barrier(&st, compute, (PIPELINE_STAGE_TRANSFER, ACCESS_TRANSFER_READ));
            unsafe { vk.vkCmdCopyBuffer(st.cmd, st.xd.buffer, st.xh.buffer, 1, &copy) };
        }
        let t1 = Instant::now();
        if !be.run(&st) {
            return false;
        }
        let t2 = Instant::now();
        // SAFETY: submission completed and this mapped range is still
        // exclusively held. A failed submission leaves y untouched.
        let result = unsafe { std::slice::from_raw_parts(st.xh.ptr.cast::<f32>().add(x0), count) };
        for (out, &add) in y.iter_mut().zip(result) {
            *out += add;
        }
        be.stats.calls.fetch_add(1, Ordering::Relaxed);
        be.stats.routed.fetch_add(1, Ordering::Relaxed);
        be.stats.copy_in_ns.fetch_add((t1 - t0).as_nanos() as u64, Ordering::Relaxed);
        be.stats.gpu_ns.fetch_add((t2 - t1).as_nanos() as u64, Ordering::Relaxed);
        be.stats.copy_out_ns.fetch_add(t2.elapsed().as_nanos() as u64, Ordering::Relaxed);
        true
    }
}
