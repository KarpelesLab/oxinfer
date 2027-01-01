//! Single-token command buffers. A plan owns the immutable views of device
//! weights and a reusable activation arena. The backend submission lock covers
//! the arena as well as the command buffer. Each session has its own KV and recurrent state.
//! A failed submission leaves the authoritative host state untouched.

mod lora;
use super::*;
use crate::gpu::decode::{DecodePlan, Ew, Graph, LinMode, Op, Slot, SpareStates, Step, View};

// The push-constant block in decode.comp. All members are 32-bit scalars.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(super) struct Params {
    op: u32,
    pos: u32,
    cap: u32,
    x: u32,
    y: u32,
    w: u32,
    w2: u32,
    n: u32,
    flags: u32,
    nh: u32,
    nkv: u32,
    hd: u32,
    rot: u32,
    stride: u32,
    k_off: u32,
    v_off: u32,
    rope: u32,
    window: u32,
    eps: f32,
    scale: f32,
    pre: f32,
    mult: f32,
}

// A second shader uses its own (shorter) push-constant block. Offsets are
// floats in the activation arena except history, in a session's state buffer.
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Gdn {
    op: u32,
    x: u32,
    y: u32,
    w: u32,
    history: u32,
    dim: u32,
    nk: u32,
    nv: u32,
    z: u32,
    alpha: u32,
    beta: u32,
    decay: u32,
    bias: u32,
    flags: u32,
    eps: f32,
}
const _: () = assert!(size_of::<Gdn>() <= size_of::<Params>());

struct Block {
    at: usize,
    n: usize,
    assigned: bool,
}

// One allocation from a device heap. The arena also holds all small constants.
struct Allocation {
    core: Arc<Core>,
    buf: Buf,
}
// GPU access is serialized under VulkanBackend::st. Host writes finish before
// sharing an allocation. A completed submission's mapped data may be read
// while holding the queue lock or owning the buffer or session exclusively.
unsafe impl Send for Allocation {}
unsafe impl Sync for Allocation {}
impl Drop for Allocation {
    fn drop(&mut self) {
        self.core.destroy_buf(&mut self.buf);
    }
}
impl Allocation {
    fn new(be: &VulkanBackend, floats: usize) -> Option<Self> {
        let size = floats.checked_mul(4)? as u64;
        if size == 0 || size > be.range_limit.min(be.alloc_limit) || floats > u32::MAX as usize {
            return None;
        }
        let place = if be.staged { Place::Device } else { Place::Shared };
        let buf = be.core.create_buf(
            size,
            USAGE_TRANSFER_SRC | USAGE_TRANSFER_DST | USAGE_STORAGE,
            place,
            !be.staged,
            Some(VRAM_RESERVE),
        )?;
        Some(Self {
            core: be.core.clone(),
            buf,
        })
    }
}

#[derive(Clone, Copy, Default)]
struct Layer {
    nkv: usize,
    hd: usize,
    heads: usize,
    // Largest window of all readers. A single global reader requires
    // the entire prefix, even when other layers read only a suffix.
    bound: usize,
    written: bool,
}
impl Layer {
    // 32-bit words per K or V row. Half rows have an even head dimension.
    fn words(&self, half: bool) -> usize {
        (self.nkv * self.hd) >> usize::from(half)
    }
    fn cap(&self, cap: usize) -> usize {
        cap.min(self.bound)
    }
    fn size(&self, cap: usize, half: bool) -> Option<usize> {
        // Keys and values are followed by a scratch row for each query head.
        (2 * self.words(half) + self.heads).checked_mul(self.cap(cap))
    }
}

/// Preflight the whole cache before allocating any layer. Otherwise a session
/// that is just too large could allocate and discard most of it on every token.
/// The driver still checks each actual allocation, including alignment padding.
fn session_fits(layers: &[Layer], state_len: usize, cap: usize, half: bool, max_buffer: u64, room: Option<u64>) -> bool {
    let total = layers.iter().try_fold(state_len, |words, l| {
        let n = l.size(cap, half)?;
        if n > u32::MAX as usize || n as u64 * 4 > max_buffer {
            return None;
        }
        words.checked_add(n)
    });
    total
        .and_then(|n| n.checked_mul(4))
        .is_some_and(|bytes| room.is_none_or(|r| r >= (bytes as u64).saturating_add(VRAM_RESERVE)))
}

pub(crate) struct Session {
    owner: Arc<()>,
    // A fresh marker for every allocation, including growth and KV changes.
    bindings: Arc<()>,
    layers: Vec<Allocation>,
    history: Option<Allocation>,
    half: bool,
    cap: usize,
    bound: usize,
    len: usize,
}
impl Session {
    pub(crate) fn grows(&self, len: usize) -> bool {
        self.cap < len.min(self.bound)
    }
    pub(crate) fn bytes(&self) -> usize {
        self.layers.iter().chain(&self.history).map(|a| a.buf.size as usize).sum()
    }
}

enum Command {
    Lora { p: lora::Lora, buffer: usize },
    Recurrent { p: Gdn, gx: u32, gy: u32 },
    Gemv { weight: Arc<VkWeight>, x: u32, y: u32 },
    Compute { p: Params, layer: Option<usize>, groups: u32 },
}

pub(super) struct Plan<'a> {
    be: &'a VulkanBackend,
    owner: Arc<()>,
    arena: Allocation,
    factors: Vec<Allocation>,
    strengths: Vec<crate::lora::Strength>,
    strength_at: u32,
    layers: Vec<Layer>,
    states: Vec<Block>,
    ops: Vec<Command>,
    nsets: usize,
    state_len: usize,
    head_from: usize,
    x: u32,
    hidden: u32,
    n_input: usize,
    input2: Option<(u32, usize)>,
    n_hidden: usize,
    logits: Option<(u32, usize)>,
    rope: u32,
    rope_len: usize,
}

// Convert virtual views to checked absolute float offsets. Align every
// activation to 256 bytes (the Vulkan maximum SSBO offset alignment).
struct Builder<'a> {
    be: &'a VulkanBackend,
    views: Vec<(usize, usize)>,
    data: Vec<f32>,
    temp: [u32; 2],
    factors: lora::Factors,
    strengths: u32,
    n_strengths: usize,
    layers: Vec<Layer>,
    states: Vec<Block>,
    ops: Vec<Command>,
    nsets: usize,
}

impl Builder<'_> {
    fn view(&self, v: View, n: usize) -> Option<u32> {
        let &(at, size) = self.views.get(v.buf)?;
        (n > 0 && v.off.checked_add(n)? <= size).then_some(())?;
        (at + v.off).try_into().ok()
    }

    fn add(&mut self, n: usize, init: Option<&[f32]>) -> Option<u32> {
        let off = self.data.len();
        let end = off.checked_add(n)?;
        // Bound temporary host storage even if the binding limit is several GiB.
        if end > 64 << 20 || (end * 4) as u64 > self.be.range_limit.min(self.be.alloc_limit) {
            return None;
        }
        if let Some(w) = init {
            (w.len() == n).then_some(())?;
            self.data.extend_from_slice(w);
        } else {
            self.data.resize(end, 0.);
        }
        Some(off as u32)
    }

    fn compute(&mut self, p: Params, layer: Option<usize>, groups: usize) -> Option<()> {
        let groups = u32::try_from(groups).ok()?;
        if groups == 0 || groups > self.be.max_groups[0] || p.nh > self.be.max_groups[1] {
            return None;
        }
        self.ops.push(Command::Compute { p, layer, groups });
        self.nsets += 1;
        Some(())
    }

    fn gemv(&mut self, dev: &DeviceWeight, x: u32, y: u32, n_in: usize, n_out: usize) -> Option<()> {
        let weight = dev.downcast_ref::<Arc<VkWeight>>()?;
        (Arc::ptr_eq(&weight.core, &self.be.core)
            && weight.n_in == n_in
            && weight.n_out == n_out
            && x.is_multiple_of(64)
            && (x as usize + n_in <= y as usize || y as usize + n_out <= x as usize))
            .then_some(())?;
        self.nsets += weight.chunks.len();
        self.ops.push(Command::Gemv {
            weight: weight.clone(),
            x,
            y,
        });
        Some(())
    }

    fn element(&mut self, op: u32, x: u32, w: u32, y: u32, n: usize) -> Option<()> {
        self.compute(
            Params {
                op,
                x,
                y,
                w,
                n: n as u32,
                pre: 1.,
                mult: 1.,
                scale: 1.,
                ..Default::default()
            },
            None,
            n.div_ceil(256),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn rms(&mut self, x: View, out: View, w: &[f32], n: usize, eps: f32, scale: f32, add: bool) -> Option<()> {
        let p = Params {
            x: self.view(x, n)?,
            y: self.view(out, n)?,
            w: self.add(n, Some(w))?,
            n: n as u32,
            flags: 1 + 2 * u32::from(add),
            eps,
            scale,
            pre: 1.,
            ..Default::default()
        };
        self.compute(p, None, 1)
    }

    fn history(&mut self, index: usize, n: usize) -> Option<u32> {
        let block = self.states.get_mut(index)?;
        if block.n != n || block.assigned {
            return None;
        }
        block.assigned = true;
        Some(block.at as u32)
    }

    fn recurrent(&mut self, p: Gdn, gx: usize, gy: usize) -> Option<()> {
        if gx == 0 || gy == 0 || gx > self.be.max_groups[0] as usize || gy > self.be.max_groups[1] as usize {
            return None;
        }
        self.ops.push(Command::Recurrent {
            p,
            gx: gx as u32,
            gy: gy as u32,
        });
        self.nsets += 1;
        Some(())
    }

    fn rule(&mut self, r: &crate::gpu::decode::GdnRule) -> Option<()> {
        let (nk, nv) = (r.nk, r.nv);
        if r.hdk != 128 || r.hdv != 128 || nk == 0 || nv == 0 || nv > 65536 || !nv.is_multiple_of(nk) {
            return None;
        }
        let dim = nv * 128;
        let p = Gdn {
            op: 1,
            x: self.view(r.c, (2 * nk + nv) * 128)?,
            y: self.view(r.out, dim)?,
            w: self.add(128, Some(r.norm_w))?,
            history: self.history(r.state, dim * 128)?,
            dim: dim as u32,
            nk: nk as u32,
            nv: nv as u32,
            z: self.view(r.z, dim)?,
            alpha: self.view(r.a, nv)?,
            beta: self.view(r.b, nv)?,
            decay: self.add(nv, Some(r.decay_coef))?,
            bias: self.add(nv, Some(r.dt_bias))?,
            flags: u32::from(r.tiled) + 2 * u32::from(r.sigmoid_gate),
            eps: r.eps,
        };
        self.recurrent(p, 4, nv)?;
        self.recurrent(Gdn { op: 2, ..p }, dim.div_ceil(256), 1)
    }

    fn op(&mut self, op: &Op, ropes: &[(u32, usize)]) -> Option<()> {
        match *op {
            Op::LoraDown { .. } | Op::LoraUp { .. } => self.lora(op),
            Op::GdnConv {
                x,
                out,
                state,
                w,
                dim,
                kc: 4,
                bias: None,
            } => {
                let p = Gdn {
                    x: self.view(x, dim)?,
                    y: self.view(out, dim)?,
                    w: self.add(4 * dim, Some(w))?,
                    history: self.history(state, 3 * dim)?,
                    dim: dim as u32,
                    ..Default::default()
                };
                self.recurrent(p, dim.div_ceil(256), 1)
            }
            Op::GdnRule(ref r) => self.rule(r),
            Op::Norm {
                x,
                out,
                ref w,
                pre,
                n,
                rows,
                x_stride,
                out_stride,
                eps,
                add,
            } => {
                if rows == 0 || rows > 1 && (x_stride < n || out_stride < n) {
                    return None;
                }
                let width = |stride: usize| (rows - 1).checked_mul(stride)?.checked_add(n);
                let weights = w.as_deref();
                let weight_stride = match weights {
                    Some(w) if w.len() != n => {
                        (w.len() == n.checked_mul(rows)?).then_some(())?;
                        n
                    }
                    _ => 0,
                };
                let p = Params {
                    x: self.view(x, width(x_stride)?)?,
                    y: self.view(out, width(out_stride)?)?,
                    n: n as u32,
                    eps,
                    pre,
                    scale: 1.,
                    flags: u32::from(weights.is_some()) + 2 * u32::from(add),
                    w: if let Some(w) = weights { self.add(w.len(), Some(w))? } else { 0 },
                    v_off: weight_stride as u32,
                    stride: x_stride as u32,
                    k_off: out_stride as u32,
                    ..Default::default()
                };
                self.compute(p, None, rows)
            }
            Op::AddNorm {
                x,
                y,
                ref wy,
                scale,
                next,
                n,
                eps,
            } => {
                self.rms(y, x, wy, n, eps, scale, true)?;
                if let Some((out, w)) = next {
                    self.rms(x, out, w, n, eps, 1., false)?;
                }
                Some(())
            }
            Op::Linear {
                dev,
                ref w2,
                n_in,
                n_out,
                x,
                y,
                mode,
                ..
            } => {
                let x = self.view(x, n_in)?;
                let y = self.view(y, n_out)?;
                let [a, b] = self.temp;
                match (mode, w2) {
                    (LinMode::Store, None) => self.gemv(dev, x, y, n_in, n_out),
                    (LinMode::Add, None) => {
                        self.gemv(dev, x, a, n_in, n_out)?;
                        self.element(1, a, y, y, n_out)
                    }
                    (LinMode::SiluPair | LinMode::GeluPair, Some((_, other))) => {
                        self.gemv(dev, x, a, n_in, n_out)?;
                        self.gemv(other, x, b, n_in, n_out)?;
                        self.element(if mode == LinMode::SiluPair { 2 } else { 3 }, a, b, y, n_out)
                    }
                    _ => None,
                }
            }
            Op::Glu { g, u, out, n, gelu } => {
                self.element(if gelu { 3 } else { 2 }, self.view(g, n)?, self.view(u, n)?, self.view(out, n)?, n)
            }
            Op::Ew { kind, a, b, out, n } => {
                let mut p = Params {
                    x: self.view(a, n)?,
                    y: self.view(out, n)?,
                    n: n as u32,
                    ..Default::default()
                };
                match kind {
                    Ew::Combine { sa, sb, s } => {
                        p.op = 1;
                        p.pre = sa;
                        p.mult = sb;
                        p.scale = s;
                        p.w = self.view(b?, n)?;
                    }
                    Ew::Softcap(s) if s > 0. => {
                        p.op = 4;
                        p.scale = s;
                    }
                    Ew::Scale(s) => {
                        p.op = 5;
                        p.scale = s;
                    }
                    _ => return None,
                }
                self.compute(p, None, n.div_ceil(256))
            }
            Op::QkRope {
                qkv,
                q_out,
                kv,
                nh,
                nkv,
                hd,
                half_rot,
                q_stride,
                k_off,
                v_off,
                interleaved,
                q_norm,
                k_norm,
                eps,
                rope,
                v_norm,
                v_from_k,
            } => {
                let l = self.layers.get_mut(kv)?;
                // Gemma 4 layers can consume an earlier layer's keys and values.
                // Such a layer has only query heads in the rotary projection.
                if l.hd != hd
                    || (nkv == 0 && !l.written)
                    || (nkv > 0 && (l.written || l.nkv != nkv))
                    || nh == 0
                    || nh > 65536
                    || q_stride < hd
                    || half_rot > hd / 2
                {
                    return None;
                }
                l.written = true;
                let &(table, half) = ropes.get(rope)?;
                if half != half_rot {
                    return None;
                }
                let mut width = (nh - 1).checked_mul(q_stride)?.checked_add(hd)?;
                if nkv > 0 {
                    width = width.max(k_off.checked_add(nkv * hd)?);
                    if !v_from_k {
                        width = width.max(v_off.checked_add(nkv * hd)?);
                    }
                }
                let x = self.view(qkv, width)?;
                let y = self.view(q_out, nh * hd)?;
                if x as usize + width > y as usize && y as usize + nh * hd > x as usize {
                    return None;
                }
                let p = Params {
                    op: 6,
                    x,
                    y,
                    nh: nh as u32,
                    nkv: nkv as u32,
                    hd: hd as u32,
                    rot: half_rot as u32,
                    stride: q_stride as u32,
                    k_off: k_off as u32,
                    v_off: v_off as u32,
                    rope: table,
                    eps,
                    flags: u32::from(q_norm.is_some())
                        + 2 * u32::from(k_norm.is_some())
                        + 4 * u32::from(v_norm)
                        + 8 * u32::from(v_from_k)
                        + 16 * u32::from(interleaved),
                    w: if let Some(w) = q_norm { self.add(hd, Some(w))? } else { 0 },
                    w2: if let Some(w) = k_norm { self.add(hd, Some(w))? } else { 0 },
                    ..Default::default()
                };
                self.compute(p, Some(kv), nh + 2 * nkv)
            }
            Op::Attend {
                q,
                out,
                kv,
                nh,
                nkv,
                hd,
                scale,
                window,
                gate,
                block: None,
            } => {
                let l = self.layers.get_mut(kv)?;
                if (l.nkv, l.hd) != (nkv, hd) || !l.written || nh == 0 || nh > 65536 || !nh.is_multiple_of(nkv) || window == Some(0) {
                    return None;
                }
                l.heads = l.heads.max(nh);
                // A power of two lets the shader wrap with a mask.
                let bound = window.and_then(usize::checked_next_power_of_two).unwrap_or(usize::MAX);
                l.bound = l.bound.max(bound);
                let mut p = Params {
                    x: self.view(q, nh * hd)?,
                    y: self.view(out, nh * hd)?,
                    nh: nh as u32,
                    nkv: nkv as u32,
                    hd: hd as u32,
                    scale,
                    window: window.unwrap_or(0).min(u32::MAX as usize) as u32,
                    ..Default::default()
                };
                if let Some((g, s)) = gate {
                    p.flags = 1;
                    p.stride = s as u32;
                    p.w = self.view(g, (nh - 1).checked_mul(s)?.checked_add(hd)?)?;
                }
                for op in 7..=9 {
                    p.op = op;
                    self.compute(p, Some(kv), if op == 9 { hd.div_ceil(32) } else { 1 })?;
                }
                Some(())
            }
            _ => None,
        }
    }
}

impl<'a> Plan<'a> {
    pub(super) fn new(be: &'a VulkanBackend, g: &Graph) -> Option<Self> {
        if g.card
            || g.gate.is_some()
            || g.params.is_some()
            || g.capture.is_some()
            || !g.states.is_empty() && be.pipelines[GDN_PIPELINE] == 0
            || g.head_from == 0
            || g.head_from > g.ops.len()
            || be.pipelines[STEP_PIPELINE..GDN_PIPELINE].contains(&0)
        {
            return None;
        }
        let mut b = Builder {
            be,
            views: Vec::new(),
            data: Vec::new(),
            temp: [0; 2],
            factors: Default::default(),
            strengths: 0,
            n_strengths: g.strengths.len(),
            layers: Vec::new(),
            states: Vec::new(),
            ops: Vec::new(),
            nsets: 0,
        };
        let mut state_len = 0usize;
        for &n in &g.states {
            b.states.push(Block {
                at: state_len,
                n,
                assigned: false,
            });
            state_len = state_len.checked_add(n)?;
            if state_len > u32::MAX as usize || state_len as u64 * 4 > be.range_limit.min(be.alloc_limit) {
                return None;
            }
        }
        for &(nkv, hd) in &g.kv {
            if !(1..=512).contains(&hd) || !(1..=65536).contains(&nkv) {
                return None;
            }
            b.layers.push(Layer {
                nkv,
                hd,
                ..Default::default()
            });
        }
        for &len in &g.bufs {
            let offset = b.add(len.checked_next_multiple_of(64)?, None)?;
            b.views.push((offset as usize, len));
        }
        let n_input = if g.n_input == 0 { g.n_hidden } else { g.n_input };
        let x = b.view(g.input, n_input)?;
        let input2 = match g.input2 {
            Some((v, n)) => Some((b.view(v, n)?, n)),
            None => None,
        };
        let hidden = b.view(g.hidden, g.n_hidden)?;
        let logits = match g.logits {
            Some((v, n)) => Some((b.view(v, n)?, n)),
            None => None,
        };
        let wide = g
            .ops
            .iter()
            .filter_map(|op| match op {
                Op::Linear { mode, n_out, .. } if *mode != LinMode::Store => Some(*n_out),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        b.temp = [b.add(wide, None)?, b.add(wide, None)?];
        let rope = b.data.len() as u32;
        let mut ropes = Vec::new();
        for &half in &g.rope_halves {
            ropes.push((b.add(half.checked_mul(2)?, None)?, half));
        }
        let rope_len = b.data.len() - rope as usize;
        b.strengths = b.add(g.strengths.len(), None)?;
        let mut head_from = 0;
        for (i, op) in g.ops.iter().enumerate() {
            if i >= g.head_from && matches!(op, Op::QkRope { .. } | Op::Attend { .. } | Op::GdnConv { .. } | Op::GdnRule(_)) {
                return None;
            }
            b.op(op, &ropes)?;
            if i + 1 == g.head_from {
                head_from = b.ops.len();
            }
        }
        if b.layers.iter().any(|l| !l.written || l.heads == 0) || b.states.iter().any(|s| !s.assigned) {
            return None;
        }
        b.factors.flush(be)?;
        let arena = Allocation::new(be, b.data.len())?;
        if !be.fill(&mut be.st.lock().unwrap(), &arena.buf, &[(0, bytes(&b.data))]) {
            return None;
        }
        if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
            eprintln!(
                "vulkan decode: {} commands, {} KV layers, {} arena bytes",
                b.ops.len(),
                b.layers.len(),
                arena.buf.size
            );
        }
        Some(Self {
            be,
            owner: Arc::new(()),
            arena,
            factors: b.factors.buffers,
            strengths: g.strengths.clone(),
            strength_at: b.strengths,
            layers: b.layers,
            states: b.states,
            state_len,
            ops: b.ops,
            nsets: b.nsets,
            head_from,
            x,
            hidden,
            n_input,
            input2,
            n_hidden: g.n_hidden,
            logits,
            rope,
            rope_len,
        })
    }

    fn session<'s>(&self, slot: &'s mut Slot, len: usize, half: bool) -> Option<&'s mut Session> {
        let reuse = slot
            .0
            .as_ref()
            .and_then(|s| s.downcast_ref::<Session>())
            .is_some_and(|s| Arc::ptr_eq(&s.owner, &self.owner) && s.half == half && !s.grows(len));
        if !reuse {
            // Release the old copy first. The host holds all committed rows.
            slot.0 = None;
            let cap = len.max(64).checked_next_power_of_two()?;
            // The arena and session buffers have the same usage and placement.
            let core = &self.be.core;
            let free = core.max_allocs.saturating_sub(core.allocs.load(Ordering::Relaxed));
            if self.layers.len() + usize::from(self.state_len > 0) > free as usize
                || !session_fits(
                    &self.layers,
                    self.state_len,
                    cap,
                    half,
                    self.be.range_limit.min(self.be.alloc_limit),
                    core.heap_room(self.arena.buf.memory_type),
                )
            {
                return None;
            }
            let layers = self
                .layers
                .iter()
                .map(|l| Allocation::new(self.be, l.size(cap, half)?))
                .collect::<Option<_>>()?;
            slot.0 = Some(Box::new(Session {
                owner: self.owner.clone(),
                bindings: Arc::new(()),
                half,
                layers,
                history: if self.state_len > 0 {
                    Some(Allocation::new(self.be, self.state_len)?)
                } else {
                    None
                },
                cap,
                bound: self.layers.iter().map(|l| l.bound).max().unwrap_or(0),
                len: 0,
            }));
            if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                eprintln!("vulkan decode: session allocated {} bytes at {len} tokens", slot.bytes());
            }
        }
        slot.0.as_mut()?.downcast_mut()
    }

    fn descriptors(&self, ops: &[Command], session: &Session) -> Vec<DescriptorBufferInfo> {
        let a = &self.arena.buf;
        let all = |b: &Buf| DescriptorBufferInfo {
            buffer: b.buffer,
            offset: 0,
            range: b.size,
        };
        let mut infos = Vec::with_capacity(self.nsets * 3);
        for op in ops {
            match op {
                Command::Gemv { weight, x, .. } => {
                    for c in &weight.chunks {
                        infos.push(all(&c.buf));
                        infos.push(DescriptorBufferInfo {
                            buffer: a.buffer,
                            offset: u64::from(*x) * 4,
                            range: weight.n_in as u64 * 4,
                        });
                        infos.push(all(a));
                    }
                }
                Command::Lora { buffer, .. } => {
                    infos.push(all(a));
                    infos.push(all(&self.factors[*buffer].buf));
                    infos.push(all(a));
                }
                Command::Recurrent { .. } => {
                    infos.push(all(a));
                    infos.push(all(&session.history.as_ref().unwrap().buf));
                    infos.push(all(a));
                }
                Command::Compute { layer, .. } => {
                    infos.push(all(a));
                    infos.push(all(layer.map_or(a, |i| &session.layers[i].buf)));
                    infos.push(all(a));
                }
            }
        }
        infos
    }

    fn record(&self, st: &State, ops: &[Command], pos: u32, session: &Session) {
        let cap = session.cap as u32;
        let pipeline = STEP_PIPELINE + usize::from(session.half);
        let be = self.be;
        let vk = &be.core.vk;
        let mut set = 0;
        let mut launch = |params: *const c_void, size: usize, gx: u32, gy: u32| {
            // SAFETY: each dispatch was assigned a descriptor set in the same order.
            // Push data points at a repr(C) block for the bound shader.
            unsafe {
                vk.vkCmdBindDescriptorSets(st.cmd, BIND_POINT_COMPUTE, be.layout, 0, 1, &st.sets[set], 0, std::ptr::null());
                vk.vkCmdPushConstants(st.cmd, be.layout, STAGE_COMPUTE, 0, size as u32, params);
                vk.vkCmdDispatch(st.cmd, gx, gy, 1);
            }
            set += 1;
        };
        for op in ops {
            match op {
                Command::Gemv { weight: w, y, .. } => {
                    unsafe {
                        vk.vkCmdBindPipeline(st.cmd, BIND_POINT_COMPUTE, be.pipelines[w.fmt * 2 + 1]);
                    }
                    for c in &w.chunks {
                        let push = Push {
                            n_in: w.n_in as u32,
                            n_out: w.n_out as u32,
                            row0: *y + c.row0 as u32,
                            s_base: (c.s_off / 4) as u32,
                            o_base: (c.o_off / 4) as u32,
                            gpr: w.gpr,
                            gk: w.gk,
                        };
                        launch((&raw const push).cast(), size_of::<Push>(), (c.rows / MV_ROWS) as u32, 1);
                    }
                }
                Command::Lora { p, .. } => {
                    unsafe {
                        vk.vkCmdBindPipeline(st.cmd, BIND_POINT_COMPUTE, be.pipelines[LORA_PIPELINE]);
                    }
                    let (gx, gy) = p.groups();
                    launch((p as *const lora::Lora).cast(), size_of::<lora::Lora>(), gx, gy);
                }
                Command::Recurrent { p, gx, gy } => {
                    unsafe {
                        vk.vkCmdBindPipeline(st.cmd, BIND_POINT_COMPUTE, be.pipelines[GDN_PIPELINE]);
                    }
                    launch((p as *const Gdn).cast(), size_of::<Gdn>(), *gx, *gy);
                }
                Command::Compute { p, groups, layer } => {
                    unsafe {
                        vk.vkCmdBindPipeline(st.cmd, BIND_POINT_COMPUTE, be.pipelines[pipeline]);
                    }
                    let cap = layer.map_or(cap, |i| self.layers[i].cap(cap as usize) as u32);
                    let params = Params { pos, cap, ..*p };
                    let n = if p.window == 0 { pos + 1 } else { p.window.min(pos + 1) };
                    let gx = if p.op == 7 { n.div_ceil(32) } else { *groups };
                    let gy = if p.op >= 7 { p.nh } else { 1 };
                    launch((&raw const params).cast(), size_of::<Params>(), gx, gy);
                }
            }
            be.barrier(
                st,
                (PIPELINE_STAGE_COMPUTE, ACCESS_SHADER_WRITE),
                (PIPELINE_STAGE_COMPUTE, ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
            );
        }
    }
}

// Staging transfers copy complete 32-bit words. View half rows as bytes
// during upload because the source only guarantees two-byte alignment.
fn bytes(v: &[f32]) -> &[u8] {
    // SAFETY: f32 has no uninitialized bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}
fn kv_bytes(cache: &crate::model::LayerCache) -> (&[u8], &[u8]) {
    if cache.is_half() {
        fn raw(v: &[half::f16]) -> &[u8] {
            // SAFETY: f16 is a transparent u16.
            unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
        }
        let (k, v) = cache.data_half();
        (raw(k), raw(v))
    } else {
        let (k, v) = cache.data();
        (bytes(k), bytes(v))
    }
}
fn half_row(words: &[f32]) -> &[half::f16] {
    // SAFETY: f32 words are at least as aligned as f16 and every
    // 16-bit pattern is a valid half. The staging copy is complete.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 2) }
}

fn copy(vk: &Vk, cmd: Ptr, from: H, to: H, src: usize, dst: usize, n: usize) {
    if n == 0 {
        return;
    }
    let region = BufferCopy {
        src_offset: src as u64 * 4,
        dst_offset: dst as u64 * 4,
        size: n as u64 * 4,
    };
    unsafe { vk.vkCmdCopyBuffer(cmd, from, to, 1, &region) }
}

/// Host-coherent mapped transfer destination. Each state owns a disjoint
/// page-aligned range. Copies of the session clone the values into ordinary
/// memory, so only the complete set of spare pages can be written by a step.
pub(crate) struct Readback {
    alloc: Allocation,
    offsets: Vec<usize>,
}

impl Readback {
    fn prepare(be: &VulkanBackend, states: &[Block], spare: &mut SpareStates) -> Option<Arc<Self>> {
        let pages = &mut spare.0;
        if let Some(prev) = pages.first().and_then(|p| p.readback())
            && Arc::ptr_eq(&prev.alloc.core, &be.core)
            && pages.len() == states.len()
            && pages.len() == prev.offsets.len()
            && pages.iter().zip(states).zip(&prev.offsets).all(|((p, b), &off)| {
                p.readback().is_some_and(|r| Arc::ptr_eq(prev, r))
                    && p.len() == b.n
                    && p.as_ptr() == prev.alloc.buf.ptr.cast::<f32>().wrapping_add(off)
            })
        {
            return Some(prev.clone());
        }
        use crate::quant::{PAGE, PageVec};
        let mut bytes = PAGE;
        let mut offsets = Vec::with_capacity(states.len());
        for b in states {
            if b.n == 0 {
                return None;
            }
            offsets.push((bytes - PAGE) / 4);
            bytes = bytes.checked_add(b.n.checked_mul(4)?.checked_next_multiple_of(PAGE)?)?;
        }
        if bytes as u64 > be.alloc_limit {
            return None;
        }
        let buf = be.core.create_buf(bytes as u64, USAGE_TRANSFER_DST, Place::Host, true, None)?;
        let base = buf.ptr.cast::<u8>();
        let skip = base.align_offset(PAGE);
        let alloc = Allocation {
            core: be.core.clone(),
            buf,
        };
        if skip >= PAGE || !skip.is_multiple_of(4) {
            return None;
        }
        for off in &mut offsets {
            *off += skip / 4;
        }
        // SAFETY: this new host mapping covers bytes, including a leading
        // page for alignment. All f32 bit patterns are valid, even if a
        // failed transfer leaves a partially overwritten spare.
        unsafe {
            std::ptr::write_bytes(base, 0, bytes);
        }
        let owner = Arc::new(Self { alloc, offsets });
        *pages = states
            .iter()
            .zip(&owner.offsets)
            .map(|(b, &off)| {
                // SAFETY: each aligned, zeroed region is disjoint, including
                // its padding. The page retains the allocation until drop.
                unsafe { PageVec::vulkan(base.cast::<f32>().add(off), b.n, owner.clone()) }
            })
            .collect();
        Some(owner)
    }
}

impl DecodePlan for Plan<'_> {
    fn device_bytes(&self) -> Option<(usize, usize)> {
        let factor_bytes: usize = self.factors.iter().map(|w| w.buf.size as usize).sum();
        Some((self.arena.buf.size as usize + factor_bytes, 0))
    }

    fn step(&self, slot: &mut Slot, s: Step) -> bool {
        self.run_step(slot, s, None, None)
    }

    fn steps_aside(&self) -> bool {
        self.be.staged && !self.states.is_empty() && std::env::var("OXINFER_VULKAN_MAPPED_STATES").as_deref() != Ok("0")
    }

    fn step_with_spare(&self, slot: &mut Slot, s: Step, spare: &mut SpareStates) -> bool {
        // The active host states stay intact until the submission completes.
        // When memory is tight, keep the ordinary staging and copy path.
        if let Some(readback) = Readback::prepare(self.be, &self.states, spare) {
            return self.run_step(slot, s, Some(&readback), None);
        }
        let sizes: Vec<_> = self.states.iter().map(|b| b.n).collect();
        self.step_aside(slot, s, &mut spare.slices(&sizes))
    }

    fn step_aside(&self, slot: &mut Slot, s: Step, spare: &mut [&mut [f32]]) -> bool {
        if spare.len() != self.states.len() || spare.iter().zip(&self.states).any(|(p, b)| p.len() != b.n) {
            return false;
        }
        self.run_step(slot, s, None, Some(spare))
    }
}

impl Plan<'_> {
    fn run_step(&self, slot: &mut Slot, s: Step, mapped: Option<&Readback>, spare: Option<&mut [&mut [f32]]>) -> bool {
        let be = self.be;
        let half = s.kv.first().is_some_and(|cache| cache.is_half());
        if s.t != 1
            || s.pos >= u32::MAX as usize
            || (s.pos + 1).div_ceil(32) > be.max_groups[0] as usize
            || (s.scratch && !s.states.is_empty())
            || s.states.len() != self.states.len()
            || s.states.iter().zip(&self.states).any(|(v, b)| v.len() != b.n)
            || s.x2.len() != self.input2.map_or(0, |(_, n)| n)
            || s.params.is_some()
            || s.capture.is_some()
            || s.rope_cs.len() != self.rope_len
            || s.x.len() != self.n_input
            || s.hidden.len() != self.n_hidden
            || s.logits.as_ref().is_some_and(|dst| self.logits.is_none_or(|(_, n)| dst.len() != n))
            || s.kv.len() != self.layers.len()
            || s.kv.iter().zip(&self.layers).any(|(c, l)| {
                if c.is_q8()
                    || c.is_half() != half
                    || (half && !l.hd.is_multiple_of(2))
                    || (c.n_kv, c.hd, c.len, c.aux_dim) != (l.nkv, l.hd, s.pos, 0)
                {
                    return true;
                }
                let (k, v) = kv_bytes(c);
                k.len() != s.pos * l.words(half) * 4 || v.len() != k.len()
            })
        {
            return false;
        }
        let Some(session) = self.session(slot, s.pos + 1, half) else {
            return false;
        };
        let mut nx = self.n_input + s.x2.len() + self.rope_len + self.strengths.len();
        let mut ny = self.n_hidden + s.logits.as_ref().map_or(0, |v| v.len());
        // The session can skip the upload only after a contiguous step
        // and an explicit guarantee that no host access changed the state.
        let upload_state = !s.states_kept || session.len == 0 || session.len != s.pos;
        if upload_state {
            nx += self.state_len;
        }
        if be.staged && mapped.is_none() {
            ny += self.state_len;
        }
        let first = |l: &Layer, kept: usize| {
            // After a rewind, older rows may have been overwritten, even
            // by an uncommitted scratch step. Restore the entire visible
            // suffix in that case. The current row uses one ring entry.
            let cap = l.cap(session.cap);
            let begin = (s.pos + 1).saturating_sub(cap);
            if s.pos < session.len && session.len >= cap {
                begin
            } else {
                s.pos.min(session.len).min(kept).max(begin)
            }
        };
        for (cache, l) in s.kv.iter().zip(&self.layers) {
            nx += 2 * l.words(half) * (s.pos - first(l, cache.kept));
            if !s.scratch {
                ny += 2 * l.words(half);
            }
        }
        let mut st = be.st.lock().unwrap();
        if nx as u64 * 4 > be.alloc_limit
            || ny as u64 * 4 > be.alloc_limit
            || !be.ensure_staging(&mut st, nx as u64 * 4, ny as u64 * 4, false)
            || !be.ensure_sets(&mut st, self.nsets)
        {
            return false;
        }
        let t0 = Instant::now();
        let ops = if s.logits.is_some() {
            &self.ops[..]
        } else {
            &self.ops[..self.head_from]
        };
        // Every dispatch binds only plan and session allocations. Token
        // positions and lengths live in push constants. Bind the optional
        // head too so alternating hidden-only and full steps reuse the sets.
        if !st.decode_bindings.as_ref().is_some_and(|id| Arc::ptr_eq(id, &session.bindings)) {
            let infos = self.descriptors(&self.ops, session);
            be.update_sets(&mut st, &infos);
            st.decode_bindings = Some(session.bindings.clone());
        }
        if !be.begin(&st) {
            return false;
        }
        let vk = &be.core.vk;
        let arena = self.arena.buf.buffer;
        // SAFETY: the mapped, coherent staging allocation is at least nx floats,
        // exclusively owned for this submission until the queue has drained.
        let input = unsafe { std::slice::from_raw_parts_mut(st.xh.ptr.cast::<u8>(), nx * 4) };
        let mut sent = 0;
        let mut send = |dst: H, at: usize, v: &[u8]| {
            debug_assert!(v.len().is_multiple_of(4));
            let words = v.len() / 4;
            input[sent * 4..(sent + words) * 4].copy_from_slice(v);
            copy(vk, st.cmd, st.xh.buffer, dst, sent, at, words);
            sent += words;
        };
        send(arena, self.x as usize, bytes(s.x));
        if let Some((at, _)) = self.input2 {
            send(arena, at as usize, bytes(s.x2));
        }
        send(arena, self.rope as usize, bytes(s.rope_cs));
        if !self.strengths.is_empty() {
            let gains = self.strengths.iter().map(|s| s.get()).collect::<Vec<_>>();
            send(arena, self.strength_at as usize, bytes(&gains));
        }
        for ((cache, l), dev) in s.kv.iter().zip(&self.layers).zip(&session.layers) {
            let from = first(l, cache.kept);
            if from == s.pos {
                continue;
            }
            let cap = l.cap(session.cap);
            let (k, v) = kv_bytes(cache);
            let width = l.words(half);
            let at = from % cap;
            let mid = s.pos.min(from + cap - at);
            for (src, base) in [(k, 0), (v, cap)] {
                send(dev.buf.buffer, (base + at) * width, &src[from * width * 4..mid * width * 4]);
                if mid < s.pos {
                    send(dev.buf.buffer, base * width, &src[mid * width * 4..]);
                }
            }
        }
        if upload_state && let Some(all) = &session.history {
            for (block, src) in self.states.iter().zip(s.states.iter()) {
                send(all.buf.buffer, block.at, bytes(src));
            }
        }
        debug_assert_eq!(sent, nx);
        be.barrier(
            &st,
            (
                PIPELINE_STAGE_TRANSFER | PIPELINE_STAGE_COMPUTE,
                ACCESS_TRANSFER_WRITE | ACCESS_SHADER_WRITE,
            ),
            (PIPELINE_STAGE_COMPUTE, ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
        );
        self.record(&st, ops, s.pos as u32, session);
        be.barrier(
            &st,
            (PIPELINE_STAGE_COMPUTE, ACCESS_SHADER_WRITE),
            (PIPELINE_STAGE_TRANSFER, ACCESS_TRANSFER_READ),
        );
        let mut read = 0;
        let mut get = |src: H, at: usize, n: usize| {
            copy(vk, st.cmd, src, st.yh.buffer, at, read, n);
            read += n;
        };
        get(arena, self.hidden as usize, self.n_hidden);
        if let (Some((at, n)), Some(_)) = (self.logits, &s.logits) {
            get(arena, at as usize, n);
        }
        if !s.scratch {
            for (l, dev) in self.layers.iter().zip(&session.layers) {
                let cap = l.cap(session.cap);
                let row = s.pos % cap;
                get(dev.buf.buffer, row * l.words(half), l.words(half));
                get(dev.buf.buffer, (cap + row) * l.words(half), l.words(half));
            }
        }
        if let Some(all) = &session.history {
            if let Some(r) = mapped {
                for (b, &off) in self.states.iter().zip(&r.offsets) {
                    copy(vk, st.cmd, all.buf.buffer, r.alloc.buf.buffer, b.at, off, b.n);
                }
            } else if be.staged {
                get(all.buf.buffer, 0, self.state_len);
            } else {
                be.barrier(
                    &st,
                    (PIPELINE_STAGE_COMPUTE, ACCESS_SHADER_WRITE),
                    (PIPELINE_STAGE_HOST, ACCESS_HOST_READ),
                );
            }
        }
        debug_assert_eq!(read, ny);
        let t1 = Instant::now();
        if !be.run(&st) {
            slot.0 = None;
            return false;
        }
        let t2 = Instant::now();
        // SAFETY: the completed transfer wrote ny elements into the coherent
        // result buffer. Read it under the lock, taking ownership of the
        // allocation before releasing the lock if a state copy remains.
        let mut output = unsafe { std::slice::from_raw_parts(st.yh.ptr.cast::<f32>(), ny) };
        s.hidden.copy_from_slice(output.split_off(..self.n_hidden).unwrap());
        if let Some(dst) = s.logits {
            dst.copy_from_slice(output.split_off(..dst.len()).unwrap());
        }
        session.len = s.pos;
        if !s.scratch {
            for (cache, l) in s.kv.iter_mut().zip(&self.layers) {
                let k = output.split_off(..l.words(half)).unwrap();
                let v = output.split_off(..l.words(half)).unwrap();
                if half {
                    cache.push_f16(half_row(k), half_row(v), 1);
                } else {
                    cache.push(k, v, 1);
                }
                cache.kept = s.pos + 1;
            }
            session.len += 1;
        }
        if mapped.is_none()
            && let Some(all) = &session.history
        {
            // Qwen3.5-0.8B returns 19 MiB per token. Read the session's
            // mapped state directly on unified memory. For a staging
            // copy, take ownership until the host has finished reading.
            // Leave the queue unlocked before entering the worker pool.
            let mut held = be.staged.then(|| Allocation {
                core: be.core.clone(),
                buf: std::mem::take(&mut st.yh),
            });
            drop(st);
            let src = if be.staged {
                output
            } else {
                // SAFETY: a shared allocation is mapped and coherent.
                // Its last write completed before run returned and the
                // session is exclusively borrowed until the copy ends.
                unsafe { std::slice::from_raw_parts(all.buf.ptr.cast::<f32>(), self.state_len) }
            };
            let read = |states: &mut [&mut [f32]]| {
                if self.state_len >= 1 << 20 && self.states.len() > 1 {
                    let dst: Vec<_> = states.iter_mut().map(Mutex::new).collect();
                    crate::pool::run(dst.len(), &|i| {
                        let b = &self.states[i];
                        dst[i].lock().unwrap().copy_from_slice(&src[b.at..b.at + b.n]);
                    });
                } else {
                    for (dst, b) in states.iter_mut().zip(&self.states) {
                        dst.copy_from_slice(&src[b.at..b.at + b.n]);
                    }
                }
            };
            if let Some(spare) = spare {
                read(spare)
            } else {
                read(s.states)
            }
            if let Some(h) = &mut held {
                let mut st = be.st.lock().unwrap();
                if st.yh.size < h.buf.size {
                    std::mem::swap(&mut st.yh, &mut h.buf);
                }
            }
        }
        be.stats.calls.fetch_add(1, Ordering::Relaxed);
        be.stats.steps.fetch_add(1, Ordering::Relaxed);
        be.stats.copy_in_ns.fetch_add((t1 - t0).as_nanos() as u64, Ordering::Relaxed);
        be.stats.gpu_ns.fetch_add((t2 - t1).as_nanos() as u64, Ordering::Relaxed);
        be.stats.copy_out_ns.fetch_add(t2.elapsed().as_nanos() as u64, Ordering::Relaxed);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::backends;
    use super::*;
    use crate::model::LayerCache;

    #[test]
    fn cache_preflight_counts_sliding_layers_scores_and_recurrent_state() {
        let layer = Layer {
            nkv: 1,
            hd: 4,
            heads: 2,
            bound: usize::MAX,
            written: true,
        };
        let layers = [layer, Layer { bound: 64, ..layer }];
        // 128 global + 64 sliding positions, two f32 scores, four words of state.
        let room = VRAM_RESERVE + ((128 + 64) * (4 * 2 + 2) + 4) * 4;
        assert!(session_fits(&layers, 4, 128, false, 5120, Some(room)));
        assert!(!session_fits(&layers, 4, 128, false, 5120, Some(room - 1)));
        assert!(session_fits(&layers, 4, 128, true, 5120, Some(room - 1)));
        assert!(!session_fits(&layers, 4, 128, false, 5119, None));
        assert!(session_fits(&layers, 4, 128, false, 5120, None));
        assert!(!session_fits(&layers, 4, usize::MAX, false, u64::MAX, None));
    }

    #[test]
    fn delta_net_state_matches_a_one_hot_recurrence() {
        use crate::gpu::decode::GdnRule;
        let (nk, nv, hd) = (2, 4, 128);
        let dim = (2 * nk + nv) * hd;
        let value = nv * hd;
        let mut input = vec![0.; dim + value + nv * 2];
        for h in 0..nk {
            input[h * hd + h] = 1.;
            input[(nk + h) * hd + h] = 1.;
        }
        input[2 * nk * hd..dim].fill(1.);
        input[dim..dim + value].fill(2.);
        let taps = [0., 0., 0., 1.].repeat(dim);
        for be in backends() {
            for tiled in [false, true] {
                let mut g = Graph::new();
                g.n_input = input.len();
                g.n_hidden = value;
                g.input = g.buf(input.len());
                g.hidden = g.buf(value);
                let c = g.buf(dim);
                g.states = vec![value * hd, dim * 3];
                g.ops.push(Op::GdnConv {
                    x: g.input,
                    out: c,
                    state: 1,
                    w: &taps,
                    dim,
                    kc: 4,
                    bias: None,
                });
                g.ops.push(Op::GdnRule(GdnRule {
                    c,
                    z: g.input.at(dim),
                    b: g.input.at(dim + value),
                    a: g.input.at(dim + value + nv),
                    out: g.hidden,
                    state: 0,
                    nk,
                    nv,
                    hdk: hd,
                    hdv: hd,
                    tiled,
                    sigmoid_gate: tiled,
                    decay_coef: &[-1.; 4],
                    dt_bias: &[0.; 4],
                    norm_w: &[1.; 128],
                    eps: 1e-5,
                }));
                g.head_from = 2;
                let plan = Plan::new(&be, &g).unwrap();
                let mut slot = Slot(None);
                let mut state = crate::quant::PageVec::zeroed(value * hd);
                let mut conv = crate::quant::PageVec::zeroed(dim * 3);
                let mut spare = SpareStates::default();
                let mut first = None;
                let v = 1.0 / (1.0 + (-1f32).exp());
                let u = v / (v * v + 1e-6).sqrt();
                let mut weight = 0.;
                for pos in 0..5 {
                    if pos == 2 {
                        assert!(slot.release_kv() > 0);
                    }
                    if pos == 4 {
                        state.fill(0.);
                        weight = 0.;
                    }
                    let mut hidden = vec![0.; value];
                    let before = state.clone();
                    let step = Step {
                        pos,
                        t: 1,
                        x: &input,
                        x2: &[],
                        kv: &mut [],
                        states: &mut [&mut state, &mut conv],
                        rope_cs: &[],
                        hidden: &mut hidden,
                        logits: None,
                        capture: None,
                        params: None,
                        scratch: false,
                        states_kept: pos != 4,
                    };
                    if plan.steps_aside() {
                        assert!(plan.step_with_spare(&mut slot, step, &mut spare));
                        assert_eq!(&*before, &*state);
                        spare.swap(0, &mut state);
                        spare.swap(1, &mut conv);
                        assert!(state.readback().is_some());
                        assert!(conv.readback().is_some());
                        assert!(state.as_ptr().addr().is_multiple_of(crate::quant::PAGE));
                        if pos == 0 {
                            first = Some(state.as_ptr());
                        } else if pos % 2 == 0 {
                            // A KV release and reallocation does not affect host states.
                            assert_eq!(first, Some(state.as_ptr()));
                        }
                        let snapshot = state.clone();
                        assert!(snapshot.readback().is_none());
                        assert_eq!(&*snapshot, &*state);
                    } else {
                        assert!(plan.step(&mut slot, step));
                    }
                    // alpha and beta projections are zero: half decay,
                    // half update. Only the row selected by the key changes.
                    weight = 0.5 * weight + 0.5 * u * (v - 0.5 * weight * u);
                    for (i, row) in state.chunks_exact(hd).enumerate() {
                        let h = i / hd;
                        let k = if tiled { h % nk } else { h / (nv / nk) };
                        let expected = if i % hd == k { weight } else { 0. };
                        assert!(row.iter().all(|&x| (x - expected).abs() < 1e-5));
                    }
                    let raw = weight * u / (hd as f32).sqrt();
                    let gate = if tiled { 1. } else { 2. };
                    let expected = raw / (raw * raw + 1e-5).sqrt() * gate / (1. + (-2f32).exp());
                    assert!(hidden.iter().all(|&v| (v - expected).abs() < 1e-5), "{:?} {expected}", hidden[0]);
                    let rows = (pos + 1).min(3);
                    assert_eq!(&conv[(3 - rows) * dim..], &input[..dim].repeat(rows));
                }
                g.states[0] -= 1;
                assert!(Plan::new(&be, &g).is_none());
            }
        }
    }

    #[test]
    fn attention_survives_append_growth_rewind_and_release() {
        for be in backends() {
            let mut g = Graph::new();
            g.n_input = 8;
            g.n_hidden = 4;
            g.input = g.buf(8);
            g.hidden = g.buf(4);
            let q = g.buf(4);
            g.rope_halves.push(1);
            g.kv.push((1, 2));
            g.ops.push(Op::QkRope {
                qkv: g.input,
                q_out: q,
                kv: 0,
                nh: 2,
                nkv: 1,
                hd: 2,
                half_rot: 1,
                q_stride: 2,
                k_off: 4,
                v_off: 6,
                interleaved: false,
                q_norm: None,
                k_norm: None,
                eps: 1e-5,
                rope: 0,
                v_norm: false,
                v_from_k: false,
            });
            g.ops.push(Op::Attend {
                q,
                out: g.hidden,
                kv: 0,
                nh: 2,
                nkv: 1,
                hd: 2,
                scale: 1.,
                window: Some(71),
                gate: None,
                block: None,
            });
            // A later Gemma layer produces queries only and reads the same cache.
            g.ops.push(Op::QkRope {
                qkv: g.input,
                q_out: q,
                kv: 0,
                nh: 2,
                nkv: 0,
                hd: 2,
                half_rot: 1,
                q_stride: 2,
                k_off: 4,
                v_off: 6,
                interleaved: false,
                q_norm: None,
                k_norm: None,
                eps: 1e-5,
                rope: 0,
                v_norm: false,
                v_from_k: false,
            });
            g.ops.push(Op::Attend {
                q,
                out: g.hidden,
                kv: 0,
                nh: 2,
                nkv: 1,
                hd: 2,
                scale: 1.,
                window: Some(71),
                gate: None,
                block: None,
            });
            g.head_from = g.ops.len();
            let plan = Plan::new(&be, &g).unwrap();
            let mut slot = Slot(None);
            let step = |cache: &mut LayerCache, slot: &mut Slot, scratch: bool, value: f32| {
                let pos = cache.len;
                let mut hidden = [f32::NAN; 4];
                let ok = plan.step(
                    slot,
                    Step {
                        pos,
                        t: 1,
                        rope_cs: &[0., 1.],
                        x: &[1., 0., 0., 1., 1., 0., value, 5.],
                        x2: &[],
                        kv: &mut [cache],
                        states: &mut [],
                        hidden: &mut hidden,
                        logits: None,
                        params: None,
                        capture: None,
                        scratch,
                        states_kept: false,
                    },
                );
                assert!(ok);
                // Quarter turn. The queries are [0,1] and [-1,0]. Include
                // previous nonzero rows in the reference after a wrap.
                let (keys, values, value) = if cache.is_half() {
                    let (k, v) = cache.data_half();
                    let unpack = |x: &[half::f16]| x.iter().map(|v| v.to_f32()).collect::<Vec<_>>();
                    (unpack(k), unpack(v), half::f16::from_f32(value).to_f32())
                } else {
                    let (k, v) = cache.data();
                    (k.to_vec(), v.to_vec(), value)
                };
                for (h, weight) in [std::f32::consts::E, 1.].into_iter().enumerate() {
                    let mut total = weight;
                    let mut sum = [weight * value, weight * 5.];
                    for t in pos.saturating_sub(70)..pos {
                        let score = if h == 0 { keys[2 * t + 1] } else { -keys[2 * t] };
                        let w = score.exp();
                        total += w;
                        for j in 0..2 {
                            sum[j] += w * values[2 * t + j];
                        }
                    }
                    for j in 0..2 {
                        assert!((hidden[h * 2 + j] - sum[j] / total).abs() < 2e-6, "pos {pos}, {hidden:?}");
                    }
                }
                assert_eq!(cache.len, pos + usize::from(!scratch));
                if !scratch {
                    assert_eq!(&keys[pos * 2..], &[0., 1.]);
                    assert_eq!(&values[pos * 2..], &[value, 5.]);
                }
            };
            for half in [false, true] {
                let mut cache = LayerCache::new_with(1, 2, half);
                step(&mut cache, &mut slot, true, 7.);
                step(&mut cache, &mut slot, false, -2.34567);
                cache.truncate(0);
                cache.push(&[0.; 126], &[0.; 126], 63);
                step(&mut cache, &mut slot, false, 3.);
                assert!(slot.kv_grows(65));
                cache.truncate(63);
                cache.push(&[0.; 2], &[0.; 2], 1);
                step(&mut cache, &mut slot, false, 8.);
                assert!(!slot.kv_grows(65));
                // Overwrite committed positions on the host and cross several
                // score workgroups. A window omits the oldest 23 rows.
                cache.truncate(60);
                cache.push(&[0.; 66], &[0.; 66], 33);
                step(&mut cache, &mut slot, true, 9.);
                let bytes = slot.bytes();
                assert!(bytes > 0);
                assert_eq!(slot.release_kv(), bytes);
                assert_eq!(slot.bytes(), 0);
                step(&mut cache, &mut slot, false, 4.);
                // A host prefix longer than the ring spans both physical runs.
                // Scratch at 220 overwrites 92, which is needed at 136 again.
                let bytes = slot.bytes();
                cache.truncate(0);
                let mut keys = [0.; 440];
                let mut values = [0.; 440];
                for t in [92, 149, 150, 203] {
                    keys[2 * t] = 1.;
                    values[2 * t + 1] = 7.;
                }
                cache.push(&keys, &values, 220);
                step(&mut cache, &mut slot, true, 7.);
                cache.truncate(136);
                step(&mut cache, &mut slot, false, 8.);
                cache.push(&keys[274..], &values[274..], 83);
                step(&mut cache, &mut slot, false, 3.);
                step(&mut cache, &mut slot, false, 5.);
                cache.truncate(138);
                step(&mut cache, &mut slot, false, 6.);
                assert_eq!(slot.bytes(), bytes);
                assert!(!slot.kv_grows(4096));
                // 128 positions, two query heads' scores, two K and two V values.
                assert_eq!(bytes, 128 * (8 + if half { 8 } else { 16 }));
            }
            // A shared layer with any global reader must grow normally.
            if let Op::Attend { window, .. } = &mut g.ops[1] {
                *window = None;
            }
            let global = Plan::new(&be, &g).unwrap();
            assert_eq!(global.layers[0].cap(4096), 4096);
            g.bufs[0] = 7;
            assert!(Plan::new(&be, &g).is_none());
        }
    }

    #[test]
    fn layer_embeddings_with_strided_row_norm_and_second_input() {
        for be in backends() {
            let mut g = Graph::new();
            g.n_hidden = 4;
            g.n_input = 5;
            g.input = g.buf(5);
            let emb = g.buf(4);
            g.input2 = Some((emb, 4));
            g.hidden = g.buf(4);
            g.ops.push(Op::Norm {
                x: g.input,
                out: g.hidden,
                w: Some(vec![1., 2., 3., 4.].into()),
                pre: 0.5,
                n: 2,
                rows: 2,
                x_stride: 3,
                out_stride: 2,
                eps: 0.,
                add: false,
            });
            g.ops.push(Op::Ew {
                a: g.hidden,
                b: Some(emb),
                out: g.hidden,
                n: 4,
                kind: Ew::Combine { sa: 1., sb: 2., s: 0.5 },
            });
            g.head_from = g.ops.len();
            let plan = Plan::new(&be, &g).unwrap();
            let mut slot = Slot(None);
            let mut out = [0.; 4];
            assert!(plan.step(
                &mut slot,
                Step {
                    pos: 0,
                    t: 1,
                    x: &[2., 2., 99., -4., 4.],
                    x2: &[1., 2., 3., 4.],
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
            for (got, want) in out.into_iter().zip([1.5, 3., 1.5, 6.]) {
                assert!((got - want).abs() < 1e-6);
            }
            g.bufs[0] = 4;
            assert!(Plan::new(&be, &g).is_none());
        }
    }

    #[test]
    fn norm_paired_projections_residual_and_optional_head() {
        for be in backends() {
            let n = 64;
            let plan = {
                let mut w = vec![0u16; n * n];
                for i in 0..n {
                    w[i * n + i] = 0x3f80;
                }
                let dev = be.upload(&WeightRef::Bf16(&w), n, n).unwrap();
                let mut g = Graph::new();
                g.n_hidden = n;
                g.input = g.buf(n);
                g.hidden = g.buf(n);
                let logits = g.buf(n);
                let act = g.buf(n);
                let norm = [1.; 64];
                g.ops.push(Op::norm(g.input, act, &norm, n, 0.));
                let linear = |x, y, mode| Op::Linear {
                    w: WeightRef::Bf16(&w),
                    dev: &dev,
                    w2: (mode == LinMode::SiluPair).then_some((WeightRef::Bf16(&w), &dev)),
                    n_out: n,
                    n_in: n,
                    x,
                    y,
                    mode,
                };
                g.ops.push(linear(act, g.hidden, LinMode::SiluPair));
                g.ops.push(linear(g.input, g.hidden, LinMode::Add));
                g.head_from = g.ops.len();
                g.ops.push(linear(g.hidden, logits, LinMode::Store));
                g.logits = Some((logits, n));
                let plan = Plan::new(&be, &g).unwrap();
                g.states.push(1);
                assert!(Plan::new(&be, &g).is_none());
                plan
            };
            let mut slot = Slot(None);
            let mut other = Slot(None);
            let run = |slot: &mut Slot, t, head: bool, sign: f32| {
                let mut hidden = [0.; 64];
                let mut logits = [0.; 64];
                let ok = plan.step(
                    slot,
                    Step {
                        pos: 0,
                        t,
                        rope_cs: &[],
                        x: &[2. * sign; 64],
                        x2: &[],
                        kv: &mut [],
                        states: &mut [],
                        hidden: &mut hidden,
                        logits: head.then_some(&mut logits),
                        params: None,
                        capture: None,
                        scratch: false,
                        states_kept: false,
                    },
                );
                assert_eq!(ok, t == 1);
                let expected = if ok { 2. * sign + 1. / (1. + (-sign).exp()) } else { 0. };
                for (y, l) in hidden.into_iter().zip(logits) {
                    assert!((y - expected).abs() < 1e-6, "{y} vs {expected}");
                    assert_eq!(l, if head { y } else { 0. });
                }
            };
            let updates = || be.stats.bindings.load(Ordering::Relaxed);
            run(&mut slot, 2, true, -1.);
            assert_eq!(updates(), 0);
            run(&mut slot, 1, false, -1.);
            run(&mut slot, 1, true, 1.);
            run(&mut slot, 1, false, -1.);
            assert_eq!(updates(), 1);
            run(&mut other, 1, true, 1.);
            run(&mut slot, 1, true, -1.);
            assert_eq!(updates(), 3);
            // An unrelated matrix product overwrites the descriptor prefix.
            let w = vec![0x3f80; n * n];
            super::super::tests::run_matmul(&be, &WeightRef::Bf16(&w), n, n, &[1.; 64], 1);
            assert_eq!(updates(), 4);
            run(&mut slot, 1, true, 1.);
            assert_eq!(updates(), 5);
        }
    }
}
