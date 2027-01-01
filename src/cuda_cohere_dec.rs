//! Cohere Transcribe 2 greedy decoder. A step takes one token per unfinished
//! sequence. The caches and intermediate rows stay on the GPU. Only embeddings,
//! rotary tables and a short index per active row travel up and logits come back.
//! Each group owns its CUDA graph, so recording a new group can resize buffers
//! and use different weights without replaying stale device pointers.

use super::{B, CudaBackend, CudaCohere, F, L, Lin, Wg, weight_kernels};
use crate::cuda::{CudaWeightBox, ROWS_MAX};
use crate::gpu::cohere::{Cross, DecSession, Decoder};
use std::ffi::c_void;

struct Mat {
    w: Wg,
    up: Option<Wg>,
    bf16_pair: bool,
    single: F,
    sweep: F,
    block: u32,
    threads: u32,
    ni: u32,
    no: u32,
}

impl Mat {
    fn new(be: &CudaBackend, l: &Lin, up: Option<&Lin>, ni: usize, no: usize) -> Option<Self> {
        let get = |a: &Lin| {
            if a.bias.is_some() || a.n_in != ni || a.n_out != no {
                return None;
            }
            weight_kernels(be, &a.w, a.dev, no, ni)
        };
        let bf16 = |m: &Lin| matches!(m.w, crate::gpu::WeightRef::Bf16(_));
        let bf16_pair = bf16(l) && up.is_some_and(bf16);
        let (k, w) = get(l)?;
        let (single, sweep, block, up) = if let Some(u) = up {
            let (ku, wu) = get(u)?;
            if k.mvp != ku.mvp {
                return None;
            }
            (k.mvp, k.mvpft, k.mvp_block, Some(wu))
        } else {
            (k.mv, k.mvft, k.mv_block, None)
        };
        if single.is_null() || block == 0 {
            return None;
        }
        Some(Self {
            w,
            up,
            bf16_pair,
            single,
            sweep: if k.mvft_on { sweep } else { std::ptr::null_mut() },
            block,
            threads: k.mv_threads,
            ni: ni as u32,
            no: no as u32,
        })
    }

    // Recorded kernels hold device pointers. Check them against this step's
    // borrowed weights before replay, even if the caller reused the session
    // with a different decoder without calling start.
    fn live(&self, l: &Lin, up: Option<&Lin>) -> bool {
        let same = |w: &Wg, l: &Lin| {
            l.n_in == self.ni as usize
                && l.n_out == self.no as usize
                && l.dev
                    .downcast_ref::<CudaWeightBox>()
                    .is_some_and(|c| c.0.data == w.q && c.0.scales == w.s)
        };
        same(&self.w, l)
            && match (&self.up, up) {
                (Some(w), Some(l)) => same(w, l),
                (None, None) => true,
                _ => false,
            }
    }

    // Four output rows per block, each a complete reduction over the
    // released decoder's 1024 inputs. The shared tile holds eight tokens.
    fn shared_gate(&self, be: &CudaBackend, kernel: Option<F>, rows: usize, x: u64, y: u64) -> Option<bool> {
        let (f, g, u) = (kernel?, self.w.q, self.up?.q);
        if !self.bf16_pair || self.sweep.is_null() || self.ni != 1024 || self.no != 3072 || (x | g | u) & 15 != 0 {
            return None;
        }
        Some((0..rows).step_by(8).all(|i| {
            let (a, b) = (x + 4 * i as u64 * self.ni as u64, y + 4 * i as u64 * self.no as u64);
            let n = (rows - i).min(8) as u32;
            be.launch(f, (self.no / 4, 1), 128, &mut args![g, u, a, b, self.no, n])
        }))
    }

    // The language models' f32 matvecs. A sweep shares the weights between
    // up to ROWS_MAX tokens, in the same reduction order as one token.
    fn run(&self, be: &CudaBackend, rows: usize, x: u64, y: u64, add: bool) -> bool {
        let (ni, no, mode) = (self.ni, self.no, add as u32);
        let blocks = no.div_ceil(self.block);
        let step = if self.sweep.is_null() { rows } else { ROWS_MAX };
        for i in (0..rows).step_by(step) {
            let x = x + (i * ni as usize * 4) as u64;
            let y = y + (i * no as usize * 4) as u64;
            let t = (rows - i).min(step) as u32;
            let sweep = t > 1 && !self.sweep.is_null();
            let (f, grid) = if sweep {
                (self.sweep, (blocks, 1))
            } else {
                (self.single, (blocks, t))
            };
            let ok = if let Some(up) = self.up {
                let mut p = args![self.w, up, x, y, ni, no, ni, no, mode, t];
                be.launch(f, grid, self.threads, &mut p[..9 + sweep as usize])
            } else {
                let mut p = args![self.w, x, y, ni, no, ni, no, mode, t];
                be.launch(f, grid, self.threads, &mut p[..8 + sweep as usize])
            };
            if !ok {
                return false;
            }
        }
        true
    }
}

#[test]
fn gb10_speech_gate_matches_single_and_batched_matvecs() {
    use crate::gpu::{Backend, WeightRef};
    let Some(be) = crate::cuda::tests::backend() else { return };
    if be.sm != (12, 1) || !be.integrated || !crate::cuda::mvft_kind(crate::ggml::GgmlType::BF16, true) {
        return;
    }
    let module = be
        .cached_module(include_str!("cuda_cohere.cu"), "cohere-{sm}", "cohere.cu")
        .unwrap();
    let kernel = be.module_kernel(module, "co_dec_gate").unwrap();
    let (ni, no) = (1024usize, 3072usize);
    let value = |i: usize| ((i * 97 + i / 19) % 127) as f32 * 0.0027 - 0.17;
    let weight = |offset| (0..ni * no).map(|i| (value(i + offset).to_bits() >> 16) as u16).collect::<Vec<_>>();
    let (g, u) = (weight(13), weight(89));
    let (gw, uw) = (WeightRef::Bf16(&g), WeightRef::Bf16(&u));
    let (gd, ud) = (be.upload(&gw, no, ni).unwrap(), be.upload(&uw, no, ni).unwrap());
    let gate = Lin {
        w: gw,
        dev: &gd,
        n_out: no,
        n_in: ni,
        bias: None,
    };
    let up = Lin {
        w: uw,
        dev: &ud,
        n_out: no,
        n_in: ni,
        bias: None,
    };
    let pair = Mat::new(&be, &gate, Some(&up), ni, no).unwrap();
    let input: Vec<_> = (0..16 * ni).map(|i| value(31 * i)).collect();
    let init = vec![-3.25f32; 16 * no];
    let x = be.upload_bytes(input.as_ptr().cast(), input.len() * 4).unwrap();
    let y = be.upload_bytes(init.as_ptr().cast(), init.len() * 4).unwrap();
    for rows in 1..=16 {
        let mut want = init.clone();
        let mut got = init.clone();
        assert!(be.htod(y, &init));
        assert!(pair.run(&be, rows, x, y, false));
        assert!(be.dtoh(&mut want, y));
        assert!(be.htod(y, &init));
        assert_eq!(pair.shared_gate(&be, Some(kernel), rows, x, y), Some(true));
        assert!(be.dtoh(&mut got, y));
        assert!(got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()), "{rows} rows");
    }
    for p in [x, y] {
        crate::cuda::mem_free(&be.cu, p);
    }
}

struct Layer {
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    cq: Mat,
    co: Mat,
    gate_up: Mat,
    down: Mat,
    norms: [usize; 6],
}

struct Group {
    layers: Vec<Layer>,
    head: Mat,
    norm: usize,
    /// Per slot: self cache offset, length, cross cache offset, length (rows).
    slots: Vec<[u32; 4]>,
    max_len: usize,
    cross_stride: u64,
    self_stride: u64,
    kv_heads: usize,
    hd: usize,
    eps: f32,
    /// The head and layer weights stay live in the parent decoder during the group.
    key: usize,
}

pub(in crate::cuda) struct CudaCohereDec {
    session: CudaCohere,
    group: Option<Group>,
    input: Vec<f32>,
    graph: Option<(usize, F)>,
    capture: bool,
}

// SAFETY: the raw pointers are driver handles. The decoder holds its session
// lock throughout a group and every use binds the CUDA context.
unsafe impl Send for CudaCohereDec {}

impl Drop for CudaCohereDec {
    fn drop(&mut self) {
        if self.session.be.bind() {
            self.clear_graph();
        }
    }
}

impl CudaCohereDec {
    pub(in crate::cuda) fn new(be: &'static CudaBackend) -> Option<Self> {
        Some(Self {
            session: CudaCohere::new(be)?,
            group: None,
            input: Vec::new(),
            graph: None,
            capture: std::env::var("OXINFER_CUDA_GRAPH").map_or(true, |v| v != "0"),
        })
    }

    fn clear_graph(&mut self) {
        if let Some((_, exec)) = self.graph.take() {
            self.session.be.graph_free(exec);
        }
    }

    fn begin(&mut self, m: &Decoder, ns: &[usize], max_len: usize) -> Option<Group> {
        self.group = None;
        if crate::gpu::exact() || !self.session.be.bind() {
            return None;
        }
        self.clear_graph();
        Group::prepare(&mut self.session, m, ns, max_len)
    }

    fn run(&mut self, rows: usize, want: bool) -> bool {
        let be = self.session.be;
        if let Some((t, exec)) = self.graph
            && t == rows
            && want
        {
            return be.graph_launch(exec);
        }
        let Some(group) = &self.group else { return false };
        // The prompt consumes only a handful of steps without logits. Capture
        // only the recurring steps, replacing the graph as the batch shrinks.
        if self.capture && want && be.graph_begin() {
            let ok = group.encode(&self.session, rows, true);
            if let Some(exec) = be.graph_end() {
                if ok {
                    self.clear_graph();
                    self.graph = Some((rows, exec));
                    return be.graph_launch(exec);
                }
                be.graph_free(exec);
            }
            self.capture = false;
        }
        group.encode(&self.session, rows, want)
    }
}

impl Group {
    fn prepare(s: &mut CudaCohere, m: &Decoder, ns: &[usize], max_len: usize) -> Option<Self> {
        let be = s.be;
        let (d, hd, nkv, nl, count) = (m.d, m.head_dim, m.kv_heads, m.layers.len(), ns.len());
        // Bound all scratch sizes and offsets and the attention scores array.
        if usize::BITS < 64
            || !(1..=16).contains(&count)
            || !(1..=4096).contains(&max_len)
            || !(1..=128).contains(&nl)
            || !(32..=256).contains(&hd)
            || !hd.is_multiple_of(32)
            || !(1..=8192).contains(&d)
            || m.heads.checked_mul(hd) != Some(d)
            || nkv == 0
            || !m.heads.is_multiple_of(nkv)
            || !(32..=32768).contains(&m.inter)
            || !m.inter.is_multiple_of(32)
            || !(1..=1048576).contains(&m.vocab)
            || m.norm.len() != d
            || ns.iter().any(|n| !(1..=4096).contains(n))
        {
            return None;
        }
        let kd = nkv * hd;
        let mut weights = Vec::<f32>::new();
        let mut put = |a: &[f32], width: usize| {
            if a.len() != width {
                return None;
            }
            let offset = weights.len();
            weights.extend_from_slice(a);
            Some(offset)
        };
        let mut layers = Vec::with_capacity(nl);
        for l in &m.layers {
            layers.push(Layer {
                q: Mat::new(be, &l.q, None, d, d)?,
                k: Mat::new(be, &l.k, None, d, kd)?,
                v: Mat::new(be, &l.v, None, d, kd)?,
                o: Mat::new(be, &l.o, None, d, d)?,
                cq: Mat::new(be, &l.cq, None, d, d)?,
                co: Mat::new(be, &l.co, None, d, d)?,
                gate_up: Mat::new(be, &l.ffn.gate, Some(&l.ffn.up), d, m.inter)?,
                down: Mat::new(be, &l.ffn.down, None, m.inter, d)?,
                norms: [
                    put(l.self_norm, d)?,
                    put(l.q_norm, hd)?,
                    put(l.k_norm, hd)?,
                    put(l.cross_norm, d)?,
                    put(l.cq_norm, hd)?,
                    put(l.ffn_norm, d)?,
                ],
            });
        }
        let norm = put(m.norm, d)?;
        let head = Mat::new(be, &m.head, None, d, m.vocab)?;
        let self_stride = count * max_len * kd * 4;
        let cross_stride = ns.iter().sum::<usize>() * d * 4;
        for (b, bytes) in [
            (B::X, count * (d + hd + 4) * 4),
            (B::Y, count * d * 4),
            (B::Q, count * d * 4),
            (B::K, count * kd * 4),
            (B::V, count * kd * 4),
            (B::Att, count * d * 4),
            (B::G, count * m.inter * 4),
            (B::Out, count * m.vocab * 4),
            (B::SelfK, nl * self_stride),
            (B::SelfV, nl * self_stride),
            (B::CrossK, nl * cross_stride),
            (B::CrossV, nl * cross_stride),
            (B::Const, weights.len() * 4),
        ] {
            if !s.ensure(b, bytes) {
                return None;
            }
        }
        if !be.htod(s.at(B::Const), &weights) {
            return None;
        }
        let mut slots = Vec::with_capacity(count);
        let mut row = 0;
        for (i, &n) in ns.iter().enumerate() {
            slots.push([(i * max_len) as u32, 0, row as u32, n as u32]);
            row += n;
        }
        Some(Self {
            layers,
            head,
            norm,
            slots,
            max_len,
            cross_stride: cross_stride as u64,
            self_stride: self_stride as u64,
            kv_heads: nkv,
            hd,
            eps: m.eps,
            key: m.norm.as_ptr() as usize,
        })
    }

    fn upload(&self, s: &CudaCohere, cross: &[Vec<(Vec<f32>, Vec<f32>)>]) -> bool {
        let d = self.head.ni as usize;
        if self.slots.len() != cross.len() {
            return false;
        }
        for (slot, c) in self.slots.iter().zip(cross) {
            if c.len() != self.layers.len() {
                return false;
            }
            for (li, (k, v)) in c.iter().enumerate() {
                let o = li as u64 * self.cross_stride + (slot[2] as usize * d * 4) as u64;
                if k.len() != slot[3] as usize * d
                    || v.len() != k.len()
                    || !s.be.htod(s.at(B::CrossK) + o, k)
                    || !s.be.htod(s.at(B::CrossV) + o, v)
                {
                    return false;
                }
            }
        }
        true
    }

    // All encoder rows in one GEMM, one copy of each chunk's states. The
    // bridge result is reused across the layer projections. Writing directly
    // into the cache avoids a second full set of keys and values on the host.
    fn project(&self, s: &mut CudaCohere, cross: &Cross, states: &[&[f32]]) -> Option<()> {
        let be = s.be;
        let (d, hd, enc) = (self.head.ni as usize, self.hd, cross.bridge.n_in);
        if !(32..=8192).contains(&enc)
            || !enc.is_multiple_of(32)
            || states.len() != self.slots.len()
            || self.slots.iter().zip(states).any(|(slot, x)| x.len() != slot[3] as usize * enc)
            || cross.layers.len() != self.layers.len()
        {
            return None;
        }
        let lin = |l: &Lin, ni| {
            if l.bias.is_some() || l.n_in != ni || l.n_out != d {
                return None;
            }
            L::new(be, l)
        };
        let bridge = lin(&cross.bridge, enc)?;
        let mut layers = Vec::with_capacity(self.layers.len());
        let mut norms = Vec::with_capacity(self.layers.len() * hd);
        for l in &cross.layers {
            if l.norm.len() != hd {
                return None;
            }
            layers.push((lin(&l.k, d)?, lin(&l.v, d)?));
            norms.extend_from_slice(l.norm);
        }
        let n = self.slots.iter().map(|slot| slot[3] as usize).sum::<usize>();
        for (b, bytes) in [
            (B::A, n * d.max(enc) * 4),
            (B::Xh, n * d.max(enc) * 2),
            (B::Rs, n * 4),
            (B::Rs2, n * 4),
            (B::Fix, crate::cuda::gemmh_fix_floats() * 4),
            (B::CrossNorm, norms.len() * 4),
        ] {
            if !s.ensure(b, bytes) {
                return None;
            }
        }
        let (x, xh, rs, rs2) = (s.at(B::A), s.at(B::Xh), s.at(B::Rs), s.at(B::Rs2));
        for (slot, state) in self.slots.iter().zip(states) {
            if !be.htod(x + (slot[2] as usize * enc * 4) as u64, state) {
                return None;
            }
        }
        let n = n as u32;
        let half = |width: usize, scale: u64| be.launch(s.f.half, (n, 1), 256, &mut args![x, xh, scale, width as u32]);
        if !be.htod(s.at(B::CrossNorm), &norms) || !half(enc, rs) || !s.gemm(&bridge, xh, n, x) || !half(d, rs2) {
            return None;
        }
        for (i, (k, v)) in layers.iter().enumerate() {
            let off = i as u64 * self.cross_stride;
            let norm = s.at(B::CrossNorm) + (i * hd * 4) as u64;
            let (ck, cv) = (s.at(B::CrossK) + off, s.at(B::CrossV) + off);
            if !s.gemm(k, xh, n, ck)
                || !s.gemm(v, xh, n, cv)
                || !be.launch(
                    s.f.dec_cross,
                    (n, (d / hd) as u32),
                    hd as u32,
                    &mut args![ck, cv, rs, rs2, norm, self.eps],
                )
            {
                return None;
            }
        }
        // Without this wait, the decoder profile attributes the pending
        // projections to the first prompt token. Leave ordinary runs asynchronous.
        if std::env::var_os("OXINFER_COHERE_PROF").is_some() && unsafe { be.cu.cuCtxSynchronize() } != 0 {
            return None;
        }
        Some(())
    }

    fn live(&self, m: &Decoder) -> bool {
        m.norm.as_ptr() as usize == self.key
            && m.layers.len() == self.layers.len()
            && self.head.live(&m.head, None)
            && self.layers.iter().zip(&m.layers).all(|(a, b)| {
                a.q.live(&b.q, None)
                    && a.k.live(&b.k, None)
                    && a.v.live(&b.v, None)
                    && a.o.live(&b.o, None)
                    && a.cq.live(&b.cq, None)
                    && a.co.live(&b.co, None)
                    && a.gate_up.live(&b.ffn.gate, Some(&b.ffn.up))
                    && a.down.live(&b.ffn.down, None)
            })
    }

    fn encode(&self, s: &CudaCohere, rows: usize, want: bool) -> bool {
        let be = s.be;
        let (d, hd, nkv) = (self.head.ni, self.hd as u32, self.kv_heads as u32);
        let nh = d / hd;
        let (x, h, q, k, v, att, g) = (s.at(B::X), s.at(B::Y), s.at(B::Q), s.at(B::K), s.at(B::V), s.at(B::Att), s.at(B::G));
        let t = rows as u32;
        let cs = x + 4 * (t * d) as u64;
        let sn = cs + 2 * (t * hd) as u64;
        let meta = sn + 2 * (t * hd) as u64;
        let scale = (hd as f32).powf(-0.5);
        let offset = |i: usize| s.at(B::Const) + i as u64 * 4;
        let null = 0u64;
        let norm = |i| {
            be.launch(
                s.f.res_norm,
                (t, 1),
                256,
                &mut args![x, null, null, null, offset(i), null, null, h, null, d, 1f32, self.eps, 6u32],
            )
        };
        for (li, l) in self.layers.iter().enumerate() {
            let [a, qn, kn, b, cq, f] = l.norms;
            let self_at = self.self_stride * li as u64;
            let cross_at = self.cross_stride * li as u64;
            let (sk, sv) = (s.at(B::SelfK) + self_at, s.at(B::SelfV) + self_at);
            let (ck, cv) = (s.at(B::CrossK) + cross_at, s.at(B::CrossV) + cross_at);
            let qk = |n, qi| {
                be.launch(
                    s.f.dec_qk,
                    (nh + n, t),
                    hd,
                    &mut args![q, k, v, sk, sv, offset(qi), offset(kn), cs, sn, meta, nh, n, self.eps, scale],
                )
            };
            let attend = |ka, va, n, cross| be.launch(s.f.dec_attn, (nh, t), 256, &mut args![q, ka, va, att, meta, nh, n, hd, cross]);
            if !(norm(a)
                && l.q.run(be, rows, h, q, false)
                && l.k.run(be, rows, h, k, false)
                && l.v.run(be, rows, h, v, false)
                && qk(nkv, qn)
                && attend(sk, sv, nkv, 0u32)
                && l.o.run(be, rows, att, x, true)
                && norm(b)
                && l.cq.run(be, rows, h, q, false)
                && qk(0, cq)
                && attend(ck, cv, nh, 1u32)
                && l.co.run(be, rows, att, x, true)
                && norm(f)
                && l.gate_up
                    .shared_gate(be, s.f.dec_gate, rows, h, g)
                    .unwrap_or_else(|| l.gate_up.run(be, rows, h, g, false))
                && l.down.run(be, rows, g, x, true))
            {
                return false;
            }
        }
        !want || (norm(self.norm) && self.head.run(be, rows, h, s.at(B::Out), false))
    }
}

impl DecSession for CudaCohereDec {
    fn start(&mut self, m: &Decoder, cross: &[Vec<(Vec<f32>, Vec<f32>)>], ns: &[usize], max_len: usize) -> bool {
        self.group = self.begin(m, ns, max_len).filter(|g| g.upload(&self.session, cross));
        self.group.is_some()
    }

    fn projects_cross(&self) -> bool {
        true
    }

    fn start_encoded(&mut self, m: &Decoder, cross: &Cross, states: &[&[f32]], ns: &[usize], max_len: usize) -> bool {
        self.group = self
            .begin(m, ns, max_len)
            .filter(|g| g.project(&mut self.session, cross, states).is_some());
        self.group.is_some()
    }

    fn step(&mut self, m: &Decoder, slots: &[usize], x: &[f32], cos: &[f32], sin: &[f32], logits: Option<&mut [f32]>) -> bool {
        let Some(p) = &self.group else { return false };
        let rows = slots.len();
        let be = self.session.be;
        let d = p.head.ni as usize;
        if !p.live(m)
            || rows == 0
            || rows > p.slots.len()
            || x.len() != rows * d
            || cos.len() != rows * p.hd / 2
            || sin.len() != cos.len()
            || logits.as_ref().is_some_and(|l| l.len() != rows * p.head.no as usize)
            || !be.bind()
        {
            return false;
        }
        self.input.clear();
        self.input.extend_from_slice(x);
        self.input.extend_from_slice(cos);
        self.input.extend_from_slice(sin);
        let mut seen = 0u32;
        for &slot in slots {
            let Some(mut meta) = p.slots.get(slot).copied() else { return false };
            if seen & (1 << slot) != 0 || meta[1] as usize >= p.max_len {
                return false;
            }
            seen |= 1 << slot;
            meta[1] += 1;
            self.input.extend(meta.map(f32::from_bits));
        }
        if !be.htod(self.session.at(B::X), &self.input) || !self.run(rows, logits.is_some()) {
            return false;
        }
        if let Some(dst) = logits
            && !be.dtoh(dst, self.session.at(B::Out))
        {
            return false;
        }
        let p = self.group.as_mut().unwrap();
        for &slot in slots {
            p.slots[slot][1] += 1;
        }
        true
    }
}
