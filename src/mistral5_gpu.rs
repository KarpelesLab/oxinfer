//! Mistral 5 steps on Metal, the model's side: the steps of a model written for
//! [`crate::metal::mistral5`] (which runs them), and what the host computes inside a pass.
//!
//! A one-token step, a pass of up to 7 tokens computed as steps and a step of up to
//! [`RMAX`] sessions run there in a few command buffers: the residual streams stay on the
//! device, with every matrix product of the trunk, the activations and, for a release whose
//! experts are in memory, the routing and the routed experts read where the file stores them.
//! The host computes, between two command buffers, what belongs to a session: a recurrent
//! block's convolution and recurrence, an attention block's indexer and attention over the
//! cache ([`Mistral5Model::gdp_mix`], [`Mistral5Model::attn_mix`]: the host's own code, so
//! the states, the caches, the checkpoints and going back inside a recorded pass are what
//! they are on the CPU). The routed experts of a checkpoint streamed from storage, of a GGUF
//! file or of a repacked release are the host's too ([`Mistral5Model::routed`]), computed
//! while the device runs the block's mixer output and shared expert.
//!
//! A row of a pass is its own one-token step, bit for bit (the device's kernels compute a
//! row from its input alone, and the host's parts are the code of a one-token step). It is
//! not the CPU's step: the device adds a product's terms in another order (docs/mistral-5.md
//! has what that is on the released Nano). `OXINFER_MISTRAL5_DEVICE_STEPS=0` keeps the steps
//! on the host.

use super::*;
use crate::metal::MetalBackend;
use crate::metal::mistral5::{Arena, Builder, Engine, Op, RMAX, Step, Tb, pass_ran};

/// What a model keeps of its steps on the device: built at the first step.
#[derive(Default)]
pub(super) struct Steps(std::sync::OnceLock<Option<Plan>>);

/// What the host computes inside a pass.
enum Island {
    /// A recurrent block: from its six projections to the input of its output matrix.
    Gdp { l: usize, p: [Tb; 6], z: Tb },
    /// An attention block: from its queries, keys and values (and its input, for the
    /// indexer) to the input of its output matrix.
    Attn { l: usize, xa: Tb, q: Tb, k: Tb, v: Tb, att: Tb },
    /// A mixture's routed experts on the host: from the shortcut and its projection to the
    /// experts' latent space (the device's product) to their normed sum.
    Routed { l: usize, sc: Tb, lat: Tb, y: Tb },
    /// The streams entering block `l` (the block count: before the final read), for a pass
    /// that captures them.
    Capture { l: usize, x: Tb },
}

pub(super) struct Plan {
    eng: Engine,
    isl: Vec<Island>,
    /// The streams a pass starts from, and its final hidden states.
    x0: Tb,
    out: Tb,
    body: std::ops::Range<usize>,
    /// The output matrix: from `hid` to `logits`.
    head: std::ops::Range<usize>,
    hid: Tb,
    logits: Tb,
    /// The routed experts of every mixture are the device's.
    experts: bool,
}

fn backend() -> Option<&'static MetalBackend> {
    crate::gpu::active()?.as_any()?.downcast_ref::<MetalBackend>()
}

/// Whether the steps run on the device when it is Metal: unless
/// `OXINFER_MISTRAL5_DEVICE_STEPS` is `0` (the host's kernels) or `products` (each matrix
/// product a submission of its own, [`super::device_steps`]: what was measured against).
fn asked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("OXINFER_MISTRAL5_DEVICE_STEPS").is_ok_and(|v| matches!(v.trim(), "0" | "products")))
}

/// Whether a release's routed experts, read in place, are the device's where they can be
/// (`OXINFER_MISTRAL5_DEVICE_EXPERTS=0`: the host's, as for a streamed checkpoint).
fn experts_asked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_MISTRAL5_DEVICE_EXPERTS").map_or(true, |v| v.trim() != "0"))
}

struct Emit {
    steps: Vec<Step>,
    isl: Vec<Island>,
}

impl Emit {
    /// After what was pushed before it.
    fn then(&mut self, op: Op) {
        self.steps.push(Step { op, beside: false });
    }
    /// Beside the operation pushed before it (it reads nothing that one writes).
    fn beside(&mut self, op: Op) {
        self.steps.push(Step { op, beside: true });
    }
    fn island(&mut self, i: Island) -> u32 {
        self.isl.push(i);
        self.isl.len() as u32 - 1
    }
}

impl Plan {
    fn build(m: &Mistral5Model, be: &'static MetalBackend) -> Option<Plan> {
        let c = &m.cfg;
        let (h, ns, eps, clamp) = (c.dim, c.streams, c.norm_eps, c.clamp);
        let mc = &c.moe;
        if ns > 8 || !h.is_multiple_of(4) || mc.top_k > 16 || mc.experts > 1024 || mc.top_k > mc.experts {
            return None;
        }
        let mut b = Builder::new(be)?;
        let g = &c.gdp;
        let (gq, gk, gv) = (
            g.heads * g.qk_dim,
            g.heads * g.householder * g.qk_dim,
            g.heads * g.householder * g.v_dim,
        );
        let inner = g.inner();
        let (aq, akv) = (c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim);
        // The streams turn over three buffers: a command buffer writes them at most twice and
        // never the ones it started from, so that it can run again.
        let x = [b.buf(ns * h), b.buf(ns * h), b.buf(ns * h)];
        let (xa, o, r) = (b.buf(h), b.buf(h), b.buf(h));
        // (A mixture's shortcut is read by the block after it has been read again for the
        // next one: two in turn.)
        let scs = [b.buf(h), b.buf(h)];
        let lats = [b.buf(mc.latent), b.buf(mc.latent)];
        let gp = [
            b.buf(gq),
            b.buf(gk),
            b.buf(gv),
            b.buf(inner),
            b.buf(g.heads),
            b.buf(g.heads * g.householder),
        ];
        let z = b.buf(inner);
        let (tq, tk, tv, att) = (b.buf(aq), b.buf(akv), b.buf(akv), b.buf(aq));
        let inter = m
            .layers
            .iter()
            .map(|l| match &l.ffn {
                Ffn::Dense(d) => d.inter,
                Ffn::Moe(e, ..) => e.shared.inter,
                Ffn::None => 0,
            })
            .max()
            .unwrap_or(0);
        let act = b.buf(inter);
        let (lg, sel, ylat) = (b.buf(mc.experts), b.buf(2 * mc.top_k), b.buf(mc.latent));
        let (ea, eo) = (b.buf(mc.top_k * mc.hidden), b.buf(mc.top_k * mc.latent));
        let out = b.buf(h);
        let (hid, logits) = (b.buf(h), b.buf(c.vocab_size));

        // The experts on the device: a release's, read in place, in memory and kept there.
        let on_device =
            experts_asked() && m.lockable() && b.keeps_resident() && mc.latent.is_multiple_of(32) && mc.hidden.is_multiple_of(32);
        let mut e = Emit {
            steps: Vec::new(),
            isl: Vec::new(),
        };
        let mut cur = 0;
        let mut experts = true;
        let nb = m.layers.len();
        for (l, layer) in m.layers.iter().enumerate() {
            let (sc, lat) = (scs[l % 2], lats[l % 2]);
            let id = e.island(Island::Capture { l, x: x[cur] });
            e.then(Op::Cut(id));
            let (w, norm) = (b.consts(&layer.conn.read), b.consts(&layer.norm));
            e.then(Op::Read {
                x: x[cur],
                w,
                norm,
                out: xa,
                h,
                ns,
                eps,
            });
            let moe = match &layer.ffn {
                Ffn::Moe(me, w, norm) => {
                    let (w, norm) = (b.consts(w), b.consts(norm));
                    e.beside(Op::Read {
                        x: x[cur],
                        w,
                        norm,
                        out: sc,
                        h,
                        ns,
                        eps,
                    });
                    Some(me)
                }
                _ => None,
            };
            // The mixer: its projections (and, beside them, the shortcut's to the experts'
            // latent space), the host's part, its output matrix.
            let down = match moe {
                Some(me) => Some(Op::Mv {
                    m: b.mat(&me.down, mc.latent, h)?,
                    x: sc,
                    y: lat,
                }),
                None => None,
            };
            match &layer.mixer {
                Mixer::Gdp(gd) => {
                    let ms = [
                        (&gd.q, gq),
                        (&gd.k, gk),
                        (&gd.v, gv),
                        (&gd.gate, inner),
                        (&gd.decay, g.heads),
                        (&gd.beta, g.heads * g.householder),
                    ];
                    for (i, (lin, n)) in ms.into_iter().enumerate() {
                        let op = Op::Mv {
                            m: b.mat(lin, n, h)?,
                            x: xa,
                            y: gp[i],
                        };
                        if i == 0 { e.then(op) } else { e.beside(op) }
                    }
                    if let Some(op) = down {
                        e.beside(op);
                    }
                    let id = e.island(Island::Gdp { l, p: gp, z });
                    e.then(Op::Host(id));
                }
                Mixer::Attn(a) => {
                    e.then(Op::Mv {
                        m: b.mat(&a.q, aq, h)?,
                        x: xa,
                        y: tq,
                    });
                    e.beside(Op::Mv {
                        m: b.mat(&a.k, akv, h)?,
                        x: xa,
                        y: tk,
                    });
                    e.beside(Op::Mv {
                        m: b.mat(&a.v, akv, h)?,
                        x: xa,
                        y: tv,
                    });
                    if let Some(op) = down {
                        e.beside(op);
                    }
                    let id = e.island(Island::Attn {
                        l,
                        xa,
                        q: tq,
                        k: tk,
                        v: tv,
                        att,
                    });
                    e.then(Op::Host(id));
                }
            }
            // A mixture's experts on the device where one buffer holds them, else on the
            // host beside the device's part of the block.
            let dev = moe
                .filter(|me| on_device && me.packed.len() == mc.experts)
                .and_then(|me| me.span.map(|s| (me, s)))
                .and_then(|(me, (at, len))| {
                    let (f, la) = (mc.hidden, mc.latent);
                    let sized = |p: &Packed, n: usize| p.codes.len() == n / 2 && p.scales.len() == n / 32;
                    me.packed
                        .iter()
                        .all(|p| sized(&p[0], f * la) && sized(&p[1], f * la))
                        .then_some(())?;
                    let base = b.wrap(at as *const u8, len)?;
                    let tab = |b: &mut Builder, w: usize| {
                        let offs: Vec<u64> = me
                            .packed
                            .iter()
                            .flat_map(|p| {
                                [
                                    (p[w].codes.as_ptr() as usize - at) as u64,
                                    (p[w].scales.as_ptr() as usize - at) as u64,
                                ]
                            })
                            .collect();
                        b.offsets(&offs)
                    };
                    Some((base, tab(&mut b, 0), tab(&mut b, 1)))
                });
            let hosted = moe.is_some() && dev.is_none();
            experts &= !hosted;
            if hosted {
                let id = e.island(Island::Routed { l, sc, lat, y: ylat });
                e.then(Op::Fork(id));
            }
            match &layer.mixer {
                Mixer::Gdp(gd) => e.then(Op::Mv {
                    m: b.mat(&gd.out, h, inner)?,
                    x: z,
                    y: o,
                }),
                Mixer::Attn(a) => e.then(Op::Mv {
                    m: b.mat(&a.o, h, aq)?,
                    x: att,
                    y: o,
                }),
            }
            let cw: Vec<f32> = layer.conn.keep.iter().chain(&layer.conn.write).copied().collect();
            let cw = b.consts(&cw);
            let next = (cur + 1) % 3;
            e.then(Op::Write {
                xi: x[cur],
                y: o,
                y2: None,
                c: cw,
                xo: x[next],
                h,
                ns,
            });
            cur = next;
            let Some(fc) = &layer.ffn_conn else {
                if moe.is_some() {
                    return None;
                }
                continue;
            };
            let (w, norm) = (b.consts(&fc.read), b.consts(&layer.ffn_norm));
            e.then(Op::Read {
                x: x[cur],
                w,
                norm,
                out: xa,
                h,
                ns,
                eps,
            });
            let mlp = match &layer.ffn {
                Ffn::Dense(d) => d,
                Ffn::Moe(me, ..) => &me.shared,
                Ffn::None => return None,
            };
            let (w1, w2) = (b.mat(&mlp.w1, mlp.inter, h)?, b.mat(&mlp.w2, h, mlp.inter)?);
            let mut y2 = None;
            match (moe, dev) {
                (Some(me), Some((base, t1, t2))) => {
                    // The shared expert and, beside it, the routed ones.
                    let router = b.consts(&me.router);
                    let bias = b.consts(&me.bias);
                    let norm = b.consts(&me.norm);
                    let up = b.mat(&me.up, h, mc.latent)?;
                    let (ne, k, f, la) = (mc.experts, mc.top_k, mc.hidden, mc.latent);
                    e.then(Op::Mv { m: w1, x: xa, y: act });
                    e.beside(Op::Router {
                        w: router,
                        x: sc,
                        out: lg,
                        h,
                        ne,
                    });
                    e.then(Op::Act {
                        a: act,
                        n: mlp.inter,
                        clamp,
                    });
                    e.beside(Op::Route {
                        logits: lg,
                        bias,
                        sel,
                        ne,
                        k,
                        scale: mc.scale,
                        on_logits: mc.bias_on_logits,
                    });
                    e.then(Op::Mv { m: w2, x: act, y: o });
                    e.beside(Op::Xp {
                        base,
                        tab: t1,
                        x: lat,
                        per_slot: false,
                        y: ea,
                        sel,
                        n_out: f,
                        n_in: la,
                        k,
                        act: Some(clamp),
                    });
                    e.then(Op::Xp {
                        base,
                        tab: t2,
                        x: ea,
                        per_slot: true,
                        y: eo,
                        sel,
                        n_out: la,
                        n_in: f,
                        k,
                        act: None,
                    });
                    e.then(Op::XSum {
                        o: eo,
                        sel,
                        norm,
                        y: ylat,
                        l: la,
                        k,
                        eps,
                    });
                    e.then(Op::Mv { m: up, x: ylat, y: r });
                    y2 = Some(r);
                }
                (Some(me), None) => {
                    e.then(Op::Mv { m: w1, x: xa, y: act });
                    e.then(Op::Act {
                        a: act,
                        n: mlp.inter,
                        clamp,
                    });
                    e.then(Op::Mv { m: w2, x: act, y: o });
                    e.then(Op::Join);
                    e.then(Op::Mv {
                        m: b.mat(&me.up, h, mc.latent)?,
                        x: ylat,
                        y: r,
                    });
                    y2 = Some(r);
                }
                _ => {
                    e.then(Op::Mv { m: w1, x: xa, y: act });
                    e.then(Op::Act {
                        a: act,
                        n: mlp.inter,
                        clamp,
                    });
                    e.then(Op::Mv { m: w2, x: act, y: o });
                }
            }
            let cw: Vec<f32> = fc.keep.iter().chain(&fc.write).copied().collect();
            let cw = b.consts(&cw);
            let next = (cur + 1) % 3;
            e.then(Op::Write {
                xi: x[cur],
                y: o,
                y2,
                c: cw,
                xo: x[next],
                h,
                ns,
            });
            cur = next;
        }
        let id = e.island(Island::Capture { l: nb, x: x[cur] });
        e.then(Op::Cut(id));
        let (w, norm) = (b.consts(&m.final_read), b.consts(&m.final_norm));
        e.then(Op::Read {
            x: x[cur],
            w,
            norm,
            out,
            h,
            ns,
            eps,
        });
        let body = 0..e.steps.len();
        e.then(Op::Mv {
            m: b.mat(&m.lm_head, c.vocab_size, h)?,
            x: hid,
            y: logits,
        });
        let head = body.end..e.steps.len();
        Some(Plan {
            eng: b.finish(e.steps)?,
            isl: e.isl,
            x0: x[0],
            out,
            body,
            head,
            hid,
            logits,
            experts,
        })
    }
}

impl Mistral5Model<'_> {
    /// The model's steps on the device, built at the first one: None where the device is not
    /// Metal, the steps are kept on the host, or the model has a part the kernels do not take
    /// (a matrix streamed from storage, a LoRA, a format without a kernel).
    fn dev_plan(&self) -> Option<&Plan> {
        if !asked() {
            return None;
        }
        let be = backend()?;
        self.dev
            .0
            .get_or_init(|| {
                let t0 = crate::clock::Instant::now();
                let p = Plan::build(self, be);
                if std::env::var_os("OXINFER_DEBUG").is_some() {
                    match &p {
                        Some(p) => eprintln!(
                            "[mistral 5 metal steps: built in {:.2} s, the routed experts on the {}]",
                            t0.elapsed().as_secs_f64(),
                            if p.experts { "device" } else { "host" }
                        ),
                        None => eprintln!("[mistral 5 metal steps: not for this model (the steps stay on the host)]"),
                    }
                }
                p
            })
            .as_ref()
    }

    /// [`Mistral5Model::metal_steps`].
    pub(super) fn dev_experts(&self) -> Option<bool> {
        self.dev_plan().map(|p| p.experts)
    }

    /// Rows a step of several sessions takes on the device (0: the steps are the host's).
    pub(super) fn dev_rows(&self) -> usize {
        self.dev_plan().map_or(0, |_| RMAX)
    }

    /// The blocks of a pass on the device, from the streams `x` (`[rows, streams * dim]`) to
    /// the final hidden states (`[rows, dim]`): `rows` consecutive tokens of `sess[0]` from
    /// position `start` (`seq`), or one token of each of `rows` sessions. `layers` and `feats`
    /// as [`Mistral5Model::forward_capture`]'s, `rec` what a recorded pass keeps. None (and
    /// nothing touched) where the pass is the host's.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dev_blocks(
        &self,
        sess: &mut [&mut Mistral5Session],
        x: &[f32],
        rows: usize,
        seq: bool,
        layers: &[usize],
        feats: &mut [f32],
        mut rec: Option<&mut Record>,
    ) -> Option<Vec<f32>> {
        let plan = self.dev_plan()?;
        if rows == 0 || rows > RMAX || sess.iter().any(|s| s.iv.active()) {
            return None;
        }
        let c = &self.cfg;
        let (h, ns) = (c.dim, c.streams);
        let g = &c.gdp;
        let sizes = [
            g.heads * g.qk_dim,
            g.heads * g.householder * g.qk_dim,
            g.heads * g.householder * g.v_dim,
            g.inner(),
            g.heads,
            g.heads * g.householder,
        ];
        let (aq, akv) = (c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim);
        let nf = layers.len();
        let _p = prof::phase(15, "steps on the device (with the host's recurrences and attention)");
        // The rows a call of the host's kernels takes: a short pass's tokens, or the sessions
        // of a step by halves beyond the 7 rows their step kernels were written for.
        let per = if seq || rows <= 7 { rows } else { rows.div_ceil(2) };
        // (The host's parts on the host's step kernels, whatever a product of as many rows
        // would be sent to the device from: the bits of a one-token step.)
        let mut on_host = |id: u32, a: &Arena| match &plan.isl[id as usize] {
            Island::Gdp { l, p, z } => {
                let Mixer::Gdp(gd) = &self.layers[*l].mixer else { unreachable!() };
                let v: Vec<Vec<f32>> = p.iter().zip(sizes).map(|(tb, n)| a.get(*tb, rows, n)).collect();
                let mut r = rec.as_deref_mut().map(|r| {
                    r.gdp.push(GdpRecord::default());
                    r.gdp.last_mut().unwrap()
                });
                let mut seqs: Vec<GdpSeq> = sess
                    .iter_mut()
                    .map(|s| match &mut s.blocks[*l] {
                        BlockState::Gdp { conv, state } => GdpSeq {
                            n: if seq { rows } else { 1 },
                            conv,
                            state,
                            rec: r.take(),
                        },
                        _ => unreachable!("session of another model"),
                    })
                    .collect();
                let zz = self.gdp_mix(gd, [&v[0], &v[1], &v[2], &v[3], &v[4], &v[5]], rows, &mut seqs);
                a.put(*z, sizes[3], &zz);
            }
            Island::Attn { l, xa, q, k, v, att } => {
                let Mixer::Attn(at) = &self.layers[*l].mixer else { unreachable!() };
                let (xa, q, k, v) = (a.get(*xa, rows, h), a.get(*q, rows, aq), a.get(*k, rows, akv), a.get(*v, rows, akv));
                let mut out = Vec::with_capacity(rows * aq);
                let mut r0 = 0;
                for ss in sess.chunks_mut(per) {
                    let n = if seq { rows } else { ss.len() };
                    let r = r0..r0 + n;
                    let mut seqs: Vec<(usize, usize, &mut LayerCache)> = ss
                        .iter_mut()
                        .map(|s| match &mut s.blocks[*l] {
                            BlockState::Attn(cache) => (if seq { rows } else { 1 }, s.pos, cache),
                            _ => unreachable!("session of another model"),
                        })
                        .collect();
                    out.extend(self.attn_mix(
                        at,
                        &xa[r.start * h..r.end * h],
                        q[r.start * aq..r.end * aq].to_vec(),
                        &k[r.start * akv..r.end * akv],
                        &v[r.start * akv..r.end * akv],
                        n,
                        &mut seqs,
                    ));
                    r0 += n;
                }
                a.put(*att, aq, &out);
            }
            Island::Routed { l, sc, lat, y } => {
                let Ffn::Moe(me, ..) = &self.layers[*l].ffn else { unreachable!() };
                let _unit = crate::stream::enter(&self.stream, *l);
                let _p = prof::phase(10, "routed experts (router, latent projections, experts)");
                let la = c.moe.latent;
                let (sc, lat) = (a.get(*sc, rows, h), a.get(*lat, rows, la));
                let out: Vec<f32> = sc
                    .chunks(per * h)
                    .zip(lat.chunks(per * la))
                    .flat_map(|(x, lat)| self.routed_from(*l, me, x, Some(lat.to_vec()), x.len() / h, None))
                    .collect();
                a.put(*y, la, &out);
            }
            Island::Capture { l, x } => {
                let xs = a.get(*x, rows, ns * h);
                for (k, _) in layers.iter().enumerate().filter(|e| e.1 == l) {
                    for ti in 0..rows {
                        let f = &mut feats[(ti * nf + k) * h..(ti * nf + k + 1) * h];
                        for s in xs[ti * ns * h..(ti + 1) * ns * h].chunks(h) {
                            axpy(f, 1.0 / ns as f32, s);
                        }
                    }
                }
            }
        };
        let mut host = |id: u32, a: &Arena| crate::gpu::on_cpu(|| on_host(id, a));
        let wants = |id: u32| matches!(&plan.isl[id as usize], Island::Capture { l, .. } if layers.contains(l));
        let mut out = plan.eng.run(
            plan.body.clone(),
            rows,
            |a| a.put(plan.x0, ns * h, &x[..rows * ns * h]),
            &mut host,
            &wants,
            |a| a.get(plan.out, rows, h),
        );
        pass_ran(&mut out);
        Some(out)
    }

    /// The logits of `t` hidden rows on the device, each row's its own (the output matrix on
    /// the kernels of a step). None where they are the host's.
    pub(super) fn dev_logits(&self, hidden: &[f32], t: usize) -> Option<Vec<f32>> {
        let plan = self.dev_plan()?;
        let (h, v) = (self.cfg.dim, self.cfg.vocab_size);
        if t == 0 || t > RMAX {
            return None;
        }
        let mut out = plan.eng.run(
            plan.head.clone(),
            t,
            |a| a.put(plan.hid, h, &hidden[..t * h]),
            &mut |_, _| {},
            &|_| false,
            |a| a.get(plan.logits, t, v),
        );
        pass_ran(&mut out);
        Some(out)
    }
}
