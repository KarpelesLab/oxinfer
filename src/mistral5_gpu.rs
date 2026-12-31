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
use crate::metal::mistral5::{Arena, Builder, Engine, GDP_MAX, GdpDims, Mix, Op, Pass, RMAX, Step, Tb, Wrap, pass_ran};

/// What a model keeps of its steps on the device: built at the first step.
#[derive(Default)]
pub(super) struct Steps(std::sync::OnceLock<Result<Plan, String>>);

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

/// A session's recurrent blocks as the device reads and writes them: the convolution inputs
/// and the states of each block where the session has them, wrapped at the session's first
/// step on the device and for as long as they stay where they are. A copy of a session
/// starts without them (its blocks are other memory).
#[derive(Default)]
pub(super) struct SessBufs(Option<Held>);

struct Held {
    be: &'static MetalBackend,
    /// Per recurrent block: the addresses of its convolution inputs and state, and their
    /// buffers.
    blocks: Vec<(usize, usize, Wrap, Wrap)>,
}

// SAFETY: the buffers are Metal objects used under the session's `&mut` and released once.
unsafe impl Send for Held {}
unsafe impl Sync for Held {}

impl Drop for Held {
    fn drop(&mut self) {
        let ws: Vec<Wrap> = self.blocks.iter().flat_map(|b| [b.2, b.3]).collect();
        crate::metal::mistral5::unwrap(self.be, &ws);
    }
}

impl Clone for SessBufs {
    fn clone(&self) -> Self {
        SessBufs(None)
    }
}

impl SessBufs {
    /// The buffers of `blocks`' recurrent ones, in block order: those held if the blocks are
    /// where they were, else wrapped anew. None where the device does not take them.
    fn of(&mut self, be: &'static MetalBackend, blocks: &mut [BlockState]) -> Option<Vec<(Wrap, Wrap)>> {
        let at: Vec<(usize, usize, usize, usize)> = blocks
            .iter()
            .filter_map(|b| match b {
                BlockState::Gdp { conv, state } => Some((conv.as_ptr() as usize, conv.len() * 4, state.as_ptr() as usize, state.len() * 4)),
                _ => None,
            })
            .collect();
        let held = self
            .0
            .as_ref()
            .is_some_and(|h| h.blocks.len() == at.len() && h.blocks.iter().zip(&at).all(|(b, a)| (b.0, b.1) == (a.0, a.2)));
        if !held {
            self.0 = None;
            let mut h = Held { be, blocks: Vec::new() };
            for &(c, cl, s, sl) in &at {
                // (No inputs kept by a convolution of one tap: its page all the same.)
                let cw = crate::metal::mistral5::wrap(be, c as *const u8, cl.max(4))?;
                let Some(sw) = crate::metal::mistral5::wrap(be, s as *const u8, sl) else {
                    crate::metal::mistral5::unwrap(be, &[cw]);
                    return None;
                };
                h.blocks.push((c, s, cw, sw));
            }
            let ws: Vec<Wrap> = h.blocks.iter().flat_map(|b| [b.2, b.3]).collect();
            crate::metal::mistral5::resident(be, &ws, true);
            self.0 = Some(h);
        }
        Some(self.0.as_ref()?.blocks.iter().map(|b| (b.2, b.3)).collect())
    }
}

pub(super) struct Plan {
    be: &'static MetalBackend,
    /// The recurrent blocks' projections (queries, keys, values, gate, decay, strengths) where
    /// the recurrences are the device's: a block's own rows of the arena, which a recorded
    /// pass reads after it and going back inside one fills again. Empty: the host's.
    gdp: Vec<[Tb; 6]>,
    /// The recurrences alone, every block's beside the others: going back inside a recorded
    /// pass ([`Mistral5Model::dev_replay`]).
    replay: std::ops::Range<usize>,
    /// The engine, and what is kept in memory for it (read through the plan itself).
    keep: std::sync::Arc<Keep>,
    isl: Vec<Island>,
    /// The streams a pass starts from, and its final hidden states.
    x0: Tb,
    out: Tb,
    body: std::ops::Range<usize>,
    /// The blocks again with every mixture's routed experts on the host, where `body` has any
    /// on the device: what a pass runs once they were given back ([`Keep::give_back`]).
    body_host: Option<std::ops::Range<usize>>,
    /// Where the routed experts are computed and why, for the load's report.
    why: String,
    /// The output matrix, from `hid` to `logits`, where the device has it.
    head: Option<std::ops::Range<usize>>,
    hid: Tb,
    logits: Tb,
    /// The routed experts of every mixture are the device's.
    experts: bool,
    /// Each block's routed experts as a prompt's pass runs them on the device.
    mixes: Vec<Option<Mix>>,
}

/// A plan's engine and the experts the device keeps in memory for it: shared with the thread
/// that watches the system's memory pressure while they are kept ([`Keep::watch`]).
pub(super) struct Keep {
    eng: Engine,
    /// Whether the plan has a body with the experts on the host (something to give back).
    hosted: bool,
    /// The bytes of the mapped files the device keeps in memory for the experts.
    xbytes: usize,
    /// Whether the experts were given back; a pass holds it for reading.
    given_back: std::sync::RwLock<bool>,
    /// When the system's memory pressure was last asked and when experts given back may
    /// return (ms since the plan was built), and how long they stay away the next time
    /// (doubled each time, up to an hour).
    asked_at: std::sync::atomic::AtomicU64,
    back_at: std::sync::atomic::AtomicU64,
    away_ms: std::sync::atomic::AtomicU64,
    born: crate::clock::Instant,
}

impl std::ops::Deref for Plan {
    type Target = Keep;
    fn deref(&self) -> &Keep {
        &self.keep
    }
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

/// Whether the recurrences are the device's where its kernel takes the block's sizes
/// (`OXINFER_MISTRAL5_DEVICE_GDP=0`: the host's, between two command buffers).
fn gdp_asked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_MISTRAL5_DEVICE_GDP").map_or(true, |v| v.trim() != "0"))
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
    /// The next `n` of `side` (fewer where it has fewer), each beside what was pushed before.
    fn beside_from(&mut self, side: &mut std::collections::VecDeque<Op>, n: usize) {
        for _ in 0..n {
            if let Some(op) = side.pop_front() {
                self.beside(op);
            }
        }
    }
    fn island(&mut self, i: Island) -> u32 {
        self.isl.push(i);
        self.isl.len() as u32 - 1
    }
}

impl Plan {
    /// The plan, or why the steps stay on the host.
    fn build(m: &Mistral5Model, be: &'static MetalBackend) -> Result<Plan, String> {
        let mut why = match m.stream.is_some() {
            true => "the checkpoint's blocks are streamed from storage: the device reads only what stays in memory",
            false => "a part of the model is not taken by the kernels of its steps (OXINFER_DEBUG=1 names a matrix)",
        }
        .to_string();
        Plan::build_on(m, be, &mut why).ok_or(why)
    }

    fn build_on(m: &Mistral5Model, be: &'static MetalBackend, why_not: &mut String) -> Option<Plan> {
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
        if std::env::var_os("OXINFER_DEBUG").is_some() {
            let spans: Vec<_> = m
                .layers
                .iter()
                .filter_map(|l| match &l.ffn {
                    Ffn::Moe(me, ..) => Some(me.spans.iter().map(|s| s.1 >> 20).collect::<Vec<_>>()),
                    _ => None,
                })
                .collect();
            eprintln!(
                "[mistral 5 metal steps: experts asked {}, streamed {}, fits memory {}, residency sets {}, MiB of each mixture's experts by file {spans:?}]",
                experts_asked(),
                m.stream.is_some(),
                m.fits_memory,
                b.keeps_resident()
            );
        }
        let mut e = Emit {
            steps: Vec::new(),
            isl: Vec::new(),
        };
        // The recurrences on the device: a head's values a thread each, within the kernel's
        // arrays.
        let gdp_dev = gdp_asked()
            && (1..=GDP_MAX.0).contains(&g.qk_dim)
            && (2..=GDP_MAX.1).contains(&g.v_dim)
            && (1..=GDP_MAX.2).contains(&g.householder)
            && (1..=8).contains(&g.kernel);
        let mut gdp: Vec<[Tb; 6]> = Vec::new();
        let mut dims: Vec<GdpDims> = Vec::new();
        let mut experts = true;
        let nb = m.layers.len();
        let clamp_at = b.consts(&[clamp]);
        // (A mixture's logits are read after the block's host part, by a command buffer that
        // may run again once the next block's are written: two in turn, as the shortcuts.)
        let lgs = [lg, b.buf(mc.experts)];
        // A block's last write, which the reads of the next one (or the final one) follow in
        // the same kernel: the streams it reads and writes, what it adds, `keep` then `write`.
        struct Last {
            xi: Tb,
            y: Tb,
            y2: Option<Tb>,
            kw: Vec<f32>,
            xo: Tb,
        }
        // The write `w` and the reads `rd` (weights, norm, output) of what it wrote.
        fn write_read(e: &mut Emit, b: &mut Builder, w: Last, rd: &[(&[f32], usize, Tb)], dims: (usize, usize, f32)) {
            let (h, ns, eps) = dims;
            let c: Vec<f32> = w.kw.iter().chain(rd.iter().flat_map(|r| r.0)).copied().collect();
            e.then(Op::Wr {
                xi: w.xi,
                y: w.y,
                y2: w.y2,
                c: b.consts(&c),
                xo: w.xo,
                nr: rd.len(),
                norm: [rd[0].1, rd[rd.len() - 1].1],
                out: [rd[0].2, rd[rd.len() - 1].2],
                h,
                ns,
                eps,
            });
        }
        let mut bodies: Vec<std::ops::Range<usize>> = Vec::new();
        let mut xbytes = 0;
        let mut mixes: Vec<Option<Mix>> = vec![None; m.layers.len()];
        // The blocks, then (where a mixture's experts are the device's) the blocks again with
        // all of them on the host: the same buffers, for a pass after the experts were given
        // back to the system.
        for force_host in [false, true] {
            if force_host && xbytes == 0 {
                break;
            }
            let start = e.steps.len();
            let mut cur = 0;
            let mut ord = 0;
            let mut last: Option<Last> = None;
            for (l, layer) in m.layers.iter().enumerate() {
                let (sc, lat, lg) = (scs[l % 2], lats[l % 2], lgs[l % 2]);
                // The block's reads: the mixer's and, of a mixture, the shortcut's.
                let norm = b.consts(&layer.norm);
                let mut reads: Vec<(&[f32], usize, Tb)> = vec![(&layer.conn.read, norm, xa)];
                let moe = match &layer.ffn {
                    Ffn::Moe(me, w, norm) => {
                        reads.push((w, b.consts(norm), sc));
                        Some(me)
                    }
                    _ => None,
                };
                match last.take() {
                    Some(w) => write_read(&mut e, &mut b, w, &reads, (h, ns, eps)),
                    None => {
                        for (i, &(w, norm, out)) in reads.iter().enumerate() {
                            let op = Op::Read {
                                x: x[cur],
                                w: b.consts(w),
                                norm,
                                out,
                                h,
                                ns,
                                eps,
                            };
                            if i == 0 { e.then(op) } else { e.beside(op) }
                        }
                    }
                }
                let id = e.island(Island::Capture { l, x: x[cur] });
                e.then(Op::Cut(id));
                // A mixture's experts on the device where one buffer holds them, else on the
                // host beside the device's part of the block.
                let dev = moe
                    .filter(|me| on_device && !force_host && me.packed.len() == mc.experts && (1..=2).contains(&me.spans.len()))
                    .and_then(|me| {
                        let (f, la) = (mc.hidden, mc.latent);
                        let sized = |p: &Packed, n: usize| p.codes.len() == n / 2 && p.scales.len() == n / 32;
                        me.packed
                            .iter()
                            .all(|p| sized(&p[0], f * la) && sized(&p[1], f * la))
                            .then_some(())?;
                        // (A mixture over two files of a release: a buffer each, the second one's
                        // tensors marked in the table.)
                        let first = b.wrap(me.spans[0].0 as *const u8, me.spans[0].1)?;
                        let base = match me.spans.get(1) {
                            Some(sp) => [first, b.wrap(sp.0 as *const u8, sp.1)?],
                            None => [first, first],
                        };
                        let at = |m: &[u8]| -> Option<u64> {
                            let a = m.as_ptr() as usize;
                            let i = me.spans.iter().position(|sp| sp.0 <= a && a + m.len() <= sp.0 + sp.1)?;
                            Some((a - me.spans[i].0) as u64 | (i as u64) << 63)
                        };
                        let tab = |b: &mut Builder, w: usize| -> Option<usize> {
                            let mut offs = Vec::with_capacity(2 * me.packed.len());
                            for p in &me.packed {
                                offs.push(at(p[w].codes)?);
                                offs.push(at(p[w].scales)?);
                            }
                            Some(b.offsets(&offs))
                        };
                        let (t1, t2) = (tab(&mut b, 0)?, tab(&mut b, 1)?);
                        xbytes += me.spans.iter().map(|sp| sp.1).sum::<usize>();
                        let norm = b.consts(&me.norm);
                        mixes[l] = Some(Mix {
                            base,
                            tabs: [t1, t2],
                            ne: mc.experts,
                            norm,
                            f,
                            l: la,
                            k: mc.top_k,
                            clamp,
                            eps,
                        });
                        Some((base, t1, t2, norm))
                    });
                let hosted = moe.is_some() && dev.is_none();
                if !force_host {
                    experts &= !hosted;
                }
                // The routed experts' own chain, from the shortcut to their output `r`: on the
                // device each of its operations runs beside one of the block's (`side`), which
                // neither reads what it writes nor writes what it reads.
                let mut side: std::collections::VecDeque<Op> = std::collections::VecDeque::new();
                let mut y2 = None;
                if let Some(me) = moe {
                    side.push_back(Op::Mv {
                        m: b.mat(&me.down, mc.latent, h)?,
                        x: sc,
                        y: lat,
                        act: None,
                    });
                    let up = Op::Mv {
                        m: b.mat(&me.up, h, mc.latent)?,
                        x: ylat,
                        y: r,
                        act: None,
                    };
                    y2 = Some(r);
                    if let Some((base, t1, t2, norm)) = dev {
                        let (ne, k, f, la) = (mc.experts, mc.top_k, mc.hidden, mc.latent);
                        side.push_back(Op::Router {
                            w: b.consts(&me.router),
                            x: sc,
                            out: lg,
                            h,
                            ne,
                        });
                        side.push_back(Op::Route {
                            logits: lg,
                            bias: b.consts(&me.bias),
                            sel,
                            ne,
                            k,
                            scale: mc.scale,
                            on_logits: mc.bias_on_logits,
                        });
                        side.push_back(Op::Xp {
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
                        side.push_back(Op::Xp {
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
                        side.push_back(Op::XSum {
                            o: eo,
                            sel,
                            norm,
                            y: ylat,
                            l: la,
                            k,
                            eps,
                        });
                    }
                    side.push_back(up);
                }
                // The mixer: its projections (and, beside them, the shortcut's to the experts'
                // latent space and the router), the recurrence or the host's attention, its
                // output matrix.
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
                        // (The device's recurrence: the block's own rows, see `Plan::gdp`.)
                        let gp = match gdp.get(ord) {
                            Some(g) => *g,
                            None if gdp_dev => ms.map(|(_, n)| b.buf(n)),
                            None => gp,
                        };
                        for (i, (lin, n)) in ms.into_iter().enumerate() {
                            let op = Op::Mv {
                                m: b.mat(lin, n, h)?,
                                x: xa,
                                y: gp[i],
                                act: None,
                            };
                            if i == 0 { e.then(op) } else { e.beside(op) }
                        }
                        e.beside_from(&mut side, if dev.is_some() { 2 } else { 1 });
                        // (The host's experts beside the device's part of the block from here,
                        // or from after the host's recurrence.)
                        let fork = |e: &mut Emit| {
                            if hosted {
                                let id = e.island(Island::Routed { l, sc, lat, y: ylat });
                                e.then(Op::Fork(id));
                            }
                        };
                        if gdp_dev {
                            fork(&mut e);
                            let d = GdpDims {
                                nh: g.heads,
                                r: g.householder,
                                dk: g.qk_dim,
                                dv: g.v_dim,
                                kn: g.kernel,
                                update_major: c.update_major,
                                decay_min: g.decay_min,
                                eps,
                                conv_w: b.consts(&gd.conv_w),
                                a: b.consts(&gd.a),
                                dt_bias: b.consts(&gd.dt_bias),
                                norm: b.consts(&gd.norm),
                            };
                            e.then(Op::Gdp { ord, p: gp, z, d });
                            if gdp.len() == ord {
                                gdp.push(gp);
                                dims.push(d);
                            }
                            ord += 1;
                            if !hosted {
                                e.beside_from(&mut side, 1);
                            }
                        } else {
                            let id = e.island(Island::Gdp { l, p: gp, z });
                            e.then(Op::Host(id));
                            fork(&mut e);
                        }
                        e.then(Op::Mv {
                            m: b.mat(&gd.out, h, inner)?,
                            x: z,
                            y: o,
                            act: None,
                        });
                    }
                    Mixer::Attn(a) => {
                        e.then(Op::Mv {
                            m: b.mat(&a.q, aq, h)?,
                            x: xa,
                            y: tq,
                            act: None,
                        });
                        e.beside(Op::Mv {
                            m: b.mat(&a.k, akv, h)?,
                            x: xa,
                            y: tk,
                            act: None,
                        });
                        e.beside(Op::Mv {
                            m: b.mat(&a.v, akv, h)?,
                            x: xa,
                            y: tv,
                            act: None,
                        });
                        e.beside_from(&mut side, if dev.is_some() { 2 } else { 1 });
                        let id = e.island(Island::Attn {
                            l,
                            xa,
                            q: tq,
                            k: tk,
                            v: tv,
                            att,
                        });
                        e.then(Op::Host(id));
                        if hosted {
                            let id = e.island(Island::Routed { l, sc, lat, y: ylat });
                            e.then(Op::Fork(id));
                        }
                        e.then(Op::Mv {
                            m: b.mat(&a.o, h, aq)?,
                            x: att,
                            y: o,
                            act: None,
                        });
                    }
                }
                // (The host's experts end before their output is read: the join. Then `up`.)
                let beside = |e: &mut Emit, side: &mut std::collections::VecDeque<Op>| {
                    if !hosted {
                        e.beside_from(side, 1);
                    }
                };
                beside(&mut e, &mut side);
                let kw: Vec<f32> = layer.conn.keep.iter().chain(&layer.conn.write).copied().collect();
                let next = (cur + 1) % 3;
                let w = Last {
                    xi: x[cur],
                    y: o,
                    y2: None,
                    kw,
                    xo: x[next],
                };
                cur = next;
                let Some(fc) = &layer.ffn_conn else {
                    if moe.is_some() {
                        return None;
                    }
                    last = Some(w);
                    continue;
                };
                let norm = b.consts(&layer.ffn_norm);
                write_read(&mut e, &mut b, w, &[(&fc.read, norm, xa)], (h, ns, eps));
                beside(&mut e, &mut side);
                let mlp = match &layer.ffn {
                    Ffn::Dense(d) => d,
                    Ffn::Moe(me, ..) => &me.shared,
                    Ffn::None => return None,
                };
                e.then(Op::Mv {
                    m: b.mat(&mlp.w1, mlp.inter, h)?,
                    x: xa,
                    y: act,
                    act: Some(clamp_at),
                });
                beside(&mut e, &mut side);
                e.then(Op::Mv {
                    m: b.mat(&mlp.w2, h, mlp.inter)?,
                    x: act,
                    y: o,
                    act: None,
                });
                beside(&mut e, &mut side);
                if hosted {
                    e.then(Op::Join);
                }
                while let Some(op) = side.pop_front() {
                    e.then(op);
                }
                let kw: Vec<f32> = fc.keep.iter().chain(&fc.write).copied().collect();
                let next = (cur + 1) % 3;
                last = Some(Last {
                    xi: x[cur],
                    y: o,
                    y2,
                    kw,
                    xo: x[next],
                });
                cur = next;
            }
            let norm = b.consts(&m.final_norm);
            match last.take() {
                Some(w) => write_read(&mut e, &mut b, w, &[(&m.final_read, norm, out)], (h, ns, eps)),
                None => e.then(Op::Read {
                    x: x[cur],
                    w: b.consts(&m.final_read),
                    norm,
                    out,
                    h,
                    ns,
                    eps,
                }),
            }
            let id = e.island(Island::Capture { l: nb, x: x[cur] });
            e.then(Op::Cut(id));
            bodies.push(start..e.steps.len());
        }
        let body = bodies[0].clone();
        let body_host = bodies.get(1).cloned();
        let moes = m.layers.iter().filter(|l| matches!(l.ffn, Ffn::Moe(..))).count();
        // With the experts on the host a step stops twice a mixture for them, which bounds it
        // (30 to 33 tok/s for Nano on an M3 Ultra whatever the trunk's format): the host's own
        // steps on 4-bit weights are faster than that (39.7 for `--quant q4`, 31.5 against
        // 30.1 for a `Q4_K_M` file), on the release's bf16 (20.5) and on 8-bit ones (28.1)
        // slower. So by the bits a weight of the feed-forwards' first matrices.
        let (mut bytes, mut weights) = (0usize, 0usize);
        for l in &m.layers {
            if let Ffn::Dense(f) | Ffn::Moe(Moe { shared: f, .. }, ..) = &l.ffn {
                bytes += f.w1.bytes();
                weights += f.inter * h;
            }
        }
        if moes > 0 && !experts && (8 * bytes) < 6 * weights {
            *why_not = "with the routed experts on the CPU the CPU's steps are the faster ones on 4-bit weights".to_string();
            return None;
        }
        let why = if moes == 0 {
            String::new()
        } else if experts {
            format!(
                "the routed experts read in place on the device ({:.1} GB of the mapped checkpoint kept in memory for it; given back, \
                 and computed on the CPU, while the system reports memory pressure)",
                xbytes as f64 / 1e9
            )
        } else {
            let reason = if !experts_asked() {
                "OXINFER_MISTRAL5_DEVICE_EXPERTS=0"
            } else if m.stream.is_some() {
                "the checkpoint is streamed from storage"
            } else if !m.fits_memory {
                "the checkpoint is larger than memory"
            } else if !b.keeps_resident() {
                "no residency sets on this system"
            } else {
                "they are not all MXFP4 tensors of mapped files"
            };
            format!("the routed experts on the CPU beside it ({reason})")
        };
        // (The output matrix of a streamed checkpoint stays the host's.)
        let head = b.mat(&m.lm_head, c.vocab_size, h).map(|m| {
            e.then(Op::Mv {
                m,
                x: hid,
                y: logits,
                act: None,
            });
            e.steps.len() - 1..e.steps.len()
        });
        let at = e.steps.len();
        // (A replay's outputs are read by nothing: each block's go where its gate was read.)
        for (ord, (&p, &d)) in gdp.iter().zip(&dims).enumerate() {
            e.beside(Op::Gdp { ord, p, z: p[3], d });
        }
        let replay = at..e.steps.len();
        let keep = std::sync::Arc::new(Keep {
            eng: b.finish(e.steps)?,
            hosted: body_host.is_some(),
            xbytes,
            given_back: std::sync::RwLock::new(false),
            asked_at: std::sync::atomic::AtomicU64::new(0),
            back_at: std::sync::atomic::AtomicU64::new(0),
            away_ms: std::sync::atomic::AtomicU64::new(60_000),
            born: crate::clock::Instant::now(),
        });
        Keep::watch(&keep);
        Some(Plan {
            be,
            gdp,
            replay,
            keep,
            body_host,
            why,
            isl: e.isl,
            x0: x[0],
            out,
            body,
            head,
            hid,
            logits,
            experts,
            mixes,
        })
    }
}

impl Keep {
    /// Watches the system's memory pressure for as long as the plan lives, where it keeps
    /// experts in memory: a pass asks too ([`Keep::mind_pressure`]), but a model that is
    /// served and idle runs none, and would keep them whatever is loaded beside it. (It does
    /// not make the giving back fast enough for a load that takes 5 GB a second: see
    /// docs/mistral-5.md.)
    fn watch(keep: &std::sync::Arc<Keep>) {
        if !keep.hosted || keep.xbytes == 0 {
            return;
        }
        let weak = std::sync::Arc::downgrade(keep);
        let spawned = std::thread::Builder::new().name("mistral5-memory".into()).spawn(move || {
            loop {
                std::thread::sleep(std::time::Duration::from_millis(50));
                let Some(k) = weak.upgrade() else { return };
                k.mind_pressure();
            }
        });
        if let Err(e) = spawned {
            crate::gpu::warn(format!(
                "Mistral 5 on Metal: no thread to watch the memory pressure ({e}): asked at each pass only"
            ));
        }
    }

    /// Gives the experts' pages back to the system (a buffer the device has read keeps its
    /// pages in memory for as long as it lives): from the next pass on the routed experts are
    /// the host's, read from the mapped files as any reader does, until [`Keep::take_back`].
    fn give_back(&self, because: &str) {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.hosted {
            return;
        }
        let mut gone = self.given_back.write().unwrap_or_else(|p| p.into_inner());
        if *gone {
            return;
        }
        *gone = true;
        self.eng.give_back();
        let away = self.away_ms.load(Relaxed);
        self.back_at.store(self.born.elapsed().as_millis() as u64 + away, Relaxed);
        self.away_ms.store((away * 2).min(3_600_000), Relaxed);
        eprintln!(
            "[Mistral 5 on Metal: {because}: the {:.1} GB of routed experts the device kept in memory are given back to the system \
             and computed on the CPU, slower (the same replies within rounding); they return once memory has been free again \
             for {} s]",
            self.xbytes as f64 / 1e9,
            away / 1000
        );
    }

    /// The experts on the device again: whether it has them.
    fn take_back(&self, because: &str) -> bool {
        let mut gone = self.given_back.write().unwrap_or_else(|p| p.into_inner());
        if *gone && self.eng.take_back() {
            *gone = false;
            eprintln!(
                "[Mistral 5 on Metal: {because}: the routed experts are read in place on the device again ({:.1} GB kept in memory)]",
                self.xbytes as f64 / 1e9
            );
        }
        !*gone
    }

    /// [`Keep::give_back`] when the system reports memory pressure, and [`Keep::take_back`]
    /// once there has been none for a while and the experts fit what is free beside the
    /// system's reserve and a tenth of the memory (asked at most every 40 ms: two sysctls).
    fn mind_pressure(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.hosted {
            return;
        }
        let now = self.born.elapsed().as_millis() as u64;
        let last = self.asked_at.load(Relaxed);
        if now < last + 40 || self.asked_at.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
            return;
        }
        let pressed = crate::platform::memory_pressure().is_some_and(|l| l >= 2);
        let gone = *self.given_back.read().unwrap_or_else(|p| p.into_inner());
        if pressed && !gone {
            self.give_back("the system reports memory pressure");
        } else if gone {
            // (Short, or not room enough yet: the wait starts again.)
            let room = crate::platform::total_memory().map_or(0, |t| t / 10) + crate::platform::memory_reserve();
            let free = !pressed && crate::platform::free_memory().is_some_and(|f| f >= self.xbytes as u64 + room);
            if !free {
                let away = self.away_ms.load(Relaxed) / 2;
                self.back_at.store(now + away, Relaxed);
            } else if now >= self.back_at.load(Relaxed) {
                self.take_back("memory is free again");
            }
        }
    }
}

/// Whether a release of `bytes` that the general rule would stream (over 60% of memory) is
/// kept in memory whole on this machine, and why, as a line for the load: where the steps run
/// on a Metal device that reads the routed experts in place (some 50% faster than with the
/// experts on the host, see docs/mistral-5.md), the checkpoint is at most 70% of memory (what
/// streaming would let the page cache hold of it) and fits what is free now beside the system's
/// reserve (waited for while memory is being freed). What the 60% rule protects, memory for what is loaded later, is kept by giving the
/// experts back when the system reports pressure ([`Keep::give_back`]).
pub(super) fn kept_whole(bytes: u64) -> Option<String> {
    let be = backend()?;
    if !(asked() && experts_asked() && be.has_residency()) {
        return None;
    }
    let total = crate::platform::total_memory()?;
    let mut free = crate::platform::free_memory()?;
    let calm = || crate::platform::memory_pressure().is_none_or(|l| l < 2);
    if bytes as f64 > 0.7 * total as f64 || !calm() {
        return None;
    }
    // What a process that has just ended kept in memory (another load of this model: its
    // experts, which the device held) comes back over a second or two: while what is free
    // grows, wait for it, up to 5 s, rather than stream for as long as this load lives.
    let need = bytes + crate::platform::memory_reserve();
    let t0 = crate::clock::Instant::now();
    let (mut last, mut still) = (free, 0);
    while free < need && still < 3 && t0.elapsed().as_secs_f64() < 5.0 {
        std::thread::sleep(std::time::Duration::from_millis(100));
        free = crate::platform::free_memory()?;
        still = if free > last + (64 << 20) { 0 } else { still + 1 };
        last = last.max(free);
    }
    (free >= need && calm()).then(|| {
        format!(
            "the {:.0} GB checkpoint is over 60% of memory and is kept in memory all the same ({:.0} GB free now): the Metal device \
             reads its routed experts in place, and they are given back if the system reports memory pressure (--stream streams it)",
            bytes as f64 / 1e9,
            free as f64 / 1e9
        )
    })
}

impl Mistral5Model<'_> {
    /// The model's steps on the device, built at the first one: None where the device is not
    /// Metal, the steps are kept on the host, or the model has a part the kernels do not take
    /// (a matrix streamed from storage, a LoRA, a format without a kernel).
    fn dev_plan(&self) -> Option<&Plan> {
        self.dev_built()?.as_ref().ok()
    }

    /// The plan or why there is none; None where the device is not Metal or the steps were
    /// asked on the host.
    fn dev_built(&self) -> Option<&Result<Plan, String>> {
        if !asked() {
            return None;
        }
        let be = backend()?;
        Some(self.dev.0.get_or_init(|| {
            let t0 = crate::clock::Instant::now();
            let p = Plan::build(self, be);
            if std::env::var_os("OXINFER_DEBUG").is_some() {
                match &p {
                    Ok(p) => eprintln!(
                        "[mistral 5 metal steps: built in {:.2} s, the routed experts on the {}]",
                        t0.elapsed().as_secs_f64(),
                        if p.experts { "device" } else { "host" }
                    ),
                    Err(why) => eprintln!("[mistral 5 metal steps: the steps stay on the host: {why}]"),
                }
            }
            p
        }))
    }

    /// The routed experts of block `block` on the `t` tokens of a prompt's pass, on the
    /// device where it reads them in place ([`Engine::experts`]): `routes` each token's
    /// experts and weights, `lat` the shortcut in the experts' latent space; the result as
    /// [`Mistral5Model::routed`] gives it. None where the host computes them: no plan, the
    /// experts on the host or given back, `OXINFER_MISTRAL5_DEVICE_EXPERTS=steps`.
    pub(super) fn dev_routed(&self, block: usize, routes: &[Vec<(usize, f32)>], lat: &[f32], t: usize) -> Option<Vec<f32>> {
        static STEPS_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *STEPS_ONLY.get_or_init(|| std::env::var("OXINFER_MISTRAL5_DEVICE_EXPERTS").is_ok_and(|v| v.trim() == "steps")) {
            return None;
        }
        let plan = self.dev_plan()?;
        let mx = plan.mixes.get(block)?.as_ref()?;
        // (The experts stay where they are for the call.)
        plan.mind_pressure();
        let gone = plan.given_back.read().unwrap_or_else(|e| e.into_inner());
        if *gone || routes.len() != t || routes.iter().any(|r| r.len() != mx.k) {
            return None;
        }
        // A token's experts in the order of the file, as the host adds them.
        let k = mx.k;
        let mut sel = vec![0u32; t * 2 * k];
        let mut r = Vec::with_capacity(k);
        for (route, s) in routes.iter().zip(sel.chunks_mut(2 * k)) {
            r.clone_from(route);
            r.sort_unstable_by_key(|x| x.0);
            for (j, &(e, w)) in r.iter().enumerate() {
                s[j] = e as u32;
                s[k + j] = w.to_bits();
            }
        }
        let mut y = vec![0f32; t * mx.l];
        let _p = prof::phase(20, "routed experts of a prompt's pass on the device");
        if !plan.eng.experts(mx, lat, &sel, t, &mut y) {
            return None;
        }
        pass_ran(&mut y);
        Some(y)
    }

    /// [`Mistral5Model::metal_steps`].
    pub(super) fn dev_experts(&self) -> Option<bool> {
        self.dev_plan()
            .map(|p| p.experts && !*p.given_back.read().unwrap_or_else(|e| e.into_inner()))
    }

    /// [`Mistral5Model::metal_note`].
    pub(super) fn dev_note(&self) -> Option<String> {
        let p = match self.dev_built()? {
            Ok(p) => p,
            Err(why) => return Some(format!("the steps on the CPU ({why})")),
        };
        let mut s = "the steps as a few command buffers on the device".to_string();
        if !p.why.is_empty() {
            s.push_str(", ");
            s.push_str(&p.why);
        }
        Some(s)
    }

    /// [`Mistral5Model::metal_give_back`].
    pub(super) fn dev_give_back(&self, back: bool) -> bool {
        match self.dev_plan() {
            Some(p) if back => p.take_back("asked to"),
            Some(p) => {
                p.give_back("asked to");
                false
            }
            None => false,
        }
    }

    /// Rows a step of several sessions takes on the device (0: the steps are the host's).
    pub(super) fn dev_rows(&self) -> usize {
        self.dev_plan().map_or(0, |_| RMAX)
    }

    /// Rows the output projection can read together. A streamed head
    /// can stay on the host even when the trunk runs on the device.
    pub(super) fn dev_head_rows(&self) -> usize {
        self.dev_plan().filter(|p| p.head.is_some()).map_or(0, |_| RMAX)
    }

    /// A token per session. Project the index keys and queries together,
    /// then select within each session's cache. Run all the rows through
    /// each phase of attention in one parallel pass.
    fn attention_rows(
        &self,
        sess: &mut [&mut Mistral5Session],
        l: usize,
        ix: &Indexer,
        [mut xa, mut q, k, v]: [Vec<f32>; 4],
        per: usize,
    ) -> Scratch {
        let (n, h, d, ni) = (sess.len(), self.cfg.dim, ix.cfg.dim, ix.cfg.heads);
        let (nh, nk, hd) = (self.cfg.n_heads, self.cfg.n_kv_heads, self.cfg.head_dim);
        let (kv, rep) = (nk * hd, nh / nk);
        let mut sel = Vec::with_capacity(n);
        let mut caches: Vec<&LayerCache> = Vec::with_capacity(n);
        for (ss, x) in sess.chunks_mut(per).zip(xa.chunks_mut(per * h)) {
            let keys = self.index_keys(ix, x, ss.len());
            let sparse = ss.iter().any(|s| s.pos >= ix.cfg.topk);
            let queries = sparse.then(|| self.index_queries(ix, x, ss.len()));
            for (i, s) in ss.iter_mut().enumerate() {
                let BlockState::Attn(cache) = &mut s.blocks[l] else {
                    unreachable!("session of another model")
                };
                debug_assert_eq!(s.pos, cache.len);
                cache.aux_push(&keys[i * d..(i + 1) * d], d);
                let j = caches.len() * kv;
                cache.push(&k[j..j + kv], &v[j..j + kv], 1);
                let chosen = if let Some((q, w)) = &queries
                    && s.pos >= ix.cfg.topk
                {
                    let _timer = prof::start(Cat::Attention);
                    let qr = &q[i * ni * d..(i + 1) * ni * d];
                    let wr = &w[i * ni..(i + 1) * ni];
                    let list = index_select(qr, wr, cache.aux(), d, ni, &[cache.len], ix.cfg.topk).pop().unwrap();
                    Self::log_selection(s.pos, &list);
                    Some(list)
                } else {
                    None
                };
                sel.push(chosen);
                caches.push(cache);
            }
        }
        scale_inplace(&mut q, (hd as f32).powf(-0.5));
        let mut out = Scratch::zeroed(q.len());
        // A Nano batch has 16 query heads per KV head. At 512 keys
        // sharing rows already pays for the extra parallel regions.
        if caches.iter().all(|c| c.len <= ix.cfg.topk.min(256)) {
            crate::model::attention_rows(&q, &caches, nh, None, &mut out);
            return out;
        }
        // Longer lists benefit from loading each KV row once across the heads
        // sharing it, as in a single session. One unit per session and KV head.
        let _timer = prof::start(Cat::Attention);
        let qs: Vec<&[f32]> = q.chunks_exact(hd).collect();
        let pos = |u: usize, j: usize| sel[u / nk].as_ref().map_or(j, |list| list[j] as usize);
        crate::attn::attend_shared(
            n * nk,
            rep,
            hd,
            &|u| sel[u / nk].as_ref().map_or(caches[u / nk].len, Vec::len),
            &|u, keys, sc| {
                let heads = &qs[u * rep..(u + 1) * rep];
                crate::attn::score_rows(heads, keys, &|j| caches[u / nk].k_at(pos(u, j), u % nk), None, sc);
            },
            &|_, _, row| crate::kernels::softmax_inplace(row),
            &|u, j| caches[u / nk].v_at(pos(u, j), u % nk),
            &|u, r| (u * rep + r) * hd,
            &mut out,
        );
        out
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
        let _p = prof::phase(15, "steps on the device (with the host's part between its command buffers)");
        // (The experts stay where they are for the pass.)
        plan.mind_pressure();
        let gone = plan.given_back.read().unwrap_or_else(|e| e.into_inner());
        let body = match (&plan.body_host, *gone) {
            (Some(host), true) => host.clone(),
            _ => plan.body.clone(),
        };
        // The sessions' recurrent blocks as the device takes them, and what a recorded pass
        // keeps of them from before it.
        let mut states: Vec<Vec<(Wrap, Wrap)>> = Vec::new();
        if !plan.gdp.is_empty() {
            for s in sess.iter_mut() {
                let s: &mut Mistral5Session = s;
                states.push(s.dev.of(plan.be, &mut s.blocks)?);
            }
            if let Some(r) = rec.as_deref_mut() {
                r.gdp.extend(sess[0].blocks.iter().filter_map(|b| match b {
                    BlockState::Gdp { conv, state } => Some(GdpRecord {
                        s0: state.to_vec(),
                        conv0: conv.to_vec(),
                        ..Default::default()
                    }),
                    _ => None,
                }));
            }
        }
        let recording = rec.is_some() && !plan.gdp.is_empty();
        // The rows a call of the host's kernels takes: a short pass's tokens, or the sessions
        // of a step by halves beyond the 7 rows their step kernels were written for.
        let per = if seq || rows <= 7 { rows } else { rows.div_ceil(2) };
        // (The host's parts on the host's step kernels, whatever a product of as many rows
        // would be sent to the device from: the bits of a one-token step.)
        let mut on_host = |id: u32, a: &Arena| match &plan.isl[id as usize] {
            Island::Gdp { l, p, z } => {
                let _p = prof::phase(16, "steps on the device: the host's recurrences");
                let Mixer::Gdp(gd) = &self.layers[*l].mixer else { unreachable!() };
                let v: [Vec<f32>; 6] = std::array::from_fn(|j| a.get(p[j], rows, sizes[j]));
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
                let _p = prof::phase(17, "steps on the device: the host's indexers and attention");
                let Mixer::Attn(at) = &self.layers[*l].mixer else { unreachable!() };
                if !seq && rows > 1 {
                    let inputs = [a.get(*xa, rows, h), a.get(*q, rows, aq), a.get(*k, rows, akv), a.get(*v, rows, akv)];
                    let out = self.attention_rows(sess, *l, &at.indexer, inputs, per);
                    a.put(*att, aq, &out);
                    return;
                }
                let BlockState::Attn(cache) = &mut sess[0].blocks[*l] else {
                    unreachable!("session of another model")
                };
                let out = self.attn_mix(
                    at,
                    &a.get(*xa, rows, h),
                    a.get(*q, rows, aq),
                    &a.get(*k, rows, akv),
                    &a.get(*v, rows, akv),
                    rows,
                    &mut [(rows, sess[0].pos, cache)],
                );
                a.put(*att, aq, &out);
            }
            Island::Routed { l, sc, lat, y } => {
                let Ffn::Moe(me, ..) = &self.layers[*l].ffn else { unreachable!() };
                let _unit = crate::stream::enter(&self.stream, *l);
                let _p = prof::phase(10, "routed experts (router, latent projections, experts)");
                let la = c.moe.latent;
                for r0 in (0..rows).step_by(per) {
                    let n = (rows - r0).min(per);
                    let x = a.get_rows(*sc, r0, n, h);
                    let lat = a.get_rows(*lat, r0, n, la);
                    let out = self.routed_from(*l, me, &x, Some(lat), n, None);
                    a.put_at(*y, r0, la, &out);
                }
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
        let pass = Pass {
            rows,
            seq,
            states: &states,
        };
        let (mut out, kept) = plan.eng.run(
            body,
            &pass,
            |a| a.put(plan.x0, ns * h, &x[..rows * ns * h]),
            &mut host,
            &wants,
            |a| {
                // A recorded pass: each recurrent block's inputs of the convolution (`q | k |
                // v` a token), decays and strengths, from the block's rows.
                let kept: Vec<[Vec<f32>; 3]> = match recording {
                    true => plan
                        .gdp
                        .iter()
                        .map(|p| {
                            let mut raw = Vec::with_capacity(rows * g.channels());
                            for i in 0..rows {
                                for j in 0..3 {
                                    a.append(p[j], i, 1, sizes[j], &mut raw);
                                }
                            }
                            [raw, a.get(p[4], rows, sizes[4]), a.get(p[5], rows, sizes[5])]
                        })
                        .collect(),
                    false => Vec::new(),
                };
                (a.get(plan.out, rows, h), kept)
            },
        );
        if let Some(r) = rec {
            for (g, [raw, decay, beta]) in r.gdp.iter_mut().zip(kept) {
                (g.raw, g.decay, g.beta) = (raw, decay, beta);
            }
        }
        pass_ran(&mut out);
        Some(out)
    }

    /// Going back inside a recorded pass whose recurrences the device computed: the first `n`
    /// tokens of `recs` (a record a recurrent block) again, on the session's convolution
    /// inputs and states, which the caller has put back as they were before the pass. The
    /// device's own arithmetic in the same order: the states of those tokens' steps, bit for
    /// bit. False (nothing done) where the device does not take it.
    pub(super) fn dev_replay(&self, sess: &mut Mistral5Session, recs: &[GdpRecord], n: usize) -> bool {
        let Some(plan) = self.dev_plan() else { return false };
        if plan.gdp.is_empty() || plan.gdp.len() != recs.len() {
            return false;
        }
        let Some(st) = sess.dev.of(plan.be, &mut sess.blocks) else {
            return false;
        };
        let states = [st];
        let g = &self.cfg.gdp;
        let (nh, r) = (g.heads, g.householder);
        let (nq, nk, ch, inner) = (nh * g.qk_dim, nh * r * g.qk_dim, g.channels(), g.inner());
        let _p = prof::phase(15, "steps on the device (with the host's part between its command buffers)");
        for t0 in (0..n).step_by(RMAX) {
            let rows = (n - t0).min(RMAX);
            let pass = Pass {
                rows,
                seq: true,
                states: &states,
            };
            plan.eng.run(
                plan.replay.clone(),
                &pass,
                |a| {
                    for (p, rec) in plan.gdp.iter().zip(recs) {
                        let raw = &rec.raw[t0 * ch..(t0 + rows) * ch];
                        for (i, row) in raw.chunks_exact(ch).enumerate() {
                            a.put_at(p[0], i, nq, &row[..nq]);
                            a.put_at(p[1], i, nk, &row[nq..nq + nk]);
                            a.put_at(p[2], i, ch - nq - nk, &row[nq + nk..]);
                        }
                        a.zero(p[3], rows, inner);
                        a.put(p[4], nh, &rec.decay[t0 * nh..(t0 + rows) * nh]);
                        a.put(p[5], nh * r, &rec.beta[t0 * nh * r..(t0 + rows) * nh * r]);
                    }
                },
                &mut |_, _| {},
                &|_| false,
                |_| (),
            );
        }
        true
    }

    /// The logits of `t` hidden rows on the device, each row's its own (the output matrix on
    /// the kernels of a step). None where they are the host's.
    pub(super) fn dev_logits(&self, hidden: &[f32], t: usize) -> Option<Vec<f32>> {
        let plan = self.dev_plan()?;
        let (h, v) = (self.cfg.dim, self.cfg.vocab_size);
        if t == 0 || t > RMAX {
            return None;
        }
        let pass = Pass {
            rows: t,
            seq: false,
            states: &[],
        };
        let mut out = plan.eng.run(
            plan.head.clone()?,
            &pass,
            |a| a.put(plan.hid, h, &hidden[..t * h]),
            &mut |_, _| {},
            &|_| false,
            |a| a.get(plan.logits, t, v),
        );
        pass_ran(&mut out);
        Some(out)
    }
}
