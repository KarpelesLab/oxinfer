//! The mixture-of-experts MLP of the Qwen3.5 / 3.6 MoE models (`qwen3_5_moe`: Qwen3.5-35B-A3B,
//! Qwen3.6-35B-A3B) in the LoRA trainer's passes ([`super::Hybrid`]): softmax routing over the
//! experts, the top k renormalized, SiLU experts, and a shared SiLU expert scaled by the sigmoid
//! of its gate.
//!
//! - **What is trained.** The shared expert's `gate_proj` / `up_proj` / `down_proj` take the
//!   adapter's MLP targets (`mlp.shared_expert.*`, PEFT's names on transformers' model), and each
//!   routed expert an update of its own on `experts.gate_up_proj` / `experts.down_proj` (PEFT's
//!   `target_parameters` on the stacked expert weights), applied to the tokens routed to it. The
//!   router (`mlp.gate`, `[experts, hidden]`) takes a LoRA update of its own: it moves the logits
//!   the choice is made from, and its gradient is that of the routing weights.
//! - **Routing.** The top-k choice is taken from the forward pass and held fixed (it has no
//!   gradient); the gradient flows through the routing weights (the softmax of the chosen
//!   experts' logits) into the router's input and the router's update, as autograd does on
//!   transformers' model.
//! - **The experts' backward** reads each expert's weights a block of rows at a time, dequantized
//!   to f32 as it goes ([`axpy_rows`]), only for the experts the episode routed to: no transposed
//!   copy of the experts is made (Qwen3.5-35B-A3B's would be about 70 GB). The shared expert's
//!   weights are transposed once, as the dense MLPs'.
//! - **Memory.** Per layer and token the record keeps the router's choice, each chosen expert's
//!   gate and up outputs (`2 x moe_intermediate`) and output (`hidden`), and the shared expert's
//!   activations.

use super::*;
use crate::moe::{Act, GateUp};
use crate::qwen::Moe;

/// What the backward of a MoE MLP reads.
pub(super) struct MoeRec {
    /// The shared expert's gate and up outputs and activation (`[t, inter]`), its output before
    /// the gate (`[t, hidden]`), and the gate's sigmoid per token.
    sg: Vec<f32>,
    su: Vec<f32>,
    sact: Vec<f32>,
    ys: Vec<f32>,
    gate: Vec<f32>,
    /// `[t, k]`: the chosen experts, their weights and their rows in the gathered layout.
    routes: Vec<u32>,
    w: Vec<f32>,
    row: Vec<u32>,
    /// Each expert's segment of the gathered rows `(start, padded length)` and its rows in use.
    segs: Vec<(usize, usize)>,
    count: Vec<usize>,
    /// The token of each gathered row (`u32::MAX`: padding), and the row's routing weight.
    src: Vec<u32>,
    roww: Vec<f32>,
    /// The gathered rows' gate outputs then up outputs (`[rows, 2 x inter]`) and the experts'
    /// outputs (`[rows, hidden]`).
    gu: Vec<f32>,
    o: Vec<f32>,
    /// `A_e x` of the experts' `gate_up_proj` and `down_proj` updates per gathered row
    /// (`[rows, r]`; empty without the update).
    u_gu: Vec<f32>,
    u_down: Vec<f32>,
}

/// The per-expert updates of a stacked module `m` (`n_exp` experts) over the gathered rows `x`
/// (`[rows, n_in]`) into `y` (`[rows, n_out]`): `y += scale * B_e (A_e x)` on each expert's rows.
/// Returns `A_e x`, `[rows, r]`.
fn experts_lora_fwd(m: &Module, r: usize, scale: f32, segs: &[(usize, usize)], count: &[usize], x: &[f32], y: &mut [f32]) -> Vec<f32> {
    let (n_in, n_out) = (m.n_in, m.n_out);
    let rows = x.len() / n_in;
    let mut u = vec![0f32; rows * r];
    let (up, yp) = (SendPtr(u.as_mut_ptr()), SendPtr(y.as_mut_ptr()));
    pool::run(m.n_exp, &|e| {
        let (r0, n) = (segs[e].0, count[e]);
        let (a, bt) = (&m.a[e * r * n_in..(e + 1) * r * n_in], &m.bt[e * r * n_out..(e + 1) * r * n_out]);
        for i in r0..r0 + n {
            // SAFETY: the rows of expert `e`'s segment belong to this task.
            let (ur, yr) = unsafe {
                (
                    std::slice::from_raw_parts_mut(up.get().add(i * r), r),
                    std::slice::from_raw_parts_mut(yp.get().add(i * n_out), n_out),
                )
            };
            for k in 0..r {
                ur[k] = dot(&a[k * n_in..(k + 1) * n_in], &x[i * n_in..(i + 1) * n_in]);
                axpy(yr, scale * ur[k], &bt[k * n_out..(k + 1) * n_out]);
            }
        }
    });
    u
}

/// The backward of [`experts_lora_fwd`] on expert `e`'s `n` rows: `x` (`[n, n_in]`) its input,
/// `u` (`[n, r]`) its `A_e x`, `gy` (`[n, n_out]`) its output's gradient; adds `scale B_e^T`'s
/// part to `gx` (`[n, n_in]`) and the gradients of `A_e` and `B_e^T` to `ga` (`[r, n_in]`) and
/// `gb` (`[r, n_out]`).
#[allow(clippy::too_many_arguments)]
fn expert_lora_back(
    m: &Module,
    e: usize,
    r: usize,
    scale: f32,
    x: &[f32],
    u: &[f32],
    gy: &[f32],
    gx: &mut [f32],
    ga: &mut [f32],
    gb: &mut [f32],
) {
    let (n_in, n_out) = (m.n_in, m.n_out);
    let (a, bt) = (&m.a[e * r * n_in..(e + 1) * r * n_in], &m.bt[e * r * n_out..(e + 1) * r * n_out]);
    for i in 0..x.len() / n_in {
        let g = &gy[i * n_out..(i + 1) * n_out];
        for k in 0..r {
            let z = scale * dot(&bt[k * n_out..(k + 1) * n_out], g);
            axpy(&mut gb[k * n_out..(k + 1) * n_out], scale * u[i * r + k], g);
            axpy(&mut ga[k * n_in..(k + 1) * n_in], z, &x[i * n_in..(i + 1) * n_in]);
            axpy(&mut gx[i * n_in..(i + 1) * n_in], z, &a[k * n_in..(k + 1) * n_in]);
        }
    }
}

/// Why the trainer cannot run `moe`, if it cannot.
pub(super) fn unsupported(moe: &Moe) -> Option<&'static str> {
    let ex = &moe.experts;
    if moe.route_bias.is_some() {
        Some("sigmoid-scored routing")
    } else if moe.router_mm.is_some() {
        Some("Qwen4-Exp's router")
    } else if ex.interleaved || !matches!(ex.act, Act::Silu) {
        Some("experts other than SiLU with gate rows then up rows")
    } else if moe.shared.as_ref().is_some_and(|s| !matches!(s.act, Act::Silu)) {
        Some("a shared expert other than SiLU")
    } else {
        None
    }
}

/// Bytes the record of a MoE MLP keeps per token (about: padding rows are not counted).
pub(super) fn record_bytes_per_token(moe: &Moe, h: usize) -> usize {
    let (k, mi) = (moe.experts.top_k, moe.experts.inter);
    let si = moe.shared.as_ref().map_or(0, |s| s.inter);
    4 * (3 * si + h + 1 + 3 * k + k * (2 + 2 * mi + h))
}

/// Rows `r0..r1` of `l` as f32 (`[r1 - r0, n_in]`).
fn lin_rows(l: &Lin, r0: usize, r1: usize, n_in: usize, out: &mut [f32]) {
    match &l.w {
        Weight::Bf16(w, _) => crate::kernels::bf16_to_f32_slice(&w[r0 * n_in..r1 * n_in], out),
        Weight::Q8(m) => crate::quant::dequantize_rows(m, r0, r1, out),
        Weight::Q4(m) => crate::quant::dequantize_rows_q4(m, r0, r1, out),
        Weight::Gguf(m) => m.dequantize_rows(r0, r1, out),
    }
}

/// Rows of a weight dequantized at a time (a multiple of 4: GGUF matrices stored in groups of
/// four rows decode whole groups).
const RB: usize = 16;

/// `out[i] += sum_r g[i * gs + r] * W[r]` for rows `r0..r1` of `l` (`n_in` columns) and `n` rows
/// of `g`, on the calling thread: the transposed product of a frozen weight on its rows
/// dequantized a block at a time.
#[allow(clippy::too_many_arguments)]
fn axpy_rows(l: &Lin, r0: usize, r1: usize, n_in: usize, g: &[f32], gs: usize, n: usize, out: &mut [f32], wb: &mut Vec<f32>) {
    // Columns per pass: a block of `RB` rows by `CB` columns stays in the first-level cache while
    // every row of `g` passes over it.
    const CB: usize = 256;
    wb.resize(RB * n_in, 0.0);
    let mut b = r0;
    while b < r1 {
        let nb = RB.min(r1 - b);
        lin_rows(l, b, b + nb, n_in, &mut wb[..nb * n_in]);
        for k0 in (0..n_in).step_by(CB) {
            let k1 = (k0 + CB).min(n_in);
            for i in 0..n {
                let c = &g[i * gs + b..i * gs + b + nb];
                let o = &mut out[i * n_in + k0..i * n_in + k1];
                for (r, &cr) in c.iter().enumerate() {
                    axpy(o, cr, &wb[r * n_in + k0..r * n_in + k1]);
                }
            }
        }
        b += nb;
    }
}

/// `1 / (1 + exp(-x))`.
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + fast_exp(-x))
}

/// The MoE MLP over `x` (`[t, hidden]`, the post-attention-normed stream) into `y`, with the
/// adapter's shared-expert modules (`lora`; their `A x` into `lora_u`), and what its backward
/// reads.
pub(super) fn forward<'x>(
    moe: &Moe,
    x: &[f32],
    t: usize,
    h: usize,
    (r, s, module): Lora<'_, 'x>,
    lora_u: &mut [Option<Vec<f32>>; MAX_SLOTS],
    y: &mut [f32],
) -> MoeRec {
    let ex = &moe.experts;
    let (ne, k, mi) = (ex.n_experts(), ex.top_k, ex.inter);
    let par = t > 1;
    // The shared expert, scaled by the sigmoid of its gate.
    let (mut sg, mut su, mut sact, mut ys, mut gate) = (Vec::new(), Vec::new(), Vec::new(), vec![0f32; t * h], Vec::new());
    if let Some(sh) = &moe.shared {
        let si = sh.inter;
        sg = vec![0f32; t * si];
        su = vec![0f32; t * si];
        linear_multi(&mut [(&sh.gate, si, &mut sg[..]), (&sh.up, si, &mut su[..])], h, x, t);
        for (slot, out) in [(GATE, &mut sg), (UP, &mut su)] {
            if let Some(m) = module(slot) {
                lora_u[slot] = Some(lora_fwd(m, r, s, x, t, out));
            }
        }
        sact = sg.clone();
        silu_mul(&mut sact, &su);
        linear(&sh.down, h, si, &sact, t, &mut ys);
        if let Some(m) = module(DOWN) {
            lora_u[DOWN] = Some(lora_fwd(m, r, s, &sact, t, &mut ys));
        }
        gate = match &moe.shared_gate {
            Some(g) => (0..t).map(|ti| sigmoid(dot(g, &x[ti * h..(ti + 1) * h]))).collect(),
            None => vec![1.0; t],
        };
    }
    // The router: softmax over the experts, the top k renormalized.
    let mut logits = vec![0f32; t * ne];
    crate::moe::router_logits(&moe.router, x, h, t, &mut logits);
    // The router's update (a LoRA on `mlp.gate`) moves the logits the choice is made from.
    if let Some(m) = module(ROUTER) {
        lora_u[ROUTER] = Some(lora_fwd(m, r, s, x, t, &mut logits));
    }
    let mut routes = vec![0u32; t * k];
    let mut w = vec![0f32; t * k];
    for ti in 0..t {
        for (j, (e, wv)) in crate::moe::route_top_k(&logits[ti * ne..(ti + 1) * ne], k).into_iter().enumerate() {
            routes[ti * k + j] = e as u32;
            w[ti * k + j] = wv;
        }
    }
    fixed::apply(&logits, ne, k, &mut routes, &mut w);
    // Each expert's tokens gathered into a segment (padded to whole GEMM tiles), all experts in
    // one grouped matmul.
    let mut count = vec![0usize; ne];
    for &e in &routes {
        count[e as usize] += 1;
    }
    let mut segs = Vec::with_capacity(ne);
    let mut rows = 0;
    for &n in &count {
        let len = n.next_multiple_of(crate::kernels::TN);
        segs.push((rows, len));
        rows += len;
    }
    let mut fill: Vec<usize> = segs.iter().map(|s| s.0).collect();
    let mut src = vec![u32::MAX; rows];
    let mut roww = vec![0f32; rows];
    let mut row = vec![0u32; t * k];
    for i in 0..t * k {
        let e = routes[i] as usize;
        row[i] = fill[e] as u32;
        src[fill[e]] = (i / k) as u32;
        roww[fill[e]] = w[i];
        fill[e] += 1;
    }
    let mut xs = vec![0f32; rows * h];
    for_chunks(&mut xs, h, true, |i, xr| {
        if src[i] != u32::MAX {
            xr.copy_from_slice(&x[src[i] as usize * h..(src[i] as usize + 1) * h]);
        }
    });
    let mut gu = vec![0f32; rows * 2 * mi];
    match &ex.gate_up[0] {
        GateUp::Fused(_) => {
            let ls: Vec<&Lin> = ex
                .gate_up
                .iter()
                .map(|g| {
                    if let GateUp::Fused(l) = g {
                        l
                    } else {
                        unreachable!("mixed expert layouts")
                    }
                })
                .collect();
            crate::model::linear_grouped(&ls, &segs, 2 * mi, h, &xs, &mut gu);
        }
        GateUp::Split(..) => {
            let (gs, us): (Vec<&Lin>, Vec<&Lin>) = ex
                .gate_up
                .iter()
                .map(|g| {
                    if let GateUp::Split(g, u) = g {
                        (g, u)
                    } else {
                        unreachable!("mixed expert layouts")
                    }
                })
                .unzip();
            let mut g = vec![0f32; rows * mi];
            let mut u = vec![0f32; rows * mi];
            crate::model::linear_grouped(&gs, &segs, mi, h, &xs, &mut g);
            crate::model::linear_grouped(&us, &segs, mi, h, &xs, &mut u);
            for_chunks(&mut gu, 2 * mi, true, |i, gr| {
                gr[..mi].copy_from_slice(&g[i * mi..(i + 1) * mi]);
                gr[mi..].copy_from_slice(&u[i * mi..(i + 1) * mi]);
            });
        }
    }
    let u_gu = match module(EXP_GU) {
        Some(m) => experts_lora_fwd(m, r, s, &segs, &count, &xs, &mut gu),
        None => Vec::new(),
    };
    drop(xs);
    let mut a = vec![0f32; rows * mi];
    for_chunks(&mut a, mi, true, |i, ar| {
        let gr = &gu[i * 2 * mi..(i + 1) * 2 * mi];
        ar.copy_from_slice(&gr[..mi]);
        silu_mul(ar, &gr[mi..]);
    });
    let ds: Vec<&Lin> = ex.down.iter().collect();
    let mut o = vec![0f32; rows * h];
    crate::model::linear_grouped(&ds, &segs, h, mi, &a, &mut o);
    let u_down = match module(EXP_DOWN) {
        Some(m) => experts_lora_fwd(m, r, s, &segs, &count, &a, &mut o),
        None => Vec::new(),
    };
    drop(a);
    for_chunks(y, h, par, |ti, yr| {
        if gate.is_empty() {
            yr.fill(0.0);
        } else {
            for (v, &sv) in yr.iter_mut().zip(&ys[ti * h..(ti + 1) * h]) {
                *v = gate[ti] * sv;
            }
        }
        for j in 0..k {
            let i = row[ti * k + j] as usize;
            axpy(yr, w[ti * k + j], &o[i * h..(i + 1) * h]);
        }
    });
    MoeRec {
        sg,
        su,
        sact,
        ys,
        gate,
        routes,
        w,
        row,
        segs,
        count,
        src,
        roww,
        gu,
        o,
        u_gu,
        u_down,
    }
}

/// The routed experts' updates of a layer for [`backward`]: the rank, the scale, and for
/// `gate_up_proj` then `down_proj` the module and where its gradients (`dA`, `dB^T`, each
/// `[n_exp][r][n]`) start. The backward adds expert `e`'s part to expert `e`'s slices only.
pub(super) type ExpertLora<'g> = (usize, f32, [Option<(&'g Module, SendPtr<f32>, SendPtr<f32>)>; 2]);

/// The backward of [`forward`] given `gy`, the gradient of its output: the gradient with respect
/// to its input `x` (the shared expert's adapter gradients going through `back`, the routed
/// experts' into `lora`). `shared_t`: the shared expert's transposed `gate`, `up`, `down`.
#[allow(clippy::too_many_arguments)]
pub(super) fn backward(
    moe: &Moe,
    rec: &MoeRec,
    shared_t: Option<&[Lin<'static>; 3]>,
    x: &[f32],
    gy: &[f32],
    t: usize,
    h: usize,
    back: &Back,
    lora: ExpertLora,
) -> Vec<f32> {
    let (r, scale, [pgu, pdown]) = lora;
    let ex = &moe.experts;
    let (ne, k, mi) = (ex.n_experts(), ex.top_k, ex.inter);
    let par = t > 1;
    let mut gx = vec![0f32; t * h];
    // The shared expert: y = gate * ys + ...
    if let (Some(sh), Some([tg, tu, td])) = (&moe.shared, shared_t) {
        let si = sh.inter;
        let mut g_ys = gy.to_vec();
        for_chunks(&mut g_ys, h, par, |ti, r| r.iter_mut().for_each(|v| *v *= rec.gate[ti]));
        if let Some(gw) = &moe.shared_gate {
            for_chunks(&mut gx, h, par, |ti, o| {
                let sgv = rec.gate[ti];
                let d = dot(&gy[ti * h..(ti + 1) * h], &rec.ys[ti * h..(ti + 1) * h]) * sgv * (1.0 - sgv);
                axpy(o, d, gw);
            });
        }
        let mut g_act = vec![0f32; t * si];
        linear(td, si, h, &g_ys, t, &mut g_act);
        back(DOWN, &rec.sact, &g_ys, Some(&mut g_act));
        drop(g_ys);
        let mut g_g = vec![0f32; t * si];
        let mut g_u = g_act;
        for (i, (gg, gu)) in g_g.iter_mut().zip(g_u.iter_mut()).enumerate() {
            let (xg, u, ga) = (rec.sg[i], rec.su[i], *gu);
            let sgm = sigmoid(xg);
            *gg = ga * u * sgm * (1.0 + xg * (1.0 - sgm));
            *gu = ga * xg * sgm;
        }
        let mut tmp = vec![0f32; t * h];
        linear(tg, h, si, &g_g, t, &mut tmp);
        add_inplace(&mut gx, &tmp);
        linear(tu, h, si, &g_u, t, &mut tmp);
        add_inplace(&mut gx, &tmp);
        back(GATE, x, &g_g, Some(&mut gx));
        back(UP, x, &g_u, Some(&mut gx));
    }
    // The routing weights `w_j = softmax(logits of the chosen)_j`: the logits' gradient (zero
    // for the experts not chosen), into the router's input and its update.
    let mut g_logits = vec![0f32; t * ne];
    for_chunks(&mut g_logits, ne, par, |ti, gl| {
        let g = &gy[ti * h..(ti + 1) * h];
        let gw: Vec<f32> = (0..k)
            .map(|j| {
                let i = rec.row[ti * k + j] as usize;
                dot(g, &rec.o[i * h..(i + 1) * h])
            })
            .collect();
        let ws = &rec.w[ti * k..(ti + 1) * k];
        let m: f32 = gw.iter().zip(ws).map(|(a, b)| a * b).sum();
        for j in 0..k {
            gl[rec.routes[ti * k + j] as usize] = ws[j] * (gw[j] - m);
        }
    });
    for_chunks(&mut gx, h, par, |ti, o| {
        for j in 0..k {
            let e = rec.routes[ti * k + j] as usize;
            axpy(o, g_logits[ti * ne + e], &moe.router[e * h..(e + 1) * h]);
        }
    });
    back(ROUTER, x, &g_logits, Some(&mut gx));
    drop(g_logits);
    // Through each expert, over its rows, on its weights dequantized a block at a time.
    let rows = rec.src.len();
    let mut gxs = vec![0f32; rows * h];
    {
        let xp = SendPtr(gxs.as_mut_ptr());
        pool::run(ne, &|e| {
            let (r0, n) = (rec.segs[e].0, rec.count[e]);
            if n == 0 {
                return;
            }
            let mut go = vec![0f32; n * h];
            for (i, g) in go.chunks_mut(h).enumerate() {
                let ti = rec.src[r0 + i] as usize;
                axpy(g, rec.roww[r0 + i], &gy[ti * h..(ti + 1) * h]);
            }
            let mut wb = Vec::new();
            let mut ga = vec![0f32; n * mi];
            axpy_rows(&ex.down[e], 0, h, mi, &go, h, n, &mut ga, &mut wb);
            if let Some((m, pa, pb)) = pdown {
                // The expert's activation again (its input).
                let mut act = vec![0f32; n * mi];
                for (i, ar) in act.chunks_mut(mi).enumerate() {
                    let pre = &rec.gu[(r0 + i) * 2 * mi..(r0 + i + 1) * 2 * mi];
                    ar.copy_from_slice(&pre[..mi]);
                    silu_mul(ar, &pre[mi..]);
                }
                // SAFETY: expert `e`'s slices of the gradients belong to this task.
                let (dga, dgb) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(pa.get().add(e * r * mi), r * mi),
                        std::slice::from_raw_parts_mut(pb.get().add(e * r * h), r * h),
                    )
                };
                let u = &rec.u_down[r0 * r..(r0 + n) * r];
                expert_lora_back(m, e, r, scale, &act, u, &go, &mut ga, dga, dgb);
            }
            drop(go);
            let mut ggu = vec![0f32; n * 2 * mi];
            for i in 0..n {
                let pre = &rec.gu[(r0 + i) * 2 * mi..(r0 + i + 1) * 2 * mi];
                let o = &mut ggu[i * 2 * mi..(i + 1) * 2 * mi];
                for j in 0..mi {
                    let (g, u, a) = (pre[j], pre[mi + j], ga[i * mi + j]);
                    let sgm = sigmoid(g);
                    o[j] = a * u * sgm * (1.0 + g * (1.0 - sgm));
                    o[mi + j] = a * g * sgm;
                }
            }
            // SAFETY: the rows of expert `e`'s segment belong to this task.
            let out = unsafe { std::slice::from_raw_parts_mut(xp.get().add(r0 * h), n * h) };
            if let Some((m, pa, pb)) = pgu {
                let mut xe = vec![0f32; n * h];
                for (i, xr) in xe.chunks_mut(h).enumerate() {
                    let ti = rec.src[r0 + i] as usize;
                    xr.copy_from_slice(&x[ti * h..(ti + 1) * h]);
                }
                // SAFETY: expert `e`'s slices of the gradients belong to this task.
                let (dga, dgb) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(pa.get().add(e * r * h), r * h),
                        std::slice::from_raw_parts_mut(pb.get().add(e * r * 2 * mi), r * 2 * mi),
                    )
                };
                let u = &rec.u_gu[r0 * r..(r0 + n) * r];
                expert_lora_back(m, e, r, scale, &xe, u, &ggu, out, dga, dgb);
            }
            match &ex.gate_up[e] {
                GateUp::Fused(l) => axpy_rows(l, 0, 2 * mi, h, &ggu, 2 * mi, n, out, &mut wb),
                GateUp::Split(g, u) => {
                    axpy_rows(g, 0, mi, h, &ggu, 2 * mi, n, out, &mut wb);
                    axpy_rows(u, 0, mi, h, &ggu[mi..], 2 * mi, n, out, &mut wb);
                }
            }
        });
    }
    for_chunks(&mut gx, h, par, |ti, o| {
        for j in 0..k {
            let i = rec.row[ti * k + j] as usize;
            add_inplace(o, &gxs[i * h..(i + 1) * h]);
        }
    });
    gx
}

/// Checks: the routing of a pass recorded, then replayed in later passes (the choice held fixed,
/// the weights from the new logits), so that finite differences follow the loss the gradient
/// is of ([`super::Hybrid::routing`]). Per thread: passes choose their routes on the calling
/// thread.
pub(super) mod fixed {
    use std::cell::RefCell;

    #[derive(Clone, Copy, PartialEq)]
    enum Mode {
        Record,
        Replay,
        Compare,
    }

    /// The mode, the routes of each MoE forward kept in order, the next one, and (comparing) the
    /// choices that differed.
    type State = (Mode, Vec<Vec<u32>>, usize, usize);

    thread_local! {
        static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
    }

    /// Starts recording.
    pub(crate) fn record() {
        STATE.with(|s| *s.borrow_mut() = Some((Mode::Record, Vec::new(), 0, 0)));
    }

    fn rewind(mode: Mode) {
        STATE.with(|s| {
            if let Some(st) = s.borrow_mut().as_mut() {
                st.0 = mode;
                st.2 = 0;
                st.3 = 0;
            }
        });
    }

    /// Replays what was recorded from the first pass on (nothing when nothing was recorded).
    pub(crate) fn replay() {
        rewind(Mode::Replay);
    }

    /// Lets the passes choose, counting their choices that differ from the recorded ones from
    /// the first pass on.
    pub(crate) fn compare() {
        rewind(Mode::Compare);
    }

    /// The choices counted since [`compare`].
    pub(crate) fn changed() -> usize {
        STATE.with(|s| s.borrow().as_ref().map_or(0, |st| st.3))
    }

    /// Stops recording or replaying.
    pub(crate) fn off() {
        STATE.with(|s| *s.borrow_mut() = None);
    }

    pub(super) fn apply(logits: &[f32], ne: usize, k: usize, routes: &mut [u32], w: &mut [f32]) {
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            let Some((mode, list, at, changed)) = s.as_mut() else { return };
            if *mode == Mode::Record {
                list.push(routes.to_vec());
                return;
            }
            // (Passes past the record, or of other lengths, choose for themselves.)
            let Some(r) = list.get(*at).filter(|r| r.len() == routes.len()) else {
                return;
            };
            *at += 1;
            if *mode == Mode::Compare {
                // A token's chosen set, whatever the order of its k slots.
                for (a, b) in r.chunks(k).zip(routes.chunks(k)) {
                    *changed += b.iter().filter(|e| !a.contains(e)).count();
                }
                return;
            }
            routes.copy_from_slice(r);
            for (ti, (r, wr)) in routes.chunks(k).zip(w.chunks_mut(k)).enumerate() {
                let l = &logits[ti * ne..(ti + 1) * ne];
                let m = r.iter().map(|&e| l[e as usize]).fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f32> = r.iter().map(|&e| (l[e as usize] - m).exp()).collect();
                let sum: f32 = ex.iter().sum();
                for (wv, x) in wr.iter_mut().zip(ex) {
                    *wv = x / sum;
                }
            }
        });
    }
}
