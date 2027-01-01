//! Whole decoder steps for Unlimited-SVG. Its ordinary causal attention uses
//! the same device graph as text models. DASH attention in Unlimited-OCR-2
//! needs extra per-page routing, so it stays on the per-operation path.

use super::{Act, Ffn, Lin, Mlp, OcrModel, OcrSession, Pos};
use crate::gpu::decode::{DecodePlan, Experts, Graph, LinMode, Op, Step, View, pairable};
use crate::moe::GateUp;

fn linear<'s>(g: &mut Graph<'s>, l: &'s Lin, shape: (usize, usize), x: View, y: View, mode: LinMode) -> Option<()> {
    let (n_out, n_in) = shape;
    g.ops.push(Op::Linear {
        w: l.as_ref(),
        dev: l.device_weight(n_out, n_in)?,
        w2: None,
        n_out,
        n_in,
        x,
        y,
        mode,
    });
    Some(())
}

fn mlp<'s>(g: &mut Graph<'s>, m: &'s Mlp, h: usize, x: View, act: View, residual: View) -> Option<()> {
    let (gate, up) = (m.gate.as_ref(), m.up.as_ref());
    if !pairable(&gate, &up) {
        return None;
    }
    g.ops.push(Op::Linear {
        w: gate,
        dev: m.gate.device_weight(m.inter, h)?,
        w2: Some((up, m.up.device_weight(m.inter, h)?)),
        n_out: m.inter,
        n_in: h,
        x,
        y: act,
        mode: LinMode::SiluPair,
    });
    linear(g, &m.down, (h, m.inter), act, residual, LinMode::Add)
}

impl OcrModel<'_> {
    fn svg_graph(&self, head: bool) -> Option<Graph<'_>> {
        let c = &self.cfg;
        let (h, nh, hd) = (c.hidden_size, c.num_attention_heads, c.head_dim());
        let (ne, k) = (c.n_routed_experts, c.num_experts_per_tok);
        let eps = c.rms_norm_eps as f32;
        if c.dash || c.routed_scaling_factor != 1.0 || nh * hd != h || self.yarn.0.len() != hd / 2 {
            return None;
        }
        let mut g = Graph::new();
        let x = g.buf(h);
        let hn = g.buf(h);
        let qkv = g.buf(3 * h);
        let q = g.buf(h);
        let att = g.buf(h);
        let act = g.buf(c.intermediate_size.max(c.n_shared_experts * c.moe_intermediate_size));
        let rlogits = g.buf(ne.max(1));
        let sel = g.buf((2 * k).max(1));
        let eact = g.buf((k * c.moe_intermediate_size).max(1));
        g.input = x;
        g.hidden = hn;
        g.n_hidden = h;
        g.rope_halves.push(hd / 2);
        for (kv, l) in self.layers.iter().enumerate() {
            g.kv.push((nh, hd));
            g.ops.push(Op::norm(x, hn, &l.ln_in, h, eps));
            for (i, w) in [&l.q, &l.k, &l.v].into_iter().enumerate() {
                linear(&mut g, w, (h, h), hn, qkv.at(i * h), LinMode::Store)?;
            }
            g.ops.push(Op::QkRope {
                qkv,
                q_out: q,
                kv,
                nh,
                nkv: nh,
                hd,
                half_rot: hd / 2,
                q_stride: hd,
                k_off: h,
                v_off: 2 * h,
                interleaved: false,
                q_norm: None,
                k_norm: None,
                eps,
                rope: 0,
                v_norm: false,
                v_from_k: false,
            });
            g.ops.push(Op::Attend {
                q,
                out: att,
                kv,
                nh,
                nkv: nh,
                hd,
                scale: 1.0 / (hd as f32).sqrt(),
                window: None,
                gate: None,
                block: None,
            });
            linear(&mut g, &l.o, (h, h), att, x, LinMode::Add)?;
            g.ops.push(Op::norm(x, hn, &l.ln_post, h, eps));
            match &l.ffn {
                Ffn::Dense(m) => mlp(&mut g, m, h, hn, act, x)?,
                Ffn::Moe { router, experts, shared } => {
                    if experts.act != Act::Silu || experts.interleaved || !(1..=ne).contains(&k) {
                        return None;
                    }
                    // Unlimited-SVG keeps the probabilities from the full softmax.
                    g.ops.push(Op::Route {
                        x: hn,
                        router,
                        gate: None,
                        n_exp: ne,
                        h,
                        k,
                        logits: rlogits,
                        sel,
                        expert_scale: None,
                        sigmoid: None,
                        renorm: k > 1 && c.norm_topk_prob,
                    });
                    if let Some(m) = shared {
                        mlp(&mut g, m, h, hn, act, x)?;
                    }
                    let mut gate = Vec::with_capacity(ne);
                    let mut up = Vec::with_capacity(ne);
                    for gu in &experts.gate_up {
                        match gu {
                            GateUp::Fused(l) => gate.push(l.as_ref()),
                            GateUp::Split(a, b) => {
                                gate.push(a.as_ref());
                                up.push(b.as_ref());
                            }
                        }
                    }
                    g.ops.push(Op::Experts(Experts {
                        gate,
                        up: (!up.is_empty()).then_some(up),
                        down: experts.down.iter().map(Lin::as_ref).collect(),
                        h,
                        inter: experts.inter,
                        k,
                        x: hn,
                        sel,
                        act: eact,
                        y: x,
                        gelu: false,
                        relu2: false,
                        add: true,
                        edits: None,
                        lora: None,
                    }));
                }
            }
        }
        g.ops.push(Op::norm(x, hn, &self.final_norm, h, eps));
        g.head_from = g.ops.len();
        if !head {
            return Some(g);
        }
        g.embed = Some((&self.embed, 1.0));
        let logits = g.buf(c.vocab_size);
        g.logits = Some((logits, c.vocab_size));
        linear(&mut g, &self.lm_head, (c.vocab_size, h), hn, logits, LinMode::Store)?;
        Some(g)
    }

    fn svg_plan(&self, prefill: bool) -> Option<std::sync::Arc<dyn DecodePlan>> {
        let be = crate::gpu::active()?;
        if !crate::gpu::decode_enabled() || !crate::gpu::moe_offload() || crate::gpu::exact() {
            return None;
        }
        self.gpu_plans.get(u64::from(prefill), || {
            let g = self.svg_graph(!prefill)?;
            if prefill {
                // One 1,057-token view plus the instruction fits in a single pass.
                // Cap the workspace here and chunk any longer inputs.
                be.decode_plan_prefill(&g, crate::qwen::prefill_plan_tokens().min(1152))
            } else {
                be.decode_plan(&g)
            }
        })
    }

    /// With no per-token page state, the next embedding and sample can stay
    /// on the device. A short chain leaves the session ready for single steps.
    pub(super) fn svg_chain(
        &self,
        sess: &mut OcrSession,
        first: u32,
        max: usize,
        samp: Option<(&crate::sampler::DeviceSampling, &mut dyn FnMut(usize) -> f32)>,
        on: &mut dyn FnMut(u32) -> crate::generate::Chain,
    ) -> Option<usize> {
        if self.cfg.dash || sess.pos == 0 || sess.pages.two_d || !crate::gpu::decode_chain_enabled() || crate::gpu::decode::check() {
            return None;
        }
        let plan = self.svg_plan(false)?;
        let rope = |pos| {
            let (mut cs, sin) = self.rope(&[Pos::Plain(pos)], &self.main_freq);
            cs.extend_from_slice(&sin);
            cs
        };
        let mut kv = sess.layers.iter_mut().map(|l| &mut l.kv).collect::<Vec<_>>();
        let _timer = crate::prof::start(crate::prof::Cat::Matmul);
        let g = crate::gpu::decode::Greedy {
            pos: sess.pos,
            first,
            max,
            rope_cs: &rope,
            kv: &mut kv,
            states: &mut [],
            states_kept: false,
            on,
        };
        let n = match samp {
            Some((ds, draw)) => plan.sampled(&mut sess.gpu, g, ds, draw),
            None => plan.greedy(&mut sess.gpu, g),
        }?;
        sess.pos += n;
        Some(n)
    }

    pub(super) fn svg_gpu_step(&self, sess: &mut OcrSession, id: u32) -> Option<Vec<f32>> {
        let plan = self.svg_plan(false)?;
        let h = self.cfg.hidden_size;
        let mut x = vec![0f32; h];
        self.embed.row(id as usize, &mut x);
        let main = self.rope(&[Pos::Plain(sess.pos)], &self.main_freq);
        let mut logits = vec![0f32; self.cfg.vocab_size];
        sess.svg_pass(&*plan, h, &x, &main, Some(&mut logits))?;
        Some(logits)
    }

    pub(super) fn svg_gpu_prompt(&self, sess: &mut OcrSession, x: &[f32], main: &(Vec<f32>, Vec<f32>)) -> Option<Vec<f32>> {
        let plan = self.svg_plan(true)?;
        sess.svg_pass(&*plan, self.cfg.hidden_size, x, main, None)
    }
}

impl OcrSession {
    /// Append all K/V rows or undo the earlier chunks so the per-operation
    /// path can retry the original input. A plan never appends a failed step.
    fn svg_pass(
        &mut self,
        plan: &dyn DecodePlan,
        h: usize,
        x: &[f32],
        main: &(Vec<f32>, Vec<f32>),
        mut logits: Option<&mut [f32]>,
    ) -> Option<Vec<f32>> {
        let t = x.len() / h;
        let half = main.0.len() / t;
        debug_assert!(t == 1 || logits.is_none());
        let mut kv = self.layers.iter_mut().map(|l| &mut l.kv).collect::<Vec<_>>();
        let mut hidden = vec![0f32; x.len()];
        let mut cs = Vec::with_capacity(plan.tokens().min(t) * 2 * half);
        let _timer = crate::prof::start(crate::prof::Cat::Matmul);
        for start in (0..t).step_by(plan.tokens()) {
            let end = (start + plan.tokens()).min(t);
            cs.clear();
            for i in start..end {
                cs.extend_from_slice(&main.0[i * half..(i + 1) * half]);
                cs.extend_from_slice(&main.1[i * half..(i + 1) * half]);
            }
            if !plan.step(
                &mut self.gpu,
                Step {
                    pos: self.pos + start,
                    t: end - start,
                    rope_cs: &cs,
                    x: &x[start * h..end * h],
                    x2: &[],
                    kv: &mut kv,
                    states: &mut [],
                    hidden: &mut hidden[start * h..end * h],
                    logits: logits.take(),
                    params: None,
                    capture: None,
                    scratch: false,
                    states_kept: false,
                },
            ) {
                for cache in kv {
                    cache.truncate(self.pos);
                }
                self.gpu = Default::default();
                return None;
            }
        }
        self.pos += t;
        Some(hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::decode::Slot;
    use crate::unlimited_ocr::LayerState;

    struct FailSecond;
    impl DecodePlan for FailSecond {
        fn tokens(&self) -> usize {
            2
        }
        fn step(&self, slot: &mut Slot, s: Step) -> bool {
            assert!(s.logits.is_none());
            if s.pos == 2 {
                assert_eq!(s.rope_cs, &[5., 6., 11., 12.]);
                assert_eq!(s.kv[0].len, 2);
                return false;
            }
            assert_eq!(s.t, 2);
            assert_eq!(s.rope_cs, &[1., 2., 7., 8., 3., 4., 9., 10.]);
            slot.0 = Some(Box::new(1));
            for k in s.kv {
                k.push(s.x, s.x, s.t);
            }
            true
        }
    }

    #[test]
    fn failed_prompt_drops_uploaded_chunks() {
        let mut sess = OcrSession {
            pos: 0,
            layers: vec![LayerState::new(1, 4); 2],
            pages: Default::default(),
            gpu: Default::default(),
        };
        let main = (vec![1., 2., 3., 4., 5., 6.], vec![7., 8., 9., 10., 11., 12.]);
        assert!(sess.svg_pass(&FailSecond, 4, &[1.; 12], &main, None).is_none());
        assert_eq!(sess.pos, 0);
        assert!(!sess.on_device());
        assert!(sess.layers.iter().all(|l| l.kv.len == 0 && l.kv.data() == (&[][..], &[][..])));
    }
}
