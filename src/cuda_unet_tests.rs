//! The whole-pass UNet session (`cuda_unet.rs`) against a float32 reference (needs an NVIDIA
//! GPU; passes without one).

use super::*;
use crate::gpu::unet::{Block, Transformer};
use crate::gpu::{Backend, WeightRef};
use std::borrow::Cow;

fn cuda() -> Option<&'static CudaBackend> {
    let plat = crate::platform::detect();
    let g = plat.gpus.iter().find(|g| g.kind == crate::platform::GpuKind::Cuda)?;
    match CudaBackend::new(g.index) {
        Ok(b) => Some(Box::leak(Box::new(b))),
        Err(e) if e.to_string().starts_with("libnvrtc") => None,
        Err(e) => panic!("{e}"),
    }
}

fn rnd(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}

fn bf(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

fn unbf(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

/// A layer's weights (bf16, uploaded) and bias.
struct W {
    w: Vec<u16>,
    dev: crate::gpu::DeviceWeight,
    b: Vec<f32>,
    n_out: usize,
    n_in: usize,
}

impl W {
    fn new(be: &CudaBackend, n_out: usize, n_in: usize, scale: f32, seed: &mut u64) -> W {
        let mut w = vec![0u16; n_out * n_in];
        for v in w.iter_mut() {
            *v = bf(rnd(seed) * scale);
        }
        let dev = be.upload(&WeightRef::Bf16(&w), n_out, n_in).unwrap();
        let b = (0..n_out).map(|_| rnd(seed) * 0.2).collect();
        W { w, dev, b, n_out, n_in }
    }

    fn lin(&self) -> Lin<'_> {
        Lin {
            w: WeightRef::Bf16(&self.w),
            dev: &self.dev,
            n_out: self.n_out,
            n_in: self.n_in,
            bias: Some(&self.b),
        }
    }

    /// `y[r] = W x[r] (+ b)` over rows of n_in.
    fn apply(&self, x: &[f32], bias: bool) -> Vec<f32> {
        let rows = x.len() / self.n_in;
        let mut y = vec![0f32; rows * self.n_out];
        for r in 0..rows {
            let xr = &x[r * self.n_in..(r + 1) * self.n_in];
            for o in 0..self.n_out {
                let wr = &self.w[o * self.n_in..(o + 1) * self.n_in];
                let s: f32 = wr.iter().zip(xr).map(|(&a, &b)| unbf(a) * b).sum();
                y[r * self.n_out + o] = s + if bias { self.b[o] } else { 0.0 };
            }
        }
        y
    }
}

struct NormW {
    g: Vec<f32>,
    b: Vec<f32>,
}

impl NormW {
    fn new(c: usize, seed: &mut u64) -> NormW {
        NormW {
            g: (0..c).map(|_| 1.0 + rnd(seed) * 0.4).collect(),
            b: (0..c).map(|_| rnd(seed) * 0.4).collect(),
        }
    }

    fn norm(&self, groups: usize) -> Norm<'_> {
        Norm {
            gamma: &self.g,
            beta: &self.b,
            eps: 1e-5,
            groups,
        }
    }

    /// Group norm (`groups` > 0, over all pixels of one image) or layer norm (per row), then SiLU.
    fn apply(&self, x: &[f32], c: usize, groups: usize, silu: bool) -> Vec<f32> {
        let n = x.len() / c;
        let mut y = x.to_vec();
        let stats = |v: Vec<f64>| {
            let m = v.iter().sum::<f64>() / v.len() as f64;
            let var = v.iter().map(|a| (a - m) * (a - m)).sum::<f64>() / v.len() as f64;
            (m as f32, (1.0 / (var + 1e-5).sqrt()) as f32)
        };
        let spans: Vec<(Vec<usize>, std::ops::Range<usize>)> = if let Some(cpg) = c.checked_div(groups) {
            (0..groups).map(|g| ((0..n).collect(), g * cpg..(g + 1) * cpg)).collect()
        } else {
            (0..n).map(|p| (vec![p], 0..c)).collect()
        };
        for (px, chs) in spans {
            let (m, inv) = stats(px.iter().flat_map(|&p| chs.clone().map(move |ch| x[p * c + ch] as f64)).collect());
            for &p in &px {
                for ch in chs.clone() {
                    y[p * c + ch] = (x[p * c + ch] - m) * inv * self.g[ch] + self.b[ch];
                }
            }
        }
        if silu {
            y.iter_mut().for_each(|v| *v /= 1.0 + (-*v).exp());
        }
        y
    }
}

/// k x k convolution of `[h, w, cin]` (zero padding `pad`), weights `[cout][ky][kx][cin]`.
#[allow(clippy::too_many_arguments)]
fn conv(x: &[f32], h: usize, w: usize, cin: usize, wt: &W, k: usize, stride: usize, pad: usize) -> Vec<f32> {
    let oh = (h + 2 * pad - k) / stride + 1;
    let ow = (w + 2 * pad - k) / stride + 1;
    let mut cols = vec![0f32; oh * ow * k * k * cin];
    for oy in 0..oh {
        for ox in 0..ow {
            for ky in 0..k {
                for kx in 0..k {
                    let iy = (oy * stride + ky) as isize - pad as isize;
                    let ix = (ox * stride + kx) as isize - pad as isize;
                    if iy < 0 || ix < 0 || iy >= h as isize || ix >= w as isize {
                        continue;
                    }
                    let d = ((oy * ow + ox) * k * k + ky * k + kx) * cin;
                    let s = (iy as usize * w + ix as usize) * cin;
                    cols[d..d + cin].copy_from_slice(&x[s..s + cin]);
                }
            }
        }
    }
    wt.apply(&cols, true)
}

fn attention(q: &[f32], k: &[f32], v: &[f32], heads: usize, c: usize) -> Vec<f32> {
    let (tq, tk, dh) = (q.len() / c, k.len() / c, c / heads);
    let mut o = vec![0f32; tq * c];
    for h in 0..heads {
        for i in 0..tq {
            let s: Vec<f32> = (0..tk)
                .map(|j| (0..dh).map(|d| q[i * c + h * dh + d] * k[j * c + h * dh + d]).sum::<f32>() / (dh as f32).sqrt())
                .collect();
            let m = s.iter().fold(f32::MIN, |a, &b| a.max(b));
            let e: Vec<f32> = s.iter().map(|v| (v - m).exp()).collect();
            let z: f32 = e.iter().sum();
            for d in 0..dh {
                o[i * c + h * dh + d] = (0..tk).map(|j| e[j] * v[j * c + h * dh + d]).sum::<f32>() / z;
            }
        }
    }
    o
}

fn add(a: &mut [f32], b: &[f32]) {
    a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
}

fn rel(y: &[f32], r: &[f32]) -> f64 {
    let (mut n, mut d) = (0f64, 0f64);
    for (a, b) in y.iter().zip(r) {
        n += ((a - b) as f64).powi(2);
        d += (*b as f64).powi(2);
    }
    (n / d.max(1e-30)).sqrt()
}

/// Convolutions (3x3 with group norm + SiLU and per-image biases, a residual add, strided,
/// upsampled), a concatenation and a transformer, for two images, against float32.
#[test]
fn pass_matches_reference() {
    let Some(be) = cuda() else { return };
    let mut sess = CudaUnet::new(be).expect("the UNet kernels");
    check_pass(be, &mut sess, 64, 4, 2);
    // SD 1.x's 40, 80 and 160 channels per head. Both query block sizes
    // have a tail at 48 pixels and the text covers a partial second key tile.
    assert_eq!(sess.head_pad(40), Some(48));
    assert_eq!(sess.head_pad(80), Some(80));
    assert_eq!(sess.head_pad(160), Some(160));
    assert_eq!(sess.head_pad(161), None);
    check_pass(be, &mut sess, 160, 8, 2);
    check_pass(be, &mut sess, 160, 2, 4);
}

fn check_pass(be: &CudaBackend, sess: &mut CudaUnet, c: usize, self_heads: usize, cross_heads: usize) {
    let mut seed = 7u64;
    let s = &mut seed;
    // More text tokens (70) than pixels (48): the key planes are as long as the longer.
    let (h, w, c0, cd, m, nb, inner) = (8, 6, 32, 64, 70, 2, 256);
    let ct = 2 * c;
    let wc1 = W::new(be, c, 9 * c0, 0.1, s);
    let wc2 = W::new(be, c, 9 * c, 0.05, s);
    let wdn = W::new(be, c, 9 * c, 0.05, s);
    let wup = W::new(be, c, 9 * c, 0.05, s);
    let (pin, pout) = (W::new(be, ct, ct, 0.1, s), W::new(be, ct, ct, 0.1, s));
    let a1: Vec<W> = (0..4).map(|_| W::new(be, ct, ct, 0.1, s)).collect();
    let a2: Vec<W> = (0..4)
        .map(|i| W::new(be, ct, if i == 1 || i == 2 { cd } else { ct }, 0.1, s))
        .collect();
    let ff1 = W::new(be, 2 * inner, ct, 0.1, s);
    let ff2 = W::new(be, ct, inner, 0.05, s);
    let (n1, n2, nt) = (NormW::new(c0, s), NormW::new(c, s), NormW::new(ct, s));
    let lns: Vec<NormW> = (0..3).map(|_| NormW::new(ct, s)).collect();
    let bias_img: Vec<f32> = (0..nb * c).map(|_| rnd(s)).collect();
    let lat: Vec<Vec<f32>> = (0..nb).map(|_| (0..h * w * c0).map(|_| rnd(s) * 4.0).collect()).collect();
    let ctx: Vec<Vec<f32>> = (0..nb).map(|_| (0..m * cd).map(|_| rnd(s)).collect()).collect();
    // Self-attention with projection biases, cross-attention without.
    fn attn(ws: &[W], heads: usize, bias: bool) -> crate::gpu::unet::Attn<'_> {
        let l = |i: usize| if bias { ws[i].lin() } else { Lin { bias: None, ..ws[i].lin() } };
        crate::gpu::unet::Attn {
            q: l(0),
            k: l(1),
            v: l(2),
            o: ws[3].lin(),
            heads,
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn cv<'a>(x: usize, out: usize, w: &'a W, stride: usize, up: bool, pre: Option<(Norm<'a>, bool)>, add: Option<usize>) -> Op<'a> {
        Op::Conv {
            x,
            out,
            w: w.lin(),
            k: 3,
            stride,
            pad: 1,
            up,
            pre,
            bias: None,
            bias_per_image: false,
            add,
        }
    }
    let g = Graph {
        tensors: vec![
            [h, w, c0],
            [h, w, c],
            [h, w, c],
            [h / 2, w / 2, c],
            [h, w, c],
            [h, w, ct],
            [h, w, ct],
        ],
        ops: vec![
            Op::Conv {
                x: 0,
                out: 1,
                w: wc1.lin(),
                k: 3,
                stride: 1,
                pad: 1,
                up: false,
                pre: Some((n1.norm(8), true)),
                bias: Some(Cow::Borrowed(&bias_img)),
                bias_per_image: true,
                add: None,
            },
            cv(1, 2, &wc2, 1, false, Some((n2.norm(16), true)), Some(1)),
            cv(2, 3, &wdn, 2, false, None, None),
            cv(3, 4, &wup, 1, true, None, None),
            Op::Concat { a: 4, b: 2, out: 5 },
            Op::Transformer {
                x: 5,
                out: 6,
                t: Transformer {
                    norm: nt.norm(32),
                    proj_in: pin.lin(),
                    blocks: vec![Block {
                        n1: lns[0].norm(0),
                        a1: attn(&a1, self_heads, true),
                        n2: lns[1].norm(0),
                        a2: attn(&a2, cross_heads, false),
                        n3: lns[2].norm(0),
                        ff1: ff1.lin(),
                        ff2: ff2.lin(),
                    }],
                    proj_out: pout.lin(),
                },
            },
        ],
        input: 0,
        output: 6,
        ctx_dim: cd,
    };
    let items: Vec<Item> = (0..nb)
        .map(|b| Item {
            latent: &lat[b],
            ctx: &ctx[b],
            ctx_len: m,
        })
        .collect();
    let mut out = vec![Vec::new(); nb];
    // Twice: the second pass reuses the session's buffers, bit for bit the same output.
    assert!(sess.forward(&g, &items, &mut out), "device pass failed");
    let first = out.clone();
    assert!(sess.forward(&g, &items, &mut out), "device pass failed");
    assert!(first == out, "a second pass changed the output");
    // Other contexts give a different output, and the first ones again the first output.
    let ctx2: Vec<Vec<f32>> = ctx.iter().map(|c| c.iter().map(|v| v * 0.5).collect()).collect();
    let items2: Vec<Item> = (0..nb)
        .map(|b| Item {
            latent: &lat[b],
            ctx: &ctx2[b],
            ctx_len: m,
        })
        .collect();
    assert!(sess.forward(&g, &items2, &mut out), "device pass failed");
    assert!(first != out, "new contexts must not reuse the old keys / values");
    assert!(sess.forward(&g, &items, &mut out), "device pass failed");
    assert!(first == out, "back to the first contexts: not the first output");
    for b in 0..nb {
        let mut t1 = conv(&n1.apply(&lat[b], c0, 8, true), h, w, c0, &wc1, 3, 1, 1);
        for r in t1.chunks_mut(c) {
            for o in 0..c {
                r[o] += bias_img[b * c + o] - wc1.b[o];
            }
        }
        let mut t2 = conv(&n2.apply(&t1, c, 16, true), h, w, c, &wc2, 3, 1, 1);
        add(&mut t2, &t1);
        let t3 = conv(&t2, h, w, c, &wdn, 3, 2, 1);
        let mut upx = vec![0f32; h * w * c];
        for y in 0..h {
            for x in 0..w {
                let s = ((y / 2) * (w / 2) + x / 2) * c;
                upx[(y * w + x) * c..(y * w + x + 1) * c].copy_from_slice(&t3[s..s + c]);
            }
        }
        let t4 = conv(&upx, h, w, c, &wup, 3, 1, 1);
        let mut t5 = vec![0f32; h * w * ct];
        for p in 0..h * w {
            t5[p * ct..p * ct + c].copy_from_slice(&t4[p * c..(p + 1) * c]);
            t5[p * ct + c..(p + 1) * ct].copy_from_slice(&t2[p * c..(p + 1) * c]);
        }
        let mut hs = pin.apply(&nt.apply(&t5, ct, 32, false), true);
        let hn = lns[0].apply(&hs, ct, 0, false);
        let o = attention(
            &a1[0].apply(&hn, true),
            &a1[1].apply(&hn, true),
            &a1[2].apply(&hn, true),
            self_heads,
            ct,
        );
        add(&mut hs, &a1[3].apply(&o, true));
        let hn = lns[1].apply(&hs, ct, 0, false);
        let o = attention(
            &a2[0].apply(&hn, false),
            &a2[1].apply(&ctx[b], false),
            &a2[2].apply(&ctx[b], false),
            cross_heads,
            ct,
        );
        add(&mut hs, &a2[3].apply(&o, true));
        let f = ff1.apply(&lns[2].apply(&hs, ct, 0, false), true);
        let gg: Vec<f32> = f
            .chunks(2 * inner)
            .flat_map(|r| {
                (0..inner)
                    .map(|j| r[j] * crate::sd::ops::gelu_erf(r[inner + j]))
                    .collect::<Vec<_>>()
            })
            .collect();
        add(&mut hs, &ff2.apply(&gg, true));
        let mut t6 = pout.apply(&hs, true);
        add(&mut t6, &t5);
        let e = rel(&out[b], &t6);
        eprintln!("heads {} and {}, image {b}: rel L2 {e:.2e}", ct / self_heads, ct / cross_heads);
        assert!(e < 2e-5, "image {b}: rel L2 {e:.2e}");
    }
}

/// A ViT encoder of two layers (heads of 72, padded to 80; an MLP of 96 with 32 zero-padded
/// rows) for three images in one pass, against float32; each image alone; and the heads padded
/// to 96, the same bits.
#[test]
fn vit_matches_reference() {
    use crate::gpu::unet::{Attn, Vit, VitLayer};
    let Some(be) = cuda() else { return };
    let mut sess = CudaUnet::new(be).unwrap();
    let mut seed = 11u64;
    let (c, heads, inner, pad, n, nb) = (288, 4, 96, 32, 100, 3);
    struct L {
        ln: [NormW; 2],
        a: [W; 4],
        fc1: W,
        fc2: W,
    }
    let mut layers = Vec::new();
    for _ in 0..2 {
        let ln = [NormW::new(c, &mut seed), NormW::new(c, &mut seed)];
        let a = [0, 1, 2, 3].map(|_| W::new(be, c, c, 0.15, &mut seed));
        // fc1's padded rows and their biases are zero, as fc2's padded columns.
        let mut w1 = vec![0u16; (inner + pad) * c];
        for v in w1[..inner * c].iter_mut() {
            *v = bf(rnd(&mut seed) * 0.15);
        }
        let mut b1: Vec<f32> = (0..inner).map(|_| rnd(&mut seed) * 0.2).collect();
        b1.resize(inner + pad, 0.0);
        let mut w2 = vec![0u16; c * (inner + pad)];
        for row in w2.chunks_mut(inner + pad) {
            for v in row[..inner].iter_mut() {
                *v = bf(rnd(&mut seed) * 0.15);
            }
        }
        let b2 = (0..c).map(|_| rnd(&mut seed) * 0.2).collect();
        let up = |w: &Vec<u16>, o: usize, i: usize| be.upload(&WeightRef::Bf16(w), o, i).unwrap();
        let (d1, d2) = (up(&w1, inner + pad, c), up(&w2, c, inner + pad));
        layers.push(L {
            ln,
            a,
            fc1: W {
                w: w1,
                dev: d1,
                b: b1,
                n_out: inner + pad,
                n_in: c,
            },
            fc2: W {
                w: w2,
                dev: d2,
                b: b2,
                n_out: c,
                n_in: inner + pad,
            },
        });
    }
    let fin = NormW::new(c, &mut seed);
    let m = Vit {
        dim: c,
        layers: layers
            .iter()
            .map(|l| VitLayer {
                ln1: l.ln[0].norm(0),
                attn: Attn {
                    q: l.a[0].lin(),
                    k: l.a[1].lin(),
                    v: l.a[2].lin(),
                    o: l.a[3].lin(),
                    heads,
                },
                ln2: l.ln[1].norm(0),
                fc1: l.fc1.lin(),
                fc2: l.fc2.lin(),
            })
            .collect(),
        final_norm: fin.norm(0),
    };
    let xs: Vec<Vec<f32>> = (0..nb).map(|_| (0..n * c).map(|_| rnd(&mut seed) * 2.0).collect()).collect();
    let refs: Vec<&[f32]> = xs.iter().map(|x| &x[..]).collect();
    let mut out = vec![Vec::new(); nb];
    assert!(sess.vit(&m, &refs, &mut out), "the session declined");
    for (b, x) in xs.iter().enumerate() {
        let mut hs = x.clone();
        for l in &layers {
            let hn = l.ln[0].apply(&hs, c, 0, false);
            let o = attention(
                &l.a[0].apply(&hn, true),
                &l.a[1].apply(&hn, true),
                &l.a[2].apply(&hn, true),
                heads,
                c,
            );
            add(&mut hs, &l.a[3].apply(&o, true));
            let g: Vec<f32> = l
                .fc1
                .apply(&l.ln[1].apply(&hs, c, 0, false), true)
                .into_iter()
                .map(crate::kernels::gelu_tanh)
                .collect();
            add(&mut hs, &l.fc2.apply(&g, true));
        }
        let want = fin.apply(&hs, c, 0, false);
        let e = rel(&out[b], &want);
        eprintln!("image {b}: rel L2 {e:.2e}");
        assert!(e < 2e-5, "image {b}: rel L2 {e:.2e}");
        let mut one = vec![Vec::new()];
        assert!(sess.vit(&m, &[&x[..]], &mut one));
        assert_eq!(one[0], out[b], "image {b} alone");
    }
    sess.no80 = true;
    let mut wide = vec![Vec::new(); nb];
    assert!(sess.vit(&m, &refs, &mut wide));
    assert!(wide == out, "heads padded to 96, not 80: other bits");
}

/// Encoder activations, causal masking and SDXL's unnormalized penultimate state.
#[test]
fn clip_matches_reference() {
    use crate::gpu::dit::{ClipBlock, ClipModel};
    let Some(be) = cuda() else { return };
    let mut sess = be.clip_session().expect("CLIP text plan");
    const C: usize = 128;
    let mut seed = 27u64;
    let norms = [0, 1, 2].map(|_| NormW::new(C, &mut seed));
    let proj = [0, 1, 2, 3].map(|_| W::new(be, C, C, 0.1, &mut seed));
    let fc1 = W::new(be, C * 2, C, 0.2, &mut seed);
    let fc2 = W::new(be, C, C * 2, 0.15, &mut seed);
    fn lin(w: &W) -> dit::Lin<'_> {
        dit::Lin {
            w: WeightRef::Bf16(&w.w),
            dev: &w.dev,
            n_out: w.n_out,
            n_in: w.n_in,
            bias: Some(&w.b),
            side: None,
            side_gains: Vec::new(),
            rot: None,
        }
    }
    let block = || ClipBlock {
        ln1: [&norms[0].g, &norms[0].b],
        q: lin(&proj[0]),
        k: lin(&proj[1]),
        v: lin(&proj[2]),
        o: lin(&proj[3]),
        ln2: [&norms[1].g, &norms[1].b],
        fc1: lin(&fc1),
        fc2: lin(&fc2),
    };
    let mut model = ClipModel {
        dim: C,
        heads: 2,
        eps: 1e-5,
        gelu: false,
        blocks: vec![block(), block()],
        final_ln: [&norms[2].g, &norms[2].b],
    };
    let (mut out, mut pen) = (Vec::new(), Vec::new());
    for (n, gelu) in [(77, true), (128, false), (1, false)] {
        model.gelu = gelu;
        let mut x: Vec<f32> = (0..n * C).map(|_| rnd(&mut seed) * 2.0).collect();
        assert!(sess.forward(&model, &x, n, Some(&mut pen), &mut out));
        for i in 0..2 {
            let norm = norms[0].apply(&x, C, 0, false);
            let [q, k, v, o] = &proj;
            let a = crate::sd::ops::attention(
                &q.apply(&norm, true),
                &k.apply(&norm, true),
                &v.apply(&norm, true),
                n,
                n,
                2,
                64,
                true,
            );
            add(&mut x, &o.apply(&a, true));
            let mut f = fc1.apply(&norms[1].apply(&x, C, 0, false), true);
            for y in &mut f {
                *y = if gelu {
                    crate::sd::ops::gelu_erf(*y)
                } else {
                    crate::sd::ops::quick_gelu(*y)
                };
            }
            add(&mut x, &fc2.apply(&f, true));
            if i == 0 {
                assert_eq!(pen.len(), x.len());
                assert!(rel(&pen, &x) < 2e-5);
            }
        }
        let expected = norms[2].apply(&x, C, 0, false);
        assert_eq!(out.len(), expected.len());
        let error = rel(&out, &expected);
        eprintln!("CLIP {n} tokens, GELU {gelu}: rel L2 {error:.2e}");
        assert!(error < 2e-5);
    }
    // The causal attention kernel has space for 128 scores per query.
    assert!(!sess.forward(&model, &vec![0.0; 129 * C], 129, None, &mut out));
}

/// A skip connection keeps the input live past its first use. Once consumed,
/// a later, larger tensor can grow its slot. Contiguous slot bases stay aligned.
#[test]
fn activation_layout_handles_skips_and_growing_tensors() {
    let mut g = Graph {
        tensors: vec![[1, 1, 64], [1, 1, 128], [1, 1, 256], [1, 1, 320], [1, 1, 640]],
        ops: vec![
            Op::Concat { a: 0, b: 0, out: 1 },
            Op::Concat { a: 1, b: 1, out: 2 },
            Op::Concat { a: 0, b: 2, out: 3 },
            Op::Concat { a: 3, b: 3, out: 4 },
        ],
        input: 0,
        output: 4,
        ctx_dim: 0,
    };
    for batch in [1, 2, 3] {
        let (bytes, at) = tensor_layout(&g, batch).unwrap();
        assert!(at.iter().all(|p| p.is_multiple_of(256)));
        assert_eq!(bytes, batch * (64 + 320 + 640) * 4);
        for live in [&[0, 1, 2][..], &[0, 2, 3], &[3, 4]] {
            for &i in live {
                let end = at[i] + (batch * g.tensors[i][2] * 4) as u64;
                assert!(end <= bytes as u64);
                assert!(live.iter().all(|&j| i == j || at[i] > at[j] || end <= at[j]));
            }
        }
    }
    assert!(tensor_layout(&g, usize::MAX).is_none());
    g.ops.swap(0, 1);
    assert!(tensor_layout(&g, 1).is_none());
}

#[test]
fn bf16_half_check_covers_every_bit_pattern() {
    let mut v = [0x3f80u16; 131];
    for w in 0..=u16::MAX {
        let x = unbf(w);
        v[65] = w;
        assert_eq!(exact_in_half(&v), x.is_finite() && half::f16::from_f32(x).to_f32() == x, "{w:04x}");
    }
    let mut large = vec![0x3f80; 512 * 1024 + 1];
    assert!(exact_in_half(&large));
    *large.last_mut().unwrap() = 0x3333;
    assert!(!exact_in_half(&large));
}

/// Exercise both matrix tails, padded row strides, residual writes, and small
/// bf16 weights whose low halves in the three-product GEMM are nonzero.
#[test]
fn dense_bf16_matches_general_split_gemm() {
    let Some(be) = cuda() else { return };
    let mut sess = CudaUnet::new(be).unwrap();
    let mut seed = 87;
    let mut seen = [false; 2];
    for (rows, ni, no, scale) in [(1, 32, 13, 0.1), (77, 96, 81, 0.00001), (128, 320, 192, 0.02)] {
        let w = W::new(be, no, ni, scale, &mut seed);
        let (xs, ys) = (ni + 32, no + 12);
        let x: Vec<f32> = (0..rows * xs).map(|_| rnd(&mut seed) * 3.0).collect();
        let initial: Vec<f32> = (0..rows * ys).map(|_| rnd(&mut seed)).collect();
        assert!(sess.ensure(S::Xc as usize, x.len() * 4));
        assert!(sess.ensure(S::Yg as usize, initial.len() * 4));
        let (xb, yb) = (sess.sc(S::Xc), sess.sc(S::Yg));
        assert!(be.htod(xb, &x));
        for add in [false, true] {
            let mut expected = Vec::new();
            for dense in [false, true] {
                sess.dense_bf16 = dense;
                let l = sess.wl(&w.lin()).unwrap();
                assert_eq!(matches!(l.k, Kernel::Bf16(_)), dense);
                if let Kernel::Bf16(f) = l.k {
                    let exact = exact_in_half(&w.w);
                    assert_eq!(f == sess.f.bf16_h, exact);
                    seen[usize::from(exact)] = true;
                }
                assert!(be.htod(yb, &initial));
                assert!(sess.gemm(&l, xb, xs, rows, yb, ys, add));
                let mut y = vec![0.0; initial.len()];
                assert!(be.dtoh(&mut y, yb));
                if dense {
                    assert!(y == expected, "{rows}x{ni}x{no} add={add}");
                } else {
                    expected = y;
                }
            }
        }
    }
    assert_eq!(seen, [true, true]);
}
