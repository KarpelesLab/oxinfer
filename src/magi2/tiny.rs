//! Tiny random MAGI-2 checkpoints (noise from a fixed-seed generator, every value exact in
//! bf16) and the inputs of the parity tests against the preview's Python reference: the Rust
//! side writes the files ([`write_fixture`]), `tools/magi2_tiny_ref.py` runs the reference's own
//! modules on them (pure-torch stand-ins for its Triton / FlashAttention kernels) and stores the
//! outputs in `tests/data/magi2_tiny_ref.json`, which the tests compare with.
//!
//! The preview: 4 layers of 64 (4 query heads of 16 over 2 key / value heads), 4 hyper-connection
//! streams, multi-modality layers 0 and 3, MoE layers 1 and 2 (2 heads of 32, 4 experts each, 2
//! per token, experts 16 wide). The refiner: 3 layers of 64, multi-modality layers 0 and 2,
//! window attention over blocks of 2 x 2 x 2 with a radius of one block.

use super::config::{DitConfig, MhcLayout, MoeConfig, RefinerConfig};
use anyhow::Result;
use serde_json::{Value, json};
use std::path::Path;

pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    /// Uniform in `[-1, 1)`, rounded to bf16.
    pub(crate) fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
        half::bf16::from_f32(v).to_f32()
    }
}

/// Float32 tensors of one safetensors file (also how the CLI saves latents).
#[derive(Default)]
pub struct Tensors {
    pub(crate) list: Vec<(String, Vec<usize>, Vec<f32>)>,
}

impl Tensors {
    pub(crate) fn add(&mut self, rng: &mut Rng, name: &str, shape: &[usize], scale: f32, bias: f32) {
        let n: usize = shape.iter().product();
        let v = (0..n).map(|_| half::bf16::from_f32(bias + scale * rng.next()).to_f32()).collect();
        self.list.push((name.to_string(), shape.to_vec(), v));
    }

    pub fn put(&mut self, name: &str, shape: &[usize], v: Vec<f32>) {
        self.list.push((name.to_string(), shape.to_vec(), v));
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        let mut head = serde_json::Map::new();
        let mut off = 0usize;
        for (n, s, v) in &self.list {
            head.insert(
                n.clone(),
                json!({"dtype": "F32", "shape": s, "data_offsets": [off, off + 4 * v.len()]}),
            );
            off += 4 * v.len();
        }
        head.insert("__metadata__".into(), json!({"format": "pt"}));
        let mut h = serde_json::to_vec(&Value::Object(head))?;
        while h.len() % 8 != 0 {
            h.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + h.len() + off);
        out.extend_from_slice(&(h.len() as u64).to_le_bytes());
        out.extend_from_slice(&h);
        for (_, _, v) in &self.list {
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(path, out)?;
        Ok(())
    }
}

/// The tiny preview's config (mirrored in `tools/magi2_tiny_ref.py`).
pub fn preview_config() -> DitConfig {
    let mut c = DitConfig::preview();
    c.layers = 4;
    c.hidden = 64;
    c.head_dim = 16;
    c.q_heads = 4;
    c.kv_heads = 2;
    c.video_in = 8;
    c.audio_in = 6;
    c.text_in = 12;
    c.ffn = 128;
    c.mm_layers = vec![0, 3];
    c.streams = 4;
    c.sink_tokens = 1;
    c.moe = MoeConfig {
        experts: 4,
        top_k: 2,
        heads: 2,
        expert_inter: 16,
        shared_inter: 16,
        modality_inter: 16,
        route_scale: 2.5,
        route_norm: true,
        sigmoid: true,
        layers: vec![1, 2],
        split: 64,
        gate_up: super::config::GateUp::Interleaved,
    };
    c.mhc = MhcLayout::Preview;
    c.time_channels = 16;
    c
}

/// The tiny refiner's config.
pub fn refiner_config() -> RefinerConfig {
    let mut c = RefinerConfig::release();
    c.layers = 3;
    c.hidden = 64;
    c.head_dim = 16;
    c.kv_heads = 2;
    c.video_in = 8;
    c.audio_in = 6;
    c.text_in = 12;
    c.ffn = 168;
    c.mm_layers = vec![0, 2];
    c.block = [2, 2, 2];
    c.radius = [1, 1, 1];
    c
}

fn adapters(t: &mut Tensors, r: &mut Rng, width: usize, vin: usize, ain: usize, tin: usize, hd: usize) {
    t.add(r, "pre_adapter.video_embedder.weight", &[width, vin], 0.6, 0.0);
    t.add(r, "pre_adapter.video_embedder.bias", &[width], 0.2, 0.0);
    t.add(r, "pre_adapter.audio_embedder.weight", &[width, ain], 0.6, 0.0);
    t.add(r, "pre_adapter.audio_embedder.bias", &[width], 0.2, 0.0);
    t.add(r, "pre_adapter.text_embedder.weight", &[width, tin], 0.5, 0.0);
    t.add(r, "pre_adapter.text_embedder.bias", &[width], 0.2, 0.0);
    t.put("pre_adapter.rope.bands", &[hd / 8], super::nn::freq_bands(hd / 8));
    t.add(r, "post_adapter.final_norm_video.weight", &[width], 0.3, 0.0);
    t.add(r, "post_adapter.final_norm_audio.weight", &[width], 0.3, 0.0);
    t.add(
        r,
        "post_adapter.final_linear_video.weight",
        &[vin, width],
        1.0 / (width as f32).sqrt(),
        0.0,
    );
    t.add(
        r,
        "post_adapter.final_linear_audio.weight",
        &[ain, width],
        1.0 / (width as f32).sqrt(),
        0.0,
    );
}

#[allow(clippy::too_many_arguments)]
fn attention(t: &mut Tensors, r: &mut Rng, p: &str, h: usize, hq: usize, hkv: usize, hd: usize, nm: usize, sinks: usize, gate: bool) {
    let s = 1.5 / (h as f32).sqrt();
    t.add(r, &format!("{p}.pre_norm.weight"), &[nm * h], 0.3, 0.0);
    t.add(r, &format!("{p}.linear_qkv.weight"), &[nm * (hq + 2 * hkv) * hd, h], s, 0.0);
    if gate {
        t.add(r, &format!("{p}.linear_g.weight"), &[nm * hq, h], s, 0.0);
    }
    t.add(
        r,
        &format!("{p}.linear_proj.weight"),
        &[nm * h, hq * hd],
        1.0 / ((hq * hd) as f32).sqrt(),
        0.0,
    );
    t.add(r, &format!("{p}.q_norm.weight"), &[nm * hd], 0.3, 0.0);
    t.add(r, &format!("{p}.k_norm.weight"), &[nm * hd], 0.3, 0.0);
    if sinks > 0 {
        t.add(r, &format!("{p}.sinks"), &[sinks, hq], 1.0, 0.0);
    }
}

/// The tiny preview checkpoint's tensors.
pub(crate) fn preview_tensors(c: &DitConfig, seed: u64) -> Tensors {
    let mut t = Tensors::default();
    let r = &mut Rng(seed);
    let (h, n) = (c.hidden, c.streams);
    adapters(&mut t, r, c.width(), c.video_in, c.audio_in, c.text_in, c.head_dim);
    for l in 0..c.layers {
        let p = format!("block.layers.{l}");
        let nm = c.modalities(l);
        attention(
            &mut t,
            r,
            &format!("{p}.attention"),
            h,
            c.heads(),
            c.kv_heads,
            c.head_dim,
            nm,
            c.sink_tokens,
            true,
        );
        for s in ["attn", "mlp"] {
            for w in ["pre", "post", "res"] {
                t.add(r, &format!("{p}.mhc_alpha_{w}_{s}"), &[1], 0.5, 1.0);
            }
            t.add(r, &format!("{p}.mhc_bias_pre_{s}"), &[n], 1.0, 0.0);
            t.add(r, &format!("{p}.mhc_bias_post_{s}"), &[n], 1.0, 0.0);
            t.add(r, &format!("{p}.mhc_bias_res_{s}"), &[n, n], 2.0, 0.0);
            t.add(r, &format!("{p}.mhc_phi_fused_{s}"), &[n * h, 2 * n + n * n], 2.0, 0.0);
        }
        t.add(r, &format!("{p}.mhc_norm.weight"), &[nm * n * h], 0.3, 0.0);
        let mp = format!("{p}.mlp");
        let si = 1.0 / (h as f32).sqrt();
        if c.is_moe(l) {
            let m = &c.moe;
            let ne = m.heads * m.experts;
            let dh = h / m.heads;
            t.add(r, &format!("{mp}.pre_norm.weight"), &[3 * h], 0.3, 0.0);
            t.add(r, &format!("{mp}.split_linear.weight"), &[h, h], 1.5 * si, 0.0);
            t.add(r, &format!("{mp}.merge_linear.weight"), &[h, h], si, 0.0);
            t.add(
                r,
                &format!("{mp}.shared_expert_fc1.weight"),
                &[2 * m.shared_inter, h],
                1.5 * si,
                0.0,
            );
            t.add(
                r,
                &format!("{mp}.shared_expert_fc2.weight"),
                &[h, m.shared_inter],
                1.0 / (m.shared_inter as f32).sqrt(),
                0.0,
            );
            t.add(
                r,
                &format!("{mp}.modality_specific_shared_expert_fc1.weight"),
                &[3 * 2 * m.modality_inter, h],
                1.5 * si,
                0.0,
            );
            t.add(
                r,
                &format!("{mp}.modality_specific_shared_expert_fc2.weight"),
                &[3 * h, m.modality_inter],
                1.0 / (m.modality_inter as f32).sqrt(),
                0.0,
            );
            t.add(r, &format!("{mp}.moe_mlp.gate"), &[ne, dh], 0.5, 0.0);
            t.add(
                r,
                &format!("{mp}.moe_mlp.W_gate"),
                &[ne, dh, m.expert_inter],
                1.5 / (dh as f32).sqrt(),
                0.0,
            );
            t.add(
                r,
                &format!("{mp}.moe_mlp.W_up"),
                &[ne, dh, m.expert_inter],
                1.5 / (dh as f32).sqrt(),
                0.0,
            );
            t.add(
                r,
                &format!("{mp}.moe_mlp.W_down"),
                &[ne, m.expert_inter, dh],
                1.0 / (m.expert_inter as f32).sqrt(),
                0.0,
            );
            t.add(r, &format!("{mp}.moe_mlp.router.expert_bias"), &[ne], 0.1, 0.0);
            t.put(&format!("{mp}.moe_mlp.router.expert_bias_ema"), &[ne], vec![0.0; ne]);
        } else {
            t.add(r, &format!("{mp}.pre_norm.weight"), &[nm * h], 0.3, 0.0);
            t.add(r, &format!("{mp}.{}.weight", c.dense_up), &[nm * 2 * c.ffn, h], 1.5 * si, 0.0);
            t.add(
                r,
                &format!("{mp}.down_proj.weight"),
                &[nm * h, c.ffn],
                1.0 / (c.ffn as f32).sqrt(),
                0.0,
            );
        }
    }
    t
}

/// The tiny refiner checkpoint's tensors.
pub(crate) fn refiner_tensors(c: &RefinerConfig, seed: u64) -> Tensors {
    let mut t = Tensors::default();
    let r = &mut Rng(seed);
    let h = c.hidden;
    adapters(&mut t, r, h, c.video_in, c.audio_in, c.text_in, c.head_dim);
    for l in 0..c.layers {
        let p = format!("block.layers.{l}");
        let nm = c.modalities(l);
        attention(
            &mut t,
            r,
            &format!("{p}.attention"),
            h,
            c.heads(),
            c.kv_heads,
            c.head_dim,
            nm,
            0,
            c.gating,
        );
        let si = 1.0 / (h as f32).sqrt();
        t.add(r, &format!("{p}.mlp.pre_norm.weight"), &[nm * h], 0.3, 0.0);
        t.add(r, &format!("{p}.mlp.up_gate_proj.weight"), &[nm * 2 * c.ffn, h], 1.5 * si, 0.0);
        t.add(
            r,
            &format!("{p}.mlp.down_proj.weight"),
            &[nm * h, c.ffn],
            0.5 / (c.ffn as f32).sqrt(),
            0.0,
        );
    }
    t
}

/// The tiny preview checkpoint rewritten in MAGI-2's layout (`super::magi2_full`): the
/// hyper-connections' norm weights, alphas and `1 / sqrt(n C)` folded into per-modality
/// projections, the final norms into the heads, the experts' `W_gate` / `W_up` interleaved into
/// `W_gate_up` (`W x` orientation), the renamed shared experts, one-dimensional sinks, no stored
/// rotary bands. Under the inferred semantics it is the same function as the preview's.
#[cfg(all(test, has_test_data))]
pub(crate) fn full_layout_of(c: &DitConfig, t: &Tensors) -> Tensors {
    let get = |n: &str| t.list.iter().find(|x| x.0 == n).unwrap_or_else(|| panic!("{n}"));
    let mut o = Tensors::default();
    let (n, h) = (c.streams, c.hidden);
    let (w, k) = (n * h, 2 * n + n * n);
    for (name, shape, v) in &t.list {
        if name.starts_with("pre_adapter.") && name != "pre_adapter.rope.bands" {
            o.put(name, shape, v.clone());
        }
    }
    for m in ["video", "audio"] {
        let nw = &get(&format!("post_adapter.final_norm_{m}.weight")).2;
        let (_, sh, lw) = get(&format!("post_adapter.final_linear_{m}.weight"));
        let f: Vec<f32> = lw.iter().enumerate().map(|(i, &x)| x * (1.0 + nw[i % sh[1]])).collect();
        o.put(&format!("post_adapter.final_linear_{m}.weight"), sh, f);
    }
    for l in 0..c.layers {
        let p = format!("block.layers.{l}");
        let nm = c.modalities(l);
        for (name, shape, v) in &t.list {
            if let Some(rest) = name.strip_prefix(&format!("{p}.attention.")) {
                if rest == "sinks" {
                    o.put(name, &[shape[1]], v.clone());
                } else {
                    o.put(name, shape, v.clone());
                }
            }
        }
        let norm = &get(&format!("{p}.mhc_norm.weight")).2;
        let scale = 1.0 / (w as f32).sqrt();
        for s in ["attn", "mlp"] {
            let phi = &get(&format!("{p}.mhc_phi_fused_{s}")).2;
            let a: Vec<f32> = ["pre", "post", "res"]
                .iter()
                .map(|x| get(&format!("{p}.mhc_alpha_{x}_{s}")).2[0])
                .collect();
            let mut proj = vec![0f32; nm * k * w];
            for m in 0..nm {
                for j in 0..k {
                    let al = a[if j < n {
                        0
                    } else if j < 2 * n {
                        1
                    } else {
                        2
                    }];
                    for i in 0..w {
                        proj[(m * k + j) * w + i] = phi[i * k + j] * (1.0 + norm[m * w + i]) * al * scale;
                    }
                }
            }
            o.put(&format!("{p}.mhc_{s}.proj.weight"), &[nm * k, w], proj);
            let mut b = get(&format!("{p}.mhc_bias_pre_{s}")).2.clone();
            b.extend_from_slice(&get(&format!("{p}.mhc_bias_post_{s}")).2);
            b.extend_from_slice(&get(&format!("{p}.mhc_bias_res_{s}")).2);
            o.put(&format!("{p}.mhc_{s}.bias"), &[k], b);
        }
        let mp = format!("{p}.mlp");
        let cp = |o: &mut Tensors, from: &str, to: &str| {
            let (_, sh, v) = get(&format!("{mp}.{from}"));
            o.put(&format!("{mp}.{to}"), sh, v.clone());
        };
        cp(&mut o, "pre_norm.weight", "pre_norm.weight");
        if c.is_moe(l) {
            let m = &c.moe;
            let (ne, dh, de) = (m.heads * m.experts, m.split / m.heads, m.expert_inter);
            cp(&mut o, "split_linear.weight", "split_linear.weight");
            cp(&mut o, "merge_linear.weight", "merge_linear.weight");
            cp(&mut o, "shared_expert_fc1.weight", "shared_gate_up_proj.weight");
            cp(&mut o, "shared_expert_fc2.weight", "shared_down_proj.weight");
            cp(&mut o, "modality_specific_shared_expert_fc1.weight", "modality_gate_up_proj.weight");
            cp(&mut o, "modality_specific_shared_expert_fc2.weight", "modality_down_proj.weight");
            cp(&mut o, "moe_mlp.gate", "moe_mlp.router.weight");
            cp(&mut o, "moe_mlp.router.expert_bias", "moe_mlp.router.expert_bias");
            let (g, u, d) = (
                &get(&format!("{mp}.moe_mlp.W_gate")).2,
                &get(&format!("{mp}.moe_mlp.W_up")).2,
                &get(&format!("{mp}.moe_mlp.W_down")).2,
            );
            let mut gu = vec![0f32; ne * 2 * de * dh];
            let mut dn = vec![0f32; ne * dh * de];
            for e in 0..ne {
                for r in 0..dh {
                    for j in 0..de {
                        gu[(e * 2 * de + 2 * j) * dh + r] = g[(e * dh + r) * de + j];
                        gu[(e * 2 * de + 2 * j + 1) * dh + r] = u[(e * dh + r) * de + j];
                        dn[(e * dh + r) * de + j] = d[(e * de + j) * dh + r];
                    }
                }
            }
            o.put(&format!("{mp}.moe_mlp.W_gate_up"), &[ne, 2 * de, dh], gu);
            o.put(&format!("{mp}.moe_mlp.W_down"), &[ne, dh, de], dn);
        } else {
            cp(&mut o, &format!("{}.weight", c.dense_up), "gate_up_proj.weight");
            cp(&mut o, "down_proj.weight", "down_proj.weight");
        }
    }
    o
}

/// A tiny checkpoint written directly in MAGI-2's layout with its own proportions: 8 query
/// heads of 16 over a hidden size of 64, MoE heads of 64 over a split of 128 (wider than the
/// hidden size), dense layers 0 and 3 (multi-modality), MoE layers 1 and 2.
#[cfg(all(test, has_test_data))]
pub(crate) fn full_tensors(seed: u64) -> Tensors {
    full_tensors_sized(seed, &FullDims::default())
}

/// The sizes of [`full_tensors_sized`].
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) struct FullDims {
    pub hidden: usize,
    pub head_dim: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    /// MoE split width, heads, experts per head, expert width, shared / per-modality width.
    pub split: usize,
    pub moe_heads: usize,
    pub experts: usize,
    pub expert_inter: usize,
    pub shared_inter: usize,
    /// The dense layers' SwiGLU width.
    pub ffn: usize,
    /// Video, audio and text input channels.
    pub inputs: [usize; 3],
}

#[cfg(test)]
impl Default for FullDims {
    fn default() -> Self {
        Self {
            hidden: 64,
            head_dim: 16,
            q_heads: 8,
            kv_heads: 2,
            split: 128,
            moe_heads: 2,
            experts: 4,
            expert_inter: 16,
            shared_inter: 16,
            ffn: 128,
            inputs: [8, 6, 12],
        }
    }
}

/// [`full_tensors`] of other sizes.
#[cfg(test)]
pub(crate) fn full_tensors_sized(seed: u64, d: &FullDims) -> Tensors {
    let mut t = Tensors::default();
    let r = &mut Rng(seed);
    let (h, n, hd, hq, hkv) = (d.hidden, 4usize, d.head_dim, d.q_heads, d.kv_heads);
    let (w, k) = (n * h, 2 * n + n * n);
    let (split, mh, ex, de, si) = (d.split, d.moe_heads, d.experts, d.expert_inter, d.shared_inter);
    let sh = 1.5 / (h as f32).sqrt();
    for (m, cin) in [("video", d.inputs[0]), ("audio", d.inputs[1]), ("text", d.inputs[2])] {
        t.add(r, &format!("pre_adapter.{m}_embedder.weight"), &[w, cin], 0.6, 0.0);
        t.add(r, &format!("pre_adapter.{m}_embedder.bias"), &[w], 0.2, 0.0);
    }
    t.add(
        r,
        "post_adapter.final_linear_video.weight",
        &[d.inputs[0], w],
        1.0 / (w as f32).sqrt(),
        0.0,
    );
    t.add(
        r,
        "post_adapter.final_linear_audio.weight",
        &[d.inputs[1], w],
        1.0 / (w as f32).sqrt(),
        0.0,
    );
    for l in 0..4 {
        let p = format!("block.layers.{l}");
        let nm = if l == 0 || l == 3 { 3 } else { 1 };
        let a = format!("{p}.attention");
        t.add(r, &format!("{a}.pre_norm.weight"), &[nm * h], 0.3, 0.0);
        t.add(r, &format!("{a}.linear_qkv.weight"), &[nm * (hq + 2 * hkv) * hd, h], sh, 0.0);
        t.add(r, &format!("{a}.linear_g.weight"), &[nm * hq, h], sh, 0.0);
        t.add(
            r,
            &format!("{a}.linear_proj.weight"),
            &[nm * h, hq * hd],
            1.0 / ((hq * hd) as f32).sqrt(),
            0.0,
        );
        t.add(r, &format!("{a}.q_norm.weight"), &[nm * hd], 0.3, 0.0);
        t.add(r, &format!("{a}.k_norm.weight"), &[nm * hd], 0.3, 0.0);
        t.add(r, &format!("{a}.sinks"), &[hq], 1.0, 0.0);
        for s in ["attn", "mlp"] {
            t.add(r, &format!("{p}.mhc_{s}.proj.weight"), &[nm * k, w], 0.1, 0.0);
            t.add(r, &format!("{p}.mhc_{s}.bias"), &[k], 1.0, 0.0);
        }
        let mp = format!("{p}.mlp");
        t.add(
            r,
            &format!("{mp}.pre_norm.weight"),
            &[if nm == 3 || (1..=2).contains(&l) { 3 } else { 1 } * h],
            0.3,
            0.0,
        );
        if l == 1 || l == 2 {
            let ne = mh * ex;
            let dh = split / mh;
            t.add(r, &format!("{mp}.split_linear.weight"), &[split, h], sh, 0.0);
            t.add(
                r,
                &format!("{mp}.merge_linear.weight"),
                &[h, split],
                1.0 / (split as f32).sqrt(),
                0.0,
            );
            t.add(r, &format!("{mp}.shared_gate_up_proj.weight"), &[2 * si, h], sh, 0.0);
            t.add(r, &format!("{mp}.shared_down_proj.weight"), &[h, si], 1.0 / (si as f32).sqrt(), 0.0);
            t.add(r, &format!("{mp}.modality_gate_up_proj.weight"), &[3 * 2 * si, h], sh, 0.0);
            t.add(
                r,
                &format!("{mp}.modality_down_proj.weight"),
                &[3 * h, si],
                1.0 / (si as f32).sqrt(),
                0.0,
            );
            t.add(r, &format!("{mp}.moe_mlp.router.weight"), &[ne, dh], 0.5, 0.0);
            t.add(r, &format!("{mp}.moe_mlp.router.expert_bias"), &[ne], 0.1, 0.0);
            t.add(
                r,
                &format!("{mp}.moe_mlp.W_gate_up"),
                &[ne, 2 * de, dh],
                1.5 / (dh as f32).sqrt(),
                0.0,
            );
            t.add(r, &format!("{mp}.moe_mlp.W_down"), &[ne, dh, de], 1.0 / (de as f32).sqrt(), 0.0);
        } else {
            t.add(r, &format!("{mp}.gate_up_proj.weight"), &[nm * 2 * d.ffn, h], sh, 0.0);
            t.add(
                r,
                &format!("{mp}.down_proj.weight"),
                &[nm * h, d.ffn],
                1.0 / (d.ffn as f32).sqrt(),
                0.0,
            );
        }
    }
    t
}

/// The parity runs' sizes (mirrored in `tools/magi2_tiny_ref.py`).
pub mod sizes {
    /// The preview's latent grid, audio rows, prompt rows and negative prompt rows.
    pub const T: usize = 2;
    pub const H: usize = 2;
    pub const W: usize = 3;
    pub const AUDIO: usize = 5;
    pub const TEXT: usize = 3;
    pub const NULL: usize = 2;
    pub const STEPS: usize = 3;
    pub const SHIFT: f32 = 7.0;
    pub const VIDEO_CFG: f32 = 5.0;
    pub const AUDIO_CFG: f32 = 7.0;
    /// The refiner's grid (after the upscale) and steps.
    pub const RT: usize = 3;
    pub const RH: usize = 4;
    pub const RW: usize = 6;
    pub const R_STEPS: usize = 2;
    pub const R_SHIFT: f32 = 5.0;
    pub const R_CFG: f32 = 2.0;
}

/// The inputs: noise latents of the preview (`video` `[8, T, H, W]`, `audio` `[AUDIO, 6]`), the
/// prompt rows (`text`, `null`), a reference image (`image` `[8, 2, 2]`, its `token` row) and
/// the refiner's starting noise (`rnoise` `[8, RT, RH, RW]`).
pub(crate) fn inputs(seed: u64) -> Tensors {
    use sizes::*;
    let mut t = Tensors::default();
    let r = &mut Rng(seed);
    t.add(r, "video", &[8, T, H, W], 1.5, 0.0);
    t.add(r, "audio", &[AUDIO, 6], 1.5, 0.0);
    t.add(r, "text", &[TEXT, 12], 1.0, 0.0);
    t.add(r, "null", &[NULL, 12], 1.0, 0.0);
    t.add(r, "image", &[8, 2, 2], 1.0, 0.0);
    t.add(r, "token", &[12], 1.0, 0.0);
    t.add(r, "rnoise", &[8, RT, RH, RW], 1.5, 0.0);
    t
}

pub const PREVIEW_SEED: u64 = 11;
pub const REFINER_SEED: u64 = 12;
pub const INPUT_SEED: u64 = 13;

/// Writes `preview/model.safetensors`, `refiner/model.safetensors` and
/// `inputs/model.safetensors`.
pub fn write_fixture(dir: &Path) -> Result<()> {
    preview_tensors(&preview_config(), PREVIEW_SEED).write(&dir.join("preview").join("model.safetensors"))?;
    refiner_tensors(&refiner_config(), REFINER_SEED).write(&dir.join("refiner").join("model.safetensors"))?;
    inputs(INPUT_SEED).write(&dir.join("inputs").join("model.safetensors"))
}

#[cfg(all(test, has_test_data))]
mod tests {
    use super::sizes::*;
    use super::*;
    use crate::magi2::data::{Dims, RefImage};
    use crate::magi2::dit::Dit;
    use crate::magi2::pipeline::{self, Cond};
    use crate::magi2::refiner::Refiner;
    use crate::magi2::sampler::{UniPc, zero_snr_sigmas};
    use crate::model::Quant;
    use crate::safetensors::ModelFiles;

    fn reference() -> Value {
        let s = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/magi2_tiny_ref.json")).unwrap();
        serde_json::from_str(&s).unwrap()
    }

    fn arr(v: &Value) -> Vec<f32> {
        v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
    }

    /// Max abs difference over the reference's max magnitude.
    fn rel(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let m = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        a.iter().zip(b).fold(0f32, |d, (x, y)| d.max((x - y).abs())) / m
    }

    #[test]
    #[ignore = "writes the fixture for tools/magi2_tiny_ref.py into $MAGI2_TINY_DIR"]
    fn write_tiny_fixture() {
        let dir = std::env::var("MAGI2_TINY_DIR").expect("MAGI2_TINY_DIR");
        write_fixture(Path::new(&dir)).unwrap();
    }

    struct Fx {
        dir: std::path::PathBuf,
        preview: ModelFiles,
        refiner: ModelFiles,
        inputs: ModelFiles,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn fixture(name: &str) -> Fx {
        let dir = crate::snapshot::test_dir().join(format!("magi2-{name}"));
        write_fixture(&dir).unwrap();
        Fx {
            preview: ModelFiles::open(&dir.join("preview"), false).unwrap(),
            refiner: ModelFiles::open(&dir.join("refiner"), false).unwrap(),
            inputs: ModelFiles::open(&dir.join("inputs"), false).unwrap(),
            dir,
        }
    }

    fn dims() -> Dims {
        Dims {
            c: 8,
            t: T,
            h: H,
            w: W,
            audio_c: 6,
            text_dim: 12,
            time_channels: 16,
        }
    }

    #[test]
    fn schedules_match_the_reference() {
        let r = reference();
        let s = UniPc::new(100, 7.0);
        let ts: Vec<i64> = r["unipc_100_7"]["timesteps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        assert_eq!(s.timesteps, ts);
        assert!(rel(&s.sigmas, &arr(&r["unipc_100_7"]["sigmas"])) < 1e-6);
        let s = UniPc::new(5, 5.0);
        let ts: Vec<i64> = r["unipc_5_5"]["timesteps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        assert_eq!(s.timesteps, ts);
        let z = zero_snr_sigmas();
        let want = r["zero_snr_220"].as_f64().unwrap() as f32;
        assert!((z[220] - want).abs() < 1e-6, "{} vs {want}", z[220]);
    }

    #[test]
    fn preview_forward_matches_the_reference() {
        let r = reference();
        let fx = fixture("forward");
        let dit = Dit::load(preview_config(), &fx.preview, Quant::Bf16).unwrap();
        let get = |n: &str| fx.inputs.f32(n).unwrap();
        let (video, audio, text, null) = (get("video"), get("audio"), get("text"), get("null"));
        let img = RefImage {
            latent: get("image"),
            h: 2,
            w: 2,
            token: get("token"),
        };
        let d = dims();
        let t0 = UniPc::new(STEPS, SHIFT).timesteps[0] as f32 / 1000.0;
        let imgs = [img];
        let items = [
            crate::magi2::data::Item {
                video: &video,
                audio: &audio,
                text: &text,
                images: &imgs,
                t: t0,
            },
            crate::magi2::data::Item {
                video: &video,
                audio: &audio,
                text: &null,
                images: &imgs,
                t: t0,
            },
        ];
        let p = crate::magi2::data::pack_preview(&items, &d);
        let want_coords = arr(&r["preview"]["coords"]);
        let got_coords: Vec<f32> = p.coords.iter().flatten().copied().collect();
        assert!(rel(&got_coords, &want_coords) < 1e-6, "coordinates");
        let out = dit.forward(&p).unwrap();
        let e = rel(&out, &arr(&r["preview"]["first_out"]));
        eprintln!("magi2 parity: preview forward {e:.2e}");
        assert!(e < 1e-5, "first forward: {e}");
    }

    #[test]
    fn preview_sampling_matches_the_reference() {
        let r = reference();
        let fx = fixture("sampling");
        let dit = Dit::load(preview_config(), &fx.preview, Quant::Bf16).unwrap();
        let get = |n: &str| fx.inputs.f32(n).unwrap();
        let cond = Cond {
            text: get("text"),
            null: get("null"),
            images: vec![RefImage {
                latent: get("image"),
                h: 2,
                w: 2,
                token: get("token"),
            }],
        };
        let mut s = crate::magi2::config::SampleConfig::preview();
        s.steps = STEPS;
        s.shift = SHIFT;
        s.video_cfg = VIDEO_CFG;
        s.audio_cfg = AUDIO_CFG;
        let f = |p: &crate::magi2::dit::Packed| dit.forward(p);
        let (v, a) = pipeline::sample_preview(&f, 8, &cond, &dims(), get("video"), get("audio"), &s, &mut |_, _| {}).unwrap();
        let ev = rel(&v, &arr(&r["preview"]["latent"]));
        let ea = rel(&a, &arr(&r["preview"]["audio"]));
        eprintln!("magi2 parity: preview 3 guided steps: video {ev:.2e}, audio {ea:.2e}");
        assert!(ev < 5e-5 && ea < 5e-5, "video {ev}, audio {ea}");
    }

    #[test]
    fn refiner_matches_the_reference() {
        let r = reference();
        let fx = fixture("refiner");
        let rf = Refiner::load(refiner_config(), &fx.refiner, Quant::Bf16).unwrap();
        let get = |n: &str| fx.inputs.f32(n).unwrap();
        // The upscale of the preview's input latent.
        let up = pipeline::trilinear(&get("video"), 8, [T, H, W], [RT, RH, RW]);
        assert!(rel(&up, &arr(&r["refiner"]["upscaled"])) < 1e-5, "trilinear");
        let d = Dims {
            t: RT,
            h: RH,
            w: RW,
            time_channels: 0,
            ..dims()
        };
        let x = get("rnoise");
        let p = crate::magi2::data::pack_refiner(&x, &[], &get("text"), &d);
        let out = rf.forward(&p, [RT, RH, RW]).unwrap();
        let e = rel(&out, &arr(&r["refiner"]["first_out"]));
        eprintln!("magi2 parity: refiner forward {e:.2e}");
        assert!(e < 1e-5, "refiner forward: {e}");
        // Two guided steps from the noise.
        let mut s = crate::magi2::config::SampleConfig::preview();
        s.refiner_steps = R_STEPS;
        s.refiner_shift = R_SHIFT;
        s.refiner_video_cfg = R_CFG;
        s.refiner_noise_value = 0;
        let f = |p: &crate::magi2::dit::Packed| rf.forward(p, [RT, RH, RW]);
        // `refine` upscales from (t + 1) / 2 frames: start from the noise as an already-upscaled
        // latent of the same size by giving it the target grid.
        let mut sch = UniPc::new(R_STEPS, R_SHIFT);
        let mut lat = x.clone();
        for _ in 0..R_STEPS {
            let c = f(&crate::magi2::data::pack_refiner(&lat, &[], &get("text"), &d)).unwrap();
            let u = f(&crate::magi2::data::pack_refiner(&lat, &[], &get("null"), &d)).unwrap();
            let nv = RT * RH * RW;
            let c = crate::magi2::data::latent_of(&c[..nv * 8], 8, 8, nv);
            let u = crate::magi2::data::latent_of(&u[..nv * 8], 8, 8, nv);
            lat = sch.step(&crate::magi2::sampler::cfg(&c, &u, R_CFG), &lat);
        }
        let e = rel(&lat, &arr(&r["refiner"]["latent"]));
        eprintln!("magi2 parity: refiner 2 guided steps {e:.2e}");
        assert!(e < 5e-5, "refiner steps: {e}");
        let _ = s;
    }

    #[test]
    fn full_layout_folds_to_the_preview() {
        let c = preview_config();
        let dir = crate::snapshot::test_dir().join("magi2-full-fold");
        let pt = preview_tensors(&c, PREVIEW_SEED);
        pt.write(&dir.join("preview").join("model.safetensors")).unwrap();
        full_layout_of(&c, &pt).write(&dir.join("full").join("model.safetensors")).unwrap();
        inputs(INPUT_SEED).write(&dir.join("inputs").join("model.safetensors")).unwrap();
        let (pf, ff, inp) = (
            ModelFiles::open(&dir.join("preview"), false).unwrap(),
            ModelFiles::open(&dir.join("full"), false).unwrap(),
            ModelFiles::open(&dir.join("inputs"), false).unwrap(),
        );
        let fc = DitConfig::from_files(&ff, DitConfig::magi2()).unwrap();
        assert_eq!(fc.mhc, MhcLayout::Fused);
        assert_eq!((fc.layers, fc.hidden, fc.q_heads, fc.kv_heads, fc.streams), (4, 64, 4, 2, 4));
        assert_eq!((fc.moe.heads, fc.moe.experts, fc.moe.expert_inter, fc.moe.split), (2, 4, 16, 64));
        assert_eq!((fc.mm_layers.clone(), fc.moe.layers.clone(), fc.ffn), (vec![0, 3], vec![1, 2], 128));
        let mut fc = fc;
        fc.moe.top_k = c.moe.top_k;
        fc.moe.route_scale = c.moe.route_scale;
        fc.time_channels = c.time_channels;
        let a = Dit::load(c, &pf, Quant::Bf16).unwrap();
        let b = Dit::load(fc, &ff, Quant::Bf16).unwrap();
        let get = |n: &str| inp.f32(n).unwrap();
        let (video, audio, text) = (get("video"), get("audio"), get("text"));
        let items = [crate::magi2::data::Item {
            video: &video,
            audio: &audio,
            text: &text,
            images: &[],
            t: 0.5,
        }];
        let p = crate::magi2::data::pack_preview(&items, &dims());
        let (ya, yb) = (a.forward(&p).unwrap(), b.forward(&p).unwrap());
        let e = rel(&yb, &ya);
        eprintln!("magi2 full layout vs preview: {e:.2e}");
        assert!(e < 1e-4, "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn full_layout_with_its_own_proportions_loads_and_runs() {
        let dir = crate::snapshot::test_dir().join("magi2-full-wide");
        full_tensors(21).write(&dir.join("model.safetensors")).unwrap();
        let f = ModelFiles::open(&dir, false).unwrap();
        let mut c = DitConfig::from_files(&f, DitConfig::magi2()).unwrap();
        assert_eq!((c.q_heads, c.kv_heads, c.head_dim, c.hidden), (8, 2, 16, 64));
        assert_eq!(
            (c.moe.split, c.moe.heads, c.moe.experts, c.moe.expert_inter, c.moe.shared_inter),
            (128, 2, 4, 16, 16)
        );
        assert_eq!(c.sink_tokens, 1);
        c.moe.top_k = 2;
        c.time_channels = 16;
        let dit = Dit::load(c, &f, Quant::Bf16).unwrap();
        let mut r = Rng(5);
        let video: Vec<f32> = (0..8 * T * H * W).map(|_| r.next()).collect();
        let audio: Vec<f32> = (0..AUDIO * 6).map(|_| r.next()).collect();
        let text: Vec<f32> = (0..TEXT * 12).map(|_| r.next()).collect();
        let items = [crate::magi2::data::Item {
            video: &video,
            audio: &audio,
            text: &text,
            images: &[],
            t: 0.3,
        }];
        let p = crate::magi2::data::pack_preview(&items, &dims());
        let y = dit.forward(&p).unwrap();
        assert!(y.iter().all(|v| v.is_finite()) && y.iter().any(|v| *v != 0.0));
        assert_eq!(y, dit.forward(&p).unwrap(), "deterministic");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
