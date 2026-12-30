//! A reusable, mapped copy of the mixed-precision Qwen4 MLX release.
//! Keep the large lookup tables packed. For matrices save the layouts
//! produced by the ordinary loader, one projection or expert bank at a time.

use super::{ModelFiles, Planned, Q4Matrix, Source, as_bytes, words};
use anyhow::{Context, Result, bail};
use std::io::Write;
use std::path::{Path, PathBuf};

pub(super) enum Part {
    Dense(String),
    Fused(String, Field),
    Down(String),
}

#[derive(Clone, Copy)]
pub(super) enum Field {
    Codes,
    Scales,
    Offsets,
}

fn table(name: &str) -> bool {
    name.contains(".ngram_embedding.shard_") || name.starts_with("model.language_model.embed_tokens.")
}

impl ModelFiles {
    pub(crate) fn write_qwen4_mlx(&self, dir: &Path, metadata: &[(&str, &str)]) -> Result<Vec<(PathBuf, u64)>> {
        if self.metadata("oxinfer_qwen4_mlx").is_some() {
            bail!("--save-quantized: this checkpoint already contains mapped Qwen4 experts");
        }
        let mut names: Vec<_> = self.names().collect();
        names.sort_unstable();
        let mut weights = Vec::new();
        let mut tables = Vec::new();
        for name in names {
            let t = self.info(name).unwrap();
            if table(name) {
                let mut copy = Planned::copy(name, t)?;
                if let Some(q) = t.mlx {
                    // TensorInfo describes logical values, the original U32
                    // table is indexed by words on disk.
                    copy.dtype = "U32";
                    let cols = copy.shape.last_mut().unwrap();
                    *cols = cols.checked_mul(q.bits).context("MLX table width")? / 32;
                }
                tables.push(copy);
                continue;
            }
            if name.ends_with(".scales") || name.ends_with(".biases") {
                let base = name.rsplit_once('.').unwrap().0;
                if self.mlx(base).is_some() || self.mlx(&format!("{base}.weight")).is_some() {
                    continue;
                }
            }
            let Some(q) = t.mlx else {
                weights.push(Planned::copy(name, t)?);
                continue;
            };
            let base = name.strip_suffix(".weight").unwrap_or(name);
            for suffix in ["scales", "biases"] {
                if !self
                    .info(&format!("{base}.{suffix}"))
                    .is_some_and(|s| matches!(s.dtype.as_str(), "BF16" | "F16"))
                {
                    bail!("{name}: expected MLX BF16 or F16 {suffix}");
                }
            }
            match (t.shape.as_slice(), q.bits) {
                ([rows, cols], 8) => {
                    weights.push(Planned {
                        name: name.clone(),
                        dtype: "BF16",
                        shape: t.shape.clone(),
                        bytes: rows.checked_mul(*cols).and_then(|n| n.checked_mul(2)).context("MLX matrix size")?,
                        src: Source::Mlx(Part::Dense(name.clone())),
                    });
                }
                ([ne, rows, cols], 5) if name.ends_with(".experts.down_proj") && q.group.is_multiple_of(32) => {
                    let blocks = *cols / 32;
                    weights.push(Planned {
                        name: format!("{name}.q5_1"),
                        dtype: "U8",
                        shape: vec![*ne, *rows, blocks, 24],
                        bytes: ne
                            .checked_mul(*rows)
                            .and_then(|n| n.checked_mul(blocks))
                            .and_then(|n| n.checked_mul(24))
                            .context("MLX Q5_1 size")?,
                        src: Source::Mlx(Part::Down(name.clone())),
                    });
                }
                ([ne, rows, cols], 4)
                    if q.group.is_multiple_of(32) && (name.ends_with(".experts.gate_proj") || name.ends_with(".experts.up_proj")) =>
                {
                    let (prefix, side) = name.rsplit_once('.').unwrap();
                    let other = if side == "gate_proj" { "up_proj" } else { "gate_proj" };
                    if !self
                        .info(&format!("{prefix}.{other}"))
                        .is_some_and(|i| i.shape == t.shape && i.mlx.is_some_and(|m| m.group == q.group && m.bits == 4))
                    {
                        bail!("{name}: missing or incompatible {other}");
                    }
                    if side == "up_proj" {
                        continue;
                    }
                    let n = rows.checked_mul(*cols).and_then(|n| n.checked_mul(2)).context("MLX expert size")?;
                    for (suffix, field, dtype, size, per) in [
                        ("q4", Field::Codes, "U8", 1, n / 2),
                        ("q4s", Field::Scales, "F16", 2, n / 32),
                        ("q4o", Field::Offsets, "BF16", 2, n / q.group),
                    ] {
                        weights.push(Planned {
                            name: format!("{prefix}.gate_up_proj.{suffix}"),
                            dtype,
                            shape: vec![*ne, per],
                            bytes: ne.checked_mul(per).and_then(|n| n.checked_mul(size)).context("MLX bank size")?,
                            src: Source::Mlx(Part::Fused(prefix.to_string(), field)),
                        });
                    }
                }
                _ => bail!("{name}: unsupported Qwen4 MLX layout, {} bits, shape {:?}", q.bits, t.shape),
            }
        }
        self.write_shards(dir, weights, tables, metadata)
    }
}

#[derive(Default)]
pub(super) struct Writer {
    fused: Option<(String, Vec<Q4Matrix>)>,
    dense: Vec<u16>,
}

impl Writer {
    fn finished(files: &ModelFiles, name: &str) {
        let base = name.strip_suffix(".weight").unwrap_or(name);
        files.finish_input(name);
        for suffix in ["scales", "biases"] {
            files.finish_input(&format!("{base}.{suffix}"));
        }
    }

    pub(super) fn write(&mut self, files: &ModelFiles, part: &Part, f: &mut impl Write) -> Result<()> {
        match part {
            Part::Dense(name) => {
                let t = files.info(name).unwrap();
                let q = t.mlx.unwrap();
                let group = q.group;
                let base = name.strip_suffix(".weight").unwrap_or(name);
                let w = files.bytes(name)?;
                let scales = words::<u16>(files.bytes(&format!("{base}.scales"))?);
                let biases = words::<u16>(files.bytes(&format!("{base}.biases"))?);
                // Bound scratch even for a 500M-value output projection.
                // Stripes finish at a group boundary so they can use the
                // regular parallel loader without retaining the BF16 copy.
                let stride = (4 * 1024 * 1024 / group).max(1) * group;
                if self.dense.len() < w.len().min(stride) {
                    self.dense.resize(w.len().min(stride), 0);
                }
                for (i, codes) in w.chunks(stride).enumerate() {
                    let first = i * stride / group;
                    let last = first + codes.len() / group;
                    let dst = &mut self.dense[..codes.len()];
                    super::mlx8_bf16(codes, &scales[first..last], &biases[first..last], group, q.half, dst);
                    f.write_all(as_bytes(dst))?;
                }
                Self::finished(files, name);
            }
            Part::Down(name) => {
                let [ne, rows, cols] = files.info(name).unwrap().shape[..] else {
                    unreachable!()
                };
                for m in files.mlx_q5_experts(name, ne, rows, cols)?.context("MLX down projection")? {
                    f.write_all(&m.data)?;
                }
                Self::finished(files, name);
            }
            Part::Fused(prefix, field) => {
                if self.fused.as_ref().is_none_or(|(p, _)| p != prefix) {
                    let gate = format!("{prefix}.gate_proj");
                    let up = format!("{prefix}.up_proj");
                    let [ne, rows, cols] = files.info(&gate).unwrap().shape[..] else {
                        unreachable!()
                    };
                    let bank = files
                        .mlx_q4_experts_fused(&gate, &up, ne, rows, cols)?
                        .context("MLX gate/up projection")?;
                    self.fused = Some((prefix.clone(), bank));
                    Self::finished(files, &gate);
                    Self::finished(files, &up);
                }
                for m in &self.fused.as_ref().unwrap().1 {
                    f.write_all(match field {
                        Field::Codes => &m.q,
                        Field::Scales => as_bytes(&m.scales),
                        Field::Offsets => as_bytes(&m.offsets.as_ref().unwrap().v),
                    })?;
                }
                if matches!(field, Field::Offsets) {
                    self.fused = None;
                }
            }
        }
        Ok(())
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::model::{Quant, Table, Weight, load_lin_experts};
    use serde_json::json;
    use std::fs;

    // Vary the dtype independently for the scale and bias. Even the two
    // parts of one fused projection can use different storage.
    fn affine(i: usize, group: usize, bias: bool, mixed: bool) -> (&'static str, u16) {
        let value = (i + group) as f32 * 0.02 + if bias { -3. } else { 7. };
        if mixed && (i % 3 == 2 || i % 3 == usize::from(bias)) {
            ("F16", half::f16::from_f32(value).to_bits())
        } else {
            ("BF16", half::bf16::from_f32(value).to_bits())
        }
    }

    fn fixture(dir: &Path, mixed: bool) {
        fs::create_dir_all(dir).unwrap();
        let mut header = json!({"__metadata__":{"format":"mlx"}});
        let mut data = Vec::new();
        let mut add = |name: &str, dtype: &str, shape: &[usize], bytes: &[u8]| {
            let start = data.len();
            data.extend_from_slice(bytes);
            header[name] = json!({"shape":shape,"dtype":dtype,"data_offsets":[start,data.len()]});
        };
        let mut cfg = json!({"model_type":"qwen4_moe","quantization":{"bits":4,"group_size":64}});
        add(
            "language_model.model.hyper_connection_mixer.hc_norm.weight",
            "BF16",
            &[2],
            &[1, 2, 3, 4],
        );
        add("vision_tower.layers.2.norm.weight", "BF16", &[2], &[5, 6, 7, 8]);
        add(
            "language_model.model.layers.1.ple.ple_embedding.layer_multipliers",
            "I64",
            &[1],
            &23i64.to_le_bytes(),
        );
        for (i, (module, bits, group, expert)) in [
            ("model.embed_tokens", 8, 64, false),
            ("model.layers.1.ple.ple_embedding.ngram_embedding.shards.0", 4, 32, false),
            ("lm_head", 8, 64, false),
            ("model.layers.1.mlp.switch_mlp.gate_proj", 4, 64, true),
            ("model.layers.1.mlp.switch_mlp.up_proj", 4, 64, true),
            ("model.layers.1.mlp.switch_mlp.down_proj", 5, 64, true),
            ("mtp.layers.0.mlp.switch_mlp.down_proj", 5, 64, true),
        ]
        .into_iter()
        .enumerate()
        {
            cfg["quantization"][module] = json!({"bits":bits,"group_size":group});
            let base = if module.starts_with("mtp.") {
                module.to_string()
            } else {
                format!("language_model.{module}")
            };
            let shape = |n| if expert { vec![2, 3, n] } else { vec![6, n] };
            let w: Vec<_> = (0..6 * 128 * bits / 8).map(|j| (j * 73 + i * 11) as u8).collect();
            add(&format!("{base}.weight"), "U32", &shape(128 * bits / 32), &w);
            for (k, bias) in [("scales", false), ("biases", true)] {
                let v: Vec<_> = (0..6 * 128 / group)
                    .flat_map(|j| affine(i, j, bias, mixed).1.to_le_bytes())
                    .collect();
                add(&format!("{base}.{k}"), affine(i, 0, bias, mixed).0, &shape(128 / group), &v);
            }
        }
        let mut h = serde_json::to_vec(&header).unwrap();
        h.resize(h.len().next_multiple_of(8), b' ');
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend(h);
        out.extend(data);
        fs::write(dir.join("model.safetensors"), out).unwrap();
        fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    }

    #[test]
    fn mlx_save_preserves_experts_tables_vision_and_mtp() {
        check_save(false);
        check_save(true);
    }

    fn check_save(mixed: bool) {
        let dir = crate::testdir::path(if mixed { "mlx-save-mixed" } else { "mlx-save" });
        fixture(&dir, mixed);
        let parameter = |i, group, bias| {
            let (dtype, bits) = affine(i, group, bias, mixed);
            if dtype == "F16" {
                half::f16::from_bits(bits).to_f32()
            } else {
                half::bf16::from_bits(bits).to_f32()
            }
        };
        let value = |i: usize, col: usize| {
            let (per, group) = if i == 1 { (2, 32) } else { (1, 64) };
            let byte = (col / per * 73 + i * 11) as u8;
            let code = if per == 2 { (byte >> (4 * (col % 2))) & 15 } else { byte };
            parameter(i, col / group, false) * code as f32 + parameter(i, col / group, true)
        };
        let check_q4 = |m: &Q4Matrix, i, g, offset| {
            let sc = parameter(i, g, false);
            let b = parameter(i, g, true);
            let o = m.offsets.as_ref().unwrap();
            assert_eq!(m.scales[offset * o.group / 32], half::f16::from_f32(sc).to_bits());
            assert_eq!(o.v[offset], half::bf16::from_f32(b + 8. * sc).to_bits());
        };
        let dest = dir.join("mapped");
        let src = ModelFiles::open(&dir, false).unwrap();
        crate::engine::save_quantized(&dir, &dest, &src, Quant::Q4).unwrap();
        let mut saved = ModelFiles::open(&dest, false).unwrap();
        assert!(matches!(Quant::stored(&saved), Some(Quant::Bf16)));
        assert!(saved.write_qwen4_mlx(&dest, &[]).is_err());
        let head = "lm_head.weight";
        assert_eq!(src.bf16(head).unwrap(), saved.bf16(head).unwrap());
        for (j, &bits) in saved.bf16(head).unwrap().iter().enumerate() {
            assert_eq!(bits, half::bf16::from_f32(value(2, j)).to_bits());
        }
        for name in [
            "model.visual.layers.2.norm.weight",
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
        ] {
            assert_eq!(src.bytes(name).unwrap(), saved.bytes(name).unwrap());
        }
        for (i, name) in [
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        ]
        .into_iter()
        .enumerate()
        {
            let mut y = [[0.; 128]; 2];
            for (dst, files) in y.iter_mut().zip([&src, &saved]) {
                let t = Table::load(files, name, 6, 128, Quant::Bf16).unwrap();
                assert!(matches!(t, Table::Mlx { .. }));
                t.row(4, dst);
            }
            assert_eq!(y[0], y[1]);
            for (j, &x) in y[0].iter().enumerate() {
                assert_eq!(x, value(i, 4 * 128 + j));
            }
            if i == 1 {
                let m = src.mlx_q4(name, 6, 128).unwrap().unwrap();
                check_q4(&m, i, 3, 3);
            }
        }
        for prefix in ["model.language_model.layers.1.mlp.experts", "mtp.layers.0.mlp.experts"] {
            let name = format!("{prefix}.down_proj");
            let a = load_lin_experts(&src, &name, 2, 3, 128, Quant::Q4).unwrap();
            let b = load_lin_experts(&saved, &name, 2, 3, 128, Quant::Bf16).unwrap();
            assert_eq!(b.len(), 2);
            for (p, q) in a.iter().zip(&b) {
                let (Weight::Gguf(p), Weight::Gguf(q)) = (&p.w, &q.w) else {
                    panic!("expected Q5_1")
                };
                assert_eq!(p.data[..], q.data[..]);
            }
        }
        let prefix = "model.language_model.layers.1.mlp.experts";
        let gate = format!("{prefix}.gate_up_proj");
        let orig = src
            .mlx_q4_experts_fused(&format!("{prefix}.gate_proj"), &format!("{prefix}.up_proj"), 2, 3, 128)
            .unwrap()
            .unwrap();
        for (side, i, offset) in [("gate", 3, 0), ("up", 4, 6)] {
            let banks = src.mlx_q4_experts(&format!("{prefix}.{side}_proj"), 2, 3, 128).unwrap().unwrap();
            check_q4(&banks[1], i, 8, 2);
            check_q4(&orig[1], i, 8, offset + 2);
        }
        let mapped = load_lin_experts(&saved, &gate, 2, 6, 128, Quant::Bf16).unwrap();
        assert_eq!(mapped.len(), 2);
        for (a, b) in orig.iter().zip(&mapped) {
            let Weight::Q4(b) = &b.w else { panic!("expected Q4") };
            assert_eq!(a.q[..], b.q[..]);
            assert_eq!(a.scales[..], b.scales[..]);
            let (a, b) = (a.offsets.as_ref().unwrap(), b.offsets.as_ref().unwrap());
            assert_eq!(a.group, b.group);
            assert_eq!(a.v[..], b.v[..]);
        }
        drop(mapped);
        let offset = format!("{gate}.q4o");
        let id = saved.index[&offset];
        for shape in [vec![2, 0], vec![1, 24], vec![2, 5], vec![2, 12, 1]] {
            saved.shards[id].tensors.get_mut(&offset).unwrap().shape = shape;
            assert!(load_lin_experts(&saved, &gate, 2, 6, 128, Quant::Bf16).is_err());
        }
        saved.index.remove(&offset);
        assert!(load_lin_experts(&saved, &gate, 2, 6, 128, Quant::Bf16).is_err());
        let down = format!("{prefix}.down_proj");
        assert!(load_lin_experts(&saved, &down, 2, 1, 128, Quant::Bf16).is_err());
        drop((src, saved));
        fs::remove_dir_all(dir).ok();
    }
}
