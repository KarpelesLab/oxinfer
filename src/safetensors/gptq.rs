//! llm-compressor compressed-tensors pack-quantized W4A16 (Ajax-9B).
//! Eight unsigned codes per little-endian I32, first column in the low
//! nibble. Static GPTQ keeps the columns in their original order.

use super::ModelFiles;
use crate::quant::{Q4Matrix, QBLOCK};
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::path::Path;

fn group_size(q: &Value) -> Result<usize> {
    let groups = q["config_groups"].as_object().context("missing compressed-tensors config_groups")?;
    let empty = |v: &Value| v.is_null() || v.as_object().is_some_and(|m| m.is_empty());
    if q["quant_method"] != "compressed-tensors"
        || q["format"] != "pack-quantized"
        || !empty(&q["transform_config"])
        || !empty(&q["sparsity_config"])
        || !empty(&q["moe_sparsity_config"])
        || !empty(&q["kv_cache_scheme"])
        || groups.is_empty()
    {
        bail!("expected a dense compressed-tensors pack-quantized checkpoint");
    }
    let mut group = None;
    for (name, cfg) in groups {
        let w = &cfg["weights"];
        let size = w["group_size"].as_u64().and_then(|n| usize::try_from(n).ok()).unwrap_or(0);
        if w["type"] != "int"
            || w["num_bits"] != 4
            || w["strategy"] != "group"
            || w["symmetric"] != true
            || !(w["dynamic"].is_null() || w["dynamic"] == false)
            || !(w["actorder"].is_null() || w["actorder"] == "static" || w["actorder"] == false)
            || !(cfg["format"].is_null() || cfg["format"] == "pack-quantized")
            || !cfg["input_activations"].is_null()
            || !cfg["output_activations"].is_null()
            || size == 0
            || !size.is_multiple_of(QBLOCK)
            || group.is_some_and(|g| g != size)
        {
            bail!("compressed-tensors {name}: expected symmetric static W4A16 with a common group size divisible by {QBLOCK}");
        }
        group = Some(size);
    }
    group.context("empty compressed-tensors config_groups")
}

impl ModelFiles {
    /// The compressed-tensors symmetric packed INT4 layout, as used by Ajax GPTQ.
    pub fn is_gptq(&self) -> bool {
        self.gptq_group.is_some()
    }

    pub(super) fn detect_gptq(&mut self, path: &Path) -> Result<()> {
        // Other formats, including Glimmer INT4 and NVFP4, use U8 weight_packed.
        if !self
            .names()
            .any(|n| n.ends_with(".weight_packed") && self.info(n).is_some_and(|t| t.dtype == "I32"))
        {
            return Ok(());
        }
        let dir = if path.extension().is_some_and(|e| e == "safetensors") {
            path.parent().unwrap_or(path)
        } else {
            path
        };
        let bytes = crate::fsx::read(&dir.join("config.json")).context("I32 packed weights require config.json")?;
        let cfg: Value = serde_json::from_slice(&bytes)?;
        self.gptq_group = Some(group_size(&cfg["quantization_config"])?);
        Ok(())
    }

    pub(crate) fn gptq_q4(&self, name: &str, rows: usize, cols: usize) -> Result<Option<Q4Matrix>> {
        let Some(group) = self.gptq_group else { return Ok(None) };
        let packed = format!("{name}_packed");
        let Some(p) = self.info(&packed) else { return Ok(None) };
        let base = name.strip_suffix(".weight").context("expected packed .weight")?;
        if self.has(name)
            || ["weight_zero_point", "weight_g_idx", "g_idx", "weight_offset"]
                .iter()
                .any(|k| self.has(&format!("{base}.{k}")))
        {
            bail!("{packed}: conflicting weight, zero point or column permutation");
        }
        if rows == 0
            || cols == 0
            || !cols.is_multiple_of(group)
            || rows.checked_mul(cols).is_none()
            || p.dtype != "I32"
            || p.shape != [rows, cols / 8]
        {
            bail!("{packed}: invalid packed matrix for [{rows}, {cols}], group size {group}");
        }
        let shape = format!("{name}_shape");
        let t = self.info(&shape).with_context(|| format!("missing {shape}"))?;
        if t.dtype != "I64"
            || t.shape != [2]
            || self.bytes(&shape)? != [(rows as u64).to_le_bytes(), (cols as u64).to_le_bytes()].as_flattened()
        {
            bail!("{shape}: expected I64 dimensions [{rows}, {cols}]");
        }
        let scale = format!("{name}_scale");
        let s = self.info(&scale).with_context(|| format!("missing {scale}"))?;
        if !matches!(s.dtype.as_str(), "BF16" | "F16") || s.shape != [rows, cols / group] {
            bail!("{scale}: expected BF16 or F16 [{rows}, {}]", cols / group);
        }
        for n in [&packed, &scale, &shape] {
            self.note_use(n, true, false);
        }
        crate::quant::from_symmetric_q4(self.bytes(&packed)?, self.bytes(&scale)?, s.dtype == "F16", rows, cols, group)
            .map(Some)
            .map_err(|v| anyhow::anyhow!("{scale}: invalid or unrepresentable Q4 scale {v}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Quant, Table, Weight, load_lin};
    use serde_json::json;

    fn recipe() -> Value {
        json!({
            "quant_method":"compressed-tensors", "format":"pack-quantized",
            "config_groups":{"group_0":{"weights":{
                "type":"int", "num_bits":4, "strategy":"group","group_size":128,
                "symmetric":true, "dynamic":false, "actorder":"static"
            }}}
        })
    }

    #[test]
    fn reject_unsupported_recipes() {
        assert_eq!(group_size(&recipe()).unwrap(), 128);
        for (key, value) in [
            ("group_size", json!(0)),
            ("group_size", json!(48)),
            ("actorder", json!("group")),
            ("symmetric", json!(false)),
            ("dynamic", json!(true)),
            ("num_bits", json!(8)),
            ("type", json!("float")),
        ] {
            let mut q = recipe();
            q["config_groups"]["group_0"]["weights"][key] = value;
            assert!(group_size(&q).is_err(), "{key}");
        }
        let mut q = recipe();
        q["config_groups"]["group_0"]["input_activations"] = json!({"num_bits":8});
        assert!(group_size(&q).is_err());
    }

    const SCALES: [f32; 4] = [0.25, 0.5, 0.03125, 1.0];
    fn code(i: usize) -> u32 {
        ((i * 13 + i / 23) % 16) as u32
    }

    fn checkpoint(dir: &Path, shape: [i64; 2], extra: Option<&str>) {
        std::fs::create_dir_all(dir).unwrap();
        let mut header = json!({
            "x.weight_packed":{"dtype":"I32","shape":[2,32],"data_offsets":[0,256]},
            "x.weight_scale":{"dtype":"BF16","shape":[2,2],"data_offsets":[256,264]},
            "x.weight_shape":{"dtype":"I64","shape":[2],"data_offsets":[264,280]},
            "head.weight":{"dtype":"BF16","shape":[1,256],"data_offsets":[280,792]}
        });
        if let Some(key) = extra {
            header[key] = json!({"dtype":"I32","shape":[1],"data_offsets":[792,796]});
        }
        let mut h = serde_json::to_vec(&header).unwrap();
        h.resize(h.len().next_multiple_of(8), b' ');
        let mut data = (h.len() as u64).to_le_bytes().to_vec();
        data.extend(h);
        for word in 0..64 {
            let w = (0..8).fold(0u32, |w, k| w | (code(8 * word + k) << (4 * k)));
            data.extend(w.to_le_bytes());
        }
        for v in SCALES {
            data.extend(half::bf16::from_f32(v).to_bits().to_le_bytes());
        }
        data.extend(shape.map(i64::to_le_bytes).concat());
        data.extend(0x3f99_u16.to_le_bytes().repeat(256));
        if extra.is_some() {
            data.extend(0i32.to_le_bytes());
        }
        std::fs::write(dir.join("model.safetensors"), data).unwrap();
        std::fs::write(dir.join("config.json"), json!({"quantization_config":recipe()}).to_string()).unwrap();
    }

    #[test]
    fn packed_codes_preserve_scales_and_uncompressed_layers() {
        let dir = crate::testdir::path("gptq-mixed");
        checkpoint(&dir, [2, 256], None);
        {
            let files = ModelFiles::open(&dir, false).unwrap();
            assert_eq!(Quant::stored(&files), Some(Quant::Q4));
            let lin = load_lin(&files, "x.weight", 2, 256, Quant::Bf16).unwrap();
            let Weight::Q4(m) = &lin.w else { panic!("expected Q4") };
            assert!(m.offsets.is_none());
            let mut y = [0.; 512];
            crate::quant::dequantize_rows_q4(m, 0, 2, &mut y);
            for (i, &v) in y.iter().enumerate() {
                assert_eq!(v, (code(i) as f32 - 8.) * SCALES[i / 128], "at {i}");
            }
            let head = load_lin(&files, "head.weight", 1, 256, Quant::Q4).unwrap();
            let Weight::Bf16(w, _) = &head.w else { panic!("expected BF16") };
            assert_eq!(&w[..], &[0x3f99; 256]);
            let table = Table::load(&files, "head.weight", 1, 256, Quant::Q4).unwrap();
            assert!(matches!(table, Table::Bf16(_)));
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn checked_scale_conversion() {
        use crate::quant::from_symmetric_q4;
        let make = |bits: u16, half| from_symmetric_q4(&[0x88; 64], &bits.to_le_bytes(), half, 1, 128, 128);
        for v in [0.0, 0.015625, 1., 128.] {
            let f = half::f16::from_f32(v).to_bits();
            let b = half::bf16::from_f32(v).to_bits();
            assert_eq!(&make(f, true).unwrap().scales[..], &[f; 4]);
            assert_eq!(&make(b, false).unwrap().scales[..], &[f; 4]);
        }
        for v in [f32::NAN, f32::INFINITY, -1., 1e-30, 1e30] {
            assert!(make(half::bf16::from_f32(v).to_bits(), false).is_err());
        }
        assert!(make(half::f16::INFINITY.to_bits(), true).is_err());
    }

    #[test]
    fn reject_mismatched_logical_shape_or_extra_indices() {
        let dir = crate::testdir::path("gptq-invalid");
        for (shape, extra) in [
            ([2, 255], None),
            ([2, 256], Some("x.weight_g_idx")),
            ([2, 256], Some("x.weight_zero_point")),
        ] {
            checkpoint(&dir, shape, extra);
            let files = ModelFiles::open_file(&dir.join("model.safetensors"), false).unwrap();
            assert!(load_lin(&files, "x.weight", 2, 256, Quant::Q4).is_err());
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
