//! Convert one group at a time. Keep all the parts of a group together in
//! the same shard and write an ordinary Hugging Face weight index.
use super::{BYTES_PER_THREAD, SafeTensors, Shapes, THREADS_PER_BLOCK, config, sources, visit, words};
use crate::dfloat11::encode_parallel;
use crate::safetensors::{as_bytes, dtype_size};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const AUX: &[&str] = &[
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "generation_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "LICENSE",
    "LICENSE.txt",
    "NOTICE",
];

struct Tensor {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    data: Vec<u8>,
}

struct Output<'a> {
    dir: &'a Path,
    created: Vec<PathBuf>,
    finished: bool,
    shard: usize,
    weight_map: BTreeMap<String, String>,
    total: u64,
    pending: Vec<Tensor>,
    bytes: usize,
}

impl Drop for Output<'_> {
    fn drop(&mut self) {
        // Clean up after errors without removing pre-existing files or any
        // other writes in the directory. finish() marks a successful conversion.
        if !self.finished {
            for p in &self.created {
                let _ = fs::remove_file(p);
            }
            let _ = fs::remove_dir(self.dir);
        }
    }
}

impl<'a> Output<'a> {
    fn new(dir: &'a Path) -> Result<Self> {
        fs::create_dir(dir).with_context(|| format!("create {} (output must be a new directory)", dir.display()))?;
        Ok(Self {
            dir,
            created: vec![],
            finished: false,
            shard: 0,
            weight_map: BTreeMap::new(),
            total: 0,
            pending: vec![],
            bytes: 0,
        })
    }

    fn file(&mut self, name: &str) -> Result<File> {
        let p = self.dir.join(name);
        let f = File::create_new(&p)?;
        self.created.push(p);
        Ok(f)
    }

    fn append(&mut self, group: impl IntoIterator<Item = Tensor>) -> Result<()> {
        for t in group {
            self.bytes = self.bytes.checked_add(t.data.len()).context("oversized shard")?;
            self.pending.push(t);
        }
        if self.bytes >= 256 << 20 {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        self.shard += 1;
        let file = format!("model-weights-{:05}.safetensors", self.shard);
        let mut f = BufWriter::new(self.file(&file)?);
        // Keep multibyte tensors aligned even after variable-sized byte streams.
        self.pending.sort_by_key(|t| std::cmp::Reverse(dtype_size(&t.dtype).unwrap_or(1)));
        let mut h = json!({"__metadata__":{"format":"pt"}});
        let mut offset = 0;
        for t in &self.pending {
            let end = offset + t.data.len();
            ensure!(
                self.weight_map.insert(t.name.clone(), file.clone()).is_none(),
                "duplicate output tensor {}",
                t.name
            );
            h[&t.name] = json!({"dtype":t.dtype,"shape":t.shape,"data_offsets":[offset,end]});
            offset = end;
        }
        let mut header = serde_json::to_vec(&h)?;
        header.resize((header.len() + 8).next_multiple_of(16) - 8, b' ');
        f.write_all(&(header.len() as u64).to_le_bytes())?;
        f.write_all(&header)?;
        for t in self.pending.drain(..) {
            f.write_all(&t.data)?;
        }
        f.flush()?;
        self.total += self.bytes as u64;
        self.bytes = 0;
        Ok(())
    }

    fn copy(&mut self, s: &SafeTensors, name: &str) -> Result<()> {
        let i = s.info(name).unwrap();
        self.append([Tensor {
            name: name.into(),
            dtype: i.dtype.clone(),
            shape: i.shape.clone(),
            data: s.bytes(name)?.to_vec(),
        }])
    }

    fn finish(mut self, source: &Path, cfg: Value) -> Result<()> {
        self.flush()?;
        let idx = json!({"metadata":{"total_size":self.total},"weight_map":self.weight_map});
        serde_json::to_writer(self.file("model.safetensors.index.json")?, &idx)?;
        for name in AUX {
            let src = source.join(name);
            if src.is_file() {
                std::io::copy(&mut File::open(&src)?, &mut self.file(name)?)?;
            }
        }
        serde_json::to_writer_pretty(self.file("config.json")?, &cfg)?;
        self.finished = true;
        Ok(())
    }
}

/// Compress BF16 matrices when it saves space. Non-BF16 tensors, small
/// vectors and incompressible matrices retain their original bytes.
pub fn pack(input: &Path, output: &Path) -> Result<usize> {
    let mut cfg = config(input)?;
    ensure!(cfg!(target_endian = "little"), "DFloat11 requires a little-endian host");
    ensure!(cfg.get("dfloat11_config").is_none(), "model already has a dfloat11_config");
    let files = sources(input, false)?;
    let mut shapes = Shapes::new();
    let mut seen = HashSet::new();
    let mut out = Output::new(output)?;
    for file in files {
        let s = SafeTensors::open(&file, false)?;
        ensure!(s.metadata("format") != Some("mlx"), "expected a native BF16 checkpoint");
        let mut names: Vec<_> = s.names().collect();
        names.sort();
        for name in names {
            // Compression replaces the original name with six part names.
            // A raw copy in another shard would evade output-name checks.
            ensure!(seen.insert(name.clone()), "duplicate input tensor {name}");
            ensure!(
                !name.rsplit_once('.').is_some_and(|(_, k)| super::PARTS.contains(&k)),
                "reserved DFloat11 name {name}"
            );
            let t = s.info(name).unwrap();
            let bytes = s.bytes(name)?;
            if t.dtype == "BF16" && t.shape.len() >= 2 && bytes.len() >= 4096 && u32::try_from(bytes.len() / 2).is_ok() {
                let v = encode_parallel(&words::<u16>(bytes), crate::pool::get())?;
                if v.encoded_bytes() < bytes.len() {
                    shapes.insert(name.clone(), t.shape.clone());
                    let part = |key: &str, data: Vec<u8>| Tensor {
                        name: format!("{name}.{key}"),
                        dtype: "U8".into(),
                        shape: if key == "luts" {
                            vec![data.len() / 256, 256]
                        } else {
                            vec![data.len()]
                        },
                        data,
                    };
                    out.append([
                        part("luts", v.luts),
                        part("encoded_exponent", v.encoded_exponent),
                        part("sign_mantissa", v.sign_mantissa),
                        part("output_positions", as_bytes(&v.output_positions).to_vec()),
                        part("gaps", v.gaps),
                        Tensor {
                            name: format!("{name}.split_positions"),
                            dtype: "I64".into(),
                            shape: vec![0],
                            data: vec![],
                        },
                    ])?;
                    continue;
                }
            }
            out.copy(&s, name)?;
        }
    }
    ensure!(!shapes.is_empty(), "no compressible BF16 matrices found");
    cfg["dfloat11_config"] = json!({"version":"oxinfer-1","bytes_per_thread":BYTES_PER_THREAD,
        "threads_per_block":[THREADS_PER_BLOCK],"oxinfer_shapes":shapes});
    out.finish(input, cfg)?;
    Ok(shapes.len())
}

/// Restore regular safetensors to a new directory. Returns the group count.
pub fn unpack(input: &Path, output: &Path) -> Result<usize> {
    let mut cfg = config(input)?;
    let mut out = Output::new(output)?;
    let n = visit(input, &cfg, true, |s| {
        let mut names: Vec<_> = s.names().collect();
        names.sort();
        for name in names {
            out.copy(&s, name)?;
        }
        Ok(())
    })?;
    cfg.as_object_mut().unwrap().remove("dfloat11_config");
    out.finish(input, cfg)?;
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::{ModelFiles, dfloat::verify};
    use crate::testdir::TestDir;

    fn tensor(name: &str, dtype: &str, shape: &[usize], data: &[u8]) -> Tensor {
        Tensor {
            name: name.into(),
            dtype: dtype.into(),
            shape: shape.to_vec(),
            data: data.to_vec(),
        }
    }

    #[test]
    fn lossless_mixed_shards_can_be_opened_directly_or_unpacked() -> Result<()> {
        let root = TestDir::new("dfloat11-roundtrip");
        let input = root.path().join("input");
        let packed = root.path().join("packed");
        let restored = root.path().join("restored");
        let mut out = Output::new(&input)?;
        let mut w: Vec<u16> = (0..16384).map(|n| 0x3b00 | (n % 512)).collect();
        w[..5].copy_from_slice(&[0, 0x8000, 0x7fc1, 0xffff, 1]);
        out.append([tensor("linear.weight", "BF16", &[16, 16, 64], as_bytes(&w))])?;
        out.flush()?;
        out.append([
            tensor("norm", "BF16", &[5], as_bytes(&w[..5])),
            tensor("float", "F32", &[1], &[0, 1, 2, 3]),
        ])?;
        let cfg = json!({"custom":"preserved"});
        out.finish(root.path(), cfg.clone())?;
        fs::write(input.join("tokenizer.json"), "{}")?;
        fs::write(input.join("code.py"), "unrelated")?;
        assert_eq!(pack(&input, &packed)?, 1);
        assert!(pack(&input, &packed).is_err());
        assert_eq!(verify(&packed)?, 1);
        assert_eq!(unpack(&packed, &restored)?, 1);
        assert_eq!(config(&restored)?, cfg);
        for dir in [&packed, &restored] {
            let files = ModelFiles::open(dir, false)?;
            assert_eq!(files.names().count(), 3);
            assert_eq!(files.bf16("linear.weight")?, w);
            assert_eq!(files.info("linear.weight").unwrap().shape, [16, 16, 64]);
            assert_eq!(files.bf16("norm")?, &w[..5]);
            assert_eq!(files.bytes("float")?, [0, 1, 2, 3]);
            assert!(dir.join("tokenizer.json").is_file());
            assert!(!dir.join("code.py").exists());
        }
        let mut corrupt = config(&packed)?;
        corrupt["dfloat11_config"]["oxinfer_shapes"]["linear.weight"] = json!([usize::MAX, 2]);
        fs::write(packed.join("config.json"), serde_json::to_vec(&corrupt)?)?;
        assert!(verify(&packed).is_err());
        let bad = root.path().join("bad");
        assert!(unpack(&packed, &bad).is_err());
        assert!(!bad.exists());
        Ok(())
    }

    #[test]
    fn pack_rejects_duplicate_names_across_compressed_and_raw_shards() -> Result<()> {
        let root = TestDir::new("dfloat11-duplicate");
        fs::write(root.path().join("config.json"), "{}")?;
        for (shard, n) in [(1, 2048), (2, 2047)] {
            let dir = root.path().join(shard.to_string());
            let mut out = Output::new(&dir)?;
            out.append([tensor("linear.weight", "BF16", &[1, n], &vec![0; 2 * n])])?;
            out.finish(root.path(), json!({}))?;
            fs::rename(
                dir.join("model-weights-00001.safetensors"),
                root.path().join(format!("model-{shard}-of-2.safetensors")),
            )?;
        }
        let packed = root.path().join("packed");
        let err = pack(root.path(), &packed).unwrap_err();
        assert!(err.to_string().contains("duplicate input tensor linear.weight"));
        assert!(!packed.exists());
        Ok(())
    }

    #[test]
    fn published_groups_use_config_order_and_checked_splits() -> Result<()> {
        let root = TestDir::new("dfloat11-official");
        let cfg = json!({"model_type":"qwen3","hidden_size":8,"num_attention_heads":2,"head_dim":4,
            "num_key_value_heads":1,"num_hidden_layers":1,"intermediate_size":16,
            "dfloat11_config":{"version":"0.2.0","bytes_per_thread":8,"threads_per_block":[512],
                "pattern_dict":{r"model.layers.\d+":["self_attn.k_proj","self_attn.o_proj"]}}});
        for split in [32u64, 31, u64::MAX] {
            let dir = root.path().join(split.to_string());
            let mut out = Output::new(&dir)?;
            let data: Vec<u16> = (0..96).map(|i| i + 0x3e00).collect();
            let v = crate::dfloat11::encode(&data)?;
            let byte_part = |key: &str, b: &[u8]| tensor(&format!("model.layers.0.{key}"), "U8", &[b.len()], b);
            out.append([
                tensor("model.layers.0.luts", "U8", &[v.luts.len() / 256, 256], &v.luts),
                byte_part("gaps", &v.gaps),
                byte_part("encoded_exponent", &v.encoded_exponent),
                byte_part("sign_mantissa", &v.sign_mantissa),
                byte_part("output_positions", as_bytes(&v.output_positions)),
                tensor("model.layers.0.split_positions", "I64", &[1], &split.to_le_bytes()),
                tensor("model.layers.0.norm", "BF16", &[8], as_bytes(&data[..8])),
            ])?;
            out.flush()?;
            out.append([tensor("model.norm", "BF16", &[8], as_bytes(&data[8..16]))])?;
            out.finish(root.path(), cfg.clone())?;
            fs::rename(dir.join("model-weights-00001.safetensors"), dir.join("model_layers_0.safetensors"))?;
            fs::rename(dir.join("model-weights-00002.safetensors"), dir.join("model.safetensors"))?;
            fs::remove_file(dir.join("model.safetensors.index.json"))?;
            if split != 32 {
                assert!(verify(&dir).is_err());
                assert!(ModelFiles::open(&dir, false).is_err());
                continue;
            }
            assert_eq!(verify(&dir)?, 1);
            let files = ModelFiles::open(&dir, true)?;
            assert_eq!(files.bf16("model.layers.0.self_attn.o_proj.weight")?, &data[32..]);
            assert_eq!(files.info("model.layers.0.self_attn.k_proj.weight").unwrap().shape, [4, 8]);
            assert_eq!(files.bf16("model.layers.0.norm")?, &data[..8]);
            assert_eq!(files.bf16("model.norm")?, &data[8..16]);
        }
        Ok(())
    }
}
