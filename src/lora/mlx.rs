//! MLX-LM and MLX-VLM adapters (`LoRALinear`, `LoRAEmbedding`, `LoRASwitchLinear`).
//! A dense layer computes `scale * (x @ lora_a) @ lora_b`. Transpose its factors into
//! the same representation as PEFT so row permutations, merging and runtime switches
//! use the existing paths. The switch layer already stores one PEFT pair per expert.

use super::{EmbedPair, LoraAdapter, Pair, SafeTensors, canonical, is_embedding, tensor_f32};
use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeSet;
use std::path::Path;

pub(super) const WEIGHTS: &str = "adapters.safetensors";

fn transpose(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0; src.len()];
    for (i, row) in src.chunks_exact(cols).enumerate() {
        for (j, &v) in row.iter().enumerate() {
            dst[j * rows + i] = v;
        }
    }
    dst
}

pub(super) fn load(dir: &Path, cfg: &serde_json::Value) -> Result<LoraAdapter> {
    #[derive(serde::Deserialize)]
    struct Parameters {
        rank: usize,
        scale: f32,
        #[serde(default)]
        keys: Vec<String>,
    }

    let kind = cfg.get("fine_tune_type").and_then(|v| v.as_str()).unwrap_or("lora");
    ensure!(kind == "lora", "{}: unsupported MLX fine_tune_type {kind}", dir.display());
    let Parameters { rank, scale, keys } = serde_json::from_value(cfg["lora_parameters"].clone())
        .with_context(|| format!("{}: invalid MLX lora_parameters", dir.display()))?;
    // MLX passes scale directly to the layer, even if an older top-level alpha is present.
    let alpha = scale * rank as f32;
    ensure!(rank > 0 && alpha.is_finite(), "{}: invalid MLX rank or scale", dir.display());
    let mut ad = LoraAdapter::empty(dir, "mlx", rank, alpha, scale);
    ad.target_modules = keys;
    let path = dir.join(WEIGHTS);
    let st = SafeTensors::open(&path, false)?;
    let mut names = BTreeSet::new();
    for name in st.names() {
        let module = name
            .strip_suffix(".lora_a")
            .or_else(|| name.strip_suffix(".lora_b"))
            .with_context(|| format!("{}: unsupported MLX adapter tensor {name}", path.display()))?;
        names.insert(module);
    }
    ensure!(!names.is_empty(), "{}: no MLX LoRA modules", path.display());
    for name in names {
        let (a, ash) = tensor_f32(&st, &format!("{name}.lora_a"))?;
        let (b, bsh) = tensor_f32(&st, &format!("{name}.lora_b"))?;
        let mut insert = |key: String, pair: Pair| -> Result<()> {
            let pair = pair.pruned();
            ad.bytes += (pair.a.len() + pair.b.len()) * 4;
            ensure!(
                ad.modules.insert(key.clone(), pair).is_none(),
                "{}: module {key} appears twice",
                path.display()
            );
            Ok(())
        };
        match (ash.as_slice(), bsh.as_slice()) {
            (&[n_in, ra], &[rb, n_out]) if ra == rank && rb == rank && n_in > 0 && n_out > 0 => {
                let b = transpose(&b, rank, n_out);
                if is_embedding(name) {
                    ensure!(ad.embed.is_none(), "{}: two embedding updates", path.display());
                    ad.bytes += (a.len() + b.len()) * 4;
                    ad.embed = Some(EmbedPair {
                        a,
                        b,
                        r: rank,
                        vocab: n_in,
                        hidden: n_out,
                    });
                } else {
                    let key = canonical(name).with_context(|| format!("{}: unsupported MLX module {name}", path.display()))?;
                    insert(
                        key,
                        Pair {
                            a: transpose(&a, n_in, rank),
                            b,
                            r: rank,
                            n_in,
                            n_out,
                        },
                    )?;
                }
            }
            (&[ne, ra, n_in], &[nb, n_out, rb]) if ne == nb && ne > 0 && ra == rank && rb == rank && n_in > 0 && n_out > 0 => {
                let key = canonical(name).with_context(|| format!("{}: unsupported MLX module {name}", path.display()))?;
                let (prefix, projection) = key
                    .split_once(".switch_mlp.")
                    .or_else(|| key.split_once(".experts.switch_glu."))
                    .or_else(|| key.split_once(".experts."))
                    .with_context(|| format!("{}: unsupported MLX expert stack {name}", path.display()))?;
                for (e, (a, b)) in a.chunks_exact(rank * n_in).zip(b.chunks_exact(n_out * rank)).enumerate() {
                    insert(
                        format!("{prefix}.experts.{e}.{projection}"),
                        Pair {
                            a: a.to_vec(),
                            b: b.to_vec(),
                            r: rank,
                            n_in,
                            n_out,
                        },
                    )?;
                }
            }
            _ => bail!("{name}: MLX lora_a {ash:?} and lora_b {bsh:?} do not form a rank-{rank} pair"),
        }
    }
    Ok(ad)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cellgemma::tiny::write_safetensors;
    use crate::lora::{is_adapter_dir, is_peft_dir};
    use crate::testdir::TestDir;

    fn config(dir: &Path, kind: &str, rank: usize) -> Result<()> {
        std::fs::write(
            dir.join("adapter_config.json"),
            serde_json::json!({
                "fine_tune_type": kind,
                "lora_parameters": { "rank": rank, "scale": 2.0, "dropout": 0.0 },
                "alpha": 2.0,
            })
            .to_string(),
        )?;
        Ok(())
    }

    #[test]
    fn mlx_linear_and_embedding_use_right_products_and_direct_scale() -> Result<()> {
        let dir = TestDir::new("mlx-linear-adapter");
        config(&dir, "lora", 2)?;
        let key = "layers.0.linear_attn.in_proj_qkv";
        let path = dir.join(WEIGHTS);
        let mut tensors = Vec::new();
        for name in [key, "embed_tokens"] {
            let prefix = format!("language_model.model.{name}");
            tensors.push((format!("{prefix}.lora_a"), vec![3, 2], vec![1., 2., 3., 4., 5., 6.]));
            tensors.push((format!("{prefix}.lora_b"), vec![2, 3], vec![1., 2., 3., -1., 0., 2.]));
        }
        write_safetensors(&path, &tensors)?;
        assert!(is_adapter_dir(&dir) && !is_peft_dir(&dir));
        for p in [&*dir, path.as_path()] {
            let mut ad = LoraAdapter::open(p, &dir)?;
            assert_eq!((ad.format, ad.rank, ad.scale, ad.alpha, ad.bytes()), ("mlx", 2, 2., 4., 96));
            let d = ad.take(key, 3, 3, None, None)?.unwrap();
            let e = ad.take_embed(3, 3)?.unwrap();
            assert_eq!(ad.finish()?, 2);
            let mut y = [1., 2., 3.];
            let x = [1., 0., -1.];
            d.apply(&x, 1, &mut y);
            assert_eq!(y, [1., 2., 3.]);
            ad.set_strength(0.25);
            d.apply(&x, 1, &mut y);
            assert_eq!(y, [1., -2., -7.]);
            ad.set_strength(0.5);
            let mut row = [0.; 3];
            e.add_row(1, &mut row);
            assert_eq!(row, [-1., 6., 17.]);
        }
        Ok(())
    }

    #[test]
    fn mlx_switch_linear_keeps_expert_order_and_orientation() -> Result<()> {
        let dir = TestDir::new("mlx-switch-adapter");
        config(&dir, "lora", 2)?;
        let name = "model.layers.2.mlp.switch_mlp.gate_proj";
        write_safetensors(
            &dir.join(WEIGHTS),
            &[
                (format!("{name}.lora_a"), vec![2, 2, 2], vec![1., 0., 0., 1., 1., 2., 0., 1.]),
                (format!("{name}.lora_b"), vec![2, 2, 2], vec![1., 0., 0., 1., 1., 2., 3., 4.]),
            ],
        )?;
        let mut ad = LoraAdapter::load(&dir)?;
        ad.set_strength(0.5);
        for (i, expected) in [[1., -1.], [-3., -7.]].iter().enumerate() {
            let d = ad.take(&format!("layers.2.mlp.experts.{i}.gate_proj"), 2, 2, None, None)?.unwrap();
            let mut y = [0.; 2];
            d.apply(&[1., -1.], 1, &mut y);
            assert_eq!(&y, expected);
        }
        assert_eq!(ad.finish()?, 2);
        Ok(())
    }

    #[test]
    fn mlx_incomplete_and_unsupported_pairs_fail_at_load() -> Result<()> {
        let dir = TestDir::new("mlx-bad-adapter");
        let path = dir.join(WEIGHTS);
        let tensors = [
            ("lm_head.lora_a".to_owned(), vec![3, 1], vec![1., 2., 3.]),
            ("lm_head.lora_b".to_owned(), vec![1, 2], vec![4., 5.]),
        ];
        let error = || LoraAdapter::load(&dir).err().expect("invalid adapter").to_string();
        config(&dir, "lora", 2)?;
        write_safetensors(&path, &tensors[..1])?;
        assert!(error().contains("lm_head.lora_b"));
        write_safetensors(&path, &tensors)?;
        assert!(error().contains("rank-2"));
        config(&dir, "dora", 1)?;
        assert!(error().contains("dora"));
        config(&dir, "lora", 0)?;
        assert!(error().contains("rank"));
        Ok(())
    }
}
