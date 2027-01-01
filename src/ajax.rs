//! Ajax-9B distributes its Qwen3.5 backbone and the learned agent adapter
//! separately. Use the same runtime LoRA path as an explicit adapter, so
//! snapshots, device checks, accounting and user-selected merges see it.
use crate::lora::LoraSpec;
use anyhow::{Result, ensure};
use std::path::Path;

pub(crate) const BASE: &str = "pewdsiepie/Ajax-9B";
pub(crate) const MLX4: &str = "pewdsiepie/Ajax-9B-MLX-4bit";
pub(crate) const MLX8: &str = "pewdsiepie/Ajax-9B-MLX-8bit";
pub(crate) const GPTQ: &str = "pewdsiepie/Ajax-9B-GPTQ-Int4";
pub(crate) const GGUF_ADAPTER: &str = "ajax-adapter-f32.gguf";

/// Peak model memory and bytes read per token (decimal GB) when the
/// Metal loader keeps 8-bit projections packed. Includes the adapter.
/// A named device is an advisor estimate, None checks the active backend.
pub(crate) fn packed_cost(repo: &str, metal: Option<&str>) -> Option<(f64, f64)> {
    let sizes = if repo.eq_ignore_ascii_case(MLX4) {
        (10.85, 6.56)
    } else if repo.eq_ignore_ascii_case(MLX8) {
        (13.0, 8.78)
    } else {
        return None;
    };
    crate::qwen::metal_mlx8_enabled(metal).then_some(sizes)
}

pub(crate) fn gguf_quant(name: &str) -> Option<&'static str> {
    ["Q4_K_M", "Q8_0"].into_iter().find(|q| {
        name.strip_prefix("ajax-base-")
            .and_then(|s| s.strip_suffix(".gguf"))
            .is_some_and(|v| v.eq_ignore_ascii_case(q))
    })
}

/// The four safetensors bundles. Select only files used by the native
/// model, never the optional Odysseus router or the upstream server.
pub(crate) fn tensors(repo: &str) -> Option<&'static [&'static str]> {
    let repo = repo.split('@').next()?;
    if repo.eq_ignore_ascii_case(BASE) {
        Some(&[
            "model.safetensors",
            "mtp.safetensors",
            "ajax-adapter/adapter_config.json",
            "ajax-adapter/adapter_model.safetensors",
        ])
    } else if repo.eq_ignore_ascii_case(MLX4) {
        Some(&[
            "model.safetensors",
            "mtp.safetensors",
            "ajax-adapter/adapter_config.json",
            "ajax-adapter/adapters.safetensors",
        ])
    } else if repo.eq_ignore_ascii_case(MLX8) {
        Some(&[
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "mtp.safetensors",
            "ajax-adapter/adapter_config.json",
            "ajax-adapter/adapters.safetensors",
        ])
    } else if repo.eq_ignore_ascii_case(GPTQ) {
        Some(&[
            "model.safetensors.index.json",
            "model_backbone.safetensors",
            "model_mtp.safetensors",
            "ajax-adapter/adapter_config.json",
            "ajax-adapter/adapter_model.safetensors",
        ])
    } else {
        None
    }
}

pub(crate) fn present(path: &Path) -> bool {
    path.metadata().is_ok_and(|m| m.is_file() && m.len() > 0)
}

pub(crate) fn ready(repo: &str, dir: &Path) -> Option<bool> {
    let weights = tensors(repo)?;
    Some(
        ["config.json", "tokenizer.json"]
            .iter()
            .chain(weights)
            .all(|f| present(&dir.join(f))),
    )
}

fn named_folder(dir: &Path) -> bool {
    let Some(name) = dir.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let short = name.split('@').next().unwrap_or(name);
    [BASE, MLX4, MLX8, GPTQ]
        .iter()
        .any(|repo| short.eq_ignore_ascii_case(repo.split_once('/').unwrap().1) || short.eq_ignore_ascii_case(&repo.replace('/', "--")))
}

/// A renamed local checkout is identifiable by its adapter folder. Also
/// recognize the official folder names when a download is incomplete.
pub(crate) fn tensor_bundle(dir: &Path) -> bool {
    dir.is_dir()
        && (named_folder(dir) || (dir.join("ajax-adapter").is_dir() && crate::config::model_type(dir).is_ok_and(|m| m == "qwen3_5")))
}

/// Add the packaged adapter exactly once, ahead of additional user adapters.
/// An explicit selection of the packaged file keeps its order and strength.
#[doc(hidden)]
pub fn include_adapter(base: &Path, specs: &mut Vec<LoraSpec>) -> Result<()> {
    let name = base.file_name().and_then(|s| s.to_str()).unwrap_or("");
    ensure!(
        !name.eq_ignore_ascii_case(GGUF_ADAPTER),
        "{GGUF_ADAPTER} is the Ajax LoRA. Select pewdsiepie/Ajax-9B-GGUF:Q4_K_M or :Q8_0."
    );
    let adapter = if gguf_quant(name).is_some() {
        let path = base.with_file_name(GGUF_ADAPTER);
        ensure!(present(&path), "Ajax-9B needs {} beside the base GGUF", path.display());
        path
    } else if tensor_bundle(base) {
        let dir = base.join("ajax-adapter");
        ensure!(
            present(&dir.join("adapter_config.json"))
                && (present(&dir.join("adapter_model.safetensors")) || present(&dir.join("adapters.safetensors"))),
            "Ajax-9B needs the complete {} folder from the same release",
            dir.display()
        );
        dir
    } else {
        return Ok(());
    };
    let same = |p: &Path| p == adapter || p.canonicalize().is_ok_and(|a| adapter.canonicalize().is_ok_and(|b| a == b));
    if !specs.iter().any(|s| {
        same(&s.path)
            || ((s.path.ends_with("adapters.safetensors") || s.path.ends_with("adapter_model.safetensors"))
                && s.path.parent().is_some_and(same))
    }) {
        specs.insert(0, LoraSpec::new(adapter, 1.));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Engine, EngineOptions};
    use crate::lora::{PeftModule, write_peft};
    use crate::qwen::tiny;

    #[test]
    fn ajax_engine_attaches_once_and_tracks_strength() -> Result<()> {
        let root = crate::testdir::TestDir::new("ajax-tiny");
        let model = root.join("Ajax-9B");
        tiny::write(&model, false, false)?;
        let mut opts = EngineOptions::default();
        opts.set("device", "cpu")?;
        opts.set("draft", "none")?;
        opts.prompt_cache = None;
        let load = |o: &EngineOptions| Engine::load(model.to_str().unwrap(), o);
        assert!(load(&opts).err().unwrap().to_string().contains("ajax-adapter"));
        let dir = model.join("ajax-adapter");
        let module = PeftModule {
            key: "base_model.model.model.language_model.layers.0.mlp.up_proj".into(),
            a: vec![0.125; tiny::H],
            b: vec![0.25; 512],
        };
        write_peft(&dir, &serde_json::json!({"r":1,"lora_alpha":2,"peft_type":"LORA"}), 1, &[module])?;
        let e = load(&opts)?;
        assert_eq!(e.loras().len(), 1);
        assert_eq!(e.loras()[0].modules, 1);
        assert_eq!(e.loras()[0].strength, 1.);
        opts.loras.push(LoraSpec::new(&dir, 1.));
        let same = load(&opts)?;
        assert_eq!(same.loras().len(), 1);
        assert_eq!(e.prompt_cache_fingerprint(), same.prompt_cache_fingerprint());
        opts.loras[0].path = dir.join("adapter_model.safetensors");
        opts.loras[0].scale = 0.25;
        let explicit = load(&opts)?;
        assert_eq!(explicit.loras().len(), 1);
        assert_eq!(explicit.loras()[0].strength, 0.25);
        assert_ne!(e.prompt_cache_fingerprint(), explicit.prompt_cache_fingerprint());
        Ok(())
    }

    #[test]
    fn ajax_mtp_head_can_be_selected_automatically_or_explicitly() -> Result<()> {
        let root = crate::testdir::TestDir::new("ajax-mtp");
        let model = root.join("Ajax-9B-MLX-8bit");
        std::fs::create_dir_all(&model)?;
        let file = model.join("mtp.safetensors");
        assert!(crate::engine::mtp_sidecar(MLX8, &model, None)?.is_none());
        std::fs::write(&file, b"head")?;
        let auto = crate::engine::mtp_sidecar(MLX8, &model, None)?;
        assert_eq!(auto, Some(crate::engine::resolve_mtp(file.to_str().unwrap(), None)?));
        assert!(crate::engine::mtp_sidecar("other", root.path(), None)?.is_none());
        Ok(())
    }

    #[test]
    fn ajax_file_inventory_requires_the_adapter() -> Result<()> {
        let root = crate::testdir::TestDir::new("ajax-gguf");
        let folder = root.join("pewdsiepie--Ajax-9B-GGUF");
        std::fs::create_dir_all(&folder)?;
        let entry = || crate::model_cache::entry_at(&folder);
        let base = folder.join("ajax-base-Q4_K_M.gguf");
        let mut specs = vec![];
        std::fs::write(&base, b"base")?;
        assert!(include_adapter(&base, &mut specs).is_err());
        assert!(!entry()?.usable);
        let adapter = folder.join(GGUF_ADAPTER);
        let cached = || crate::model_cache::QuantFiles::default().find("pewdsiepie/Ajax-9B-GGUF", "Q4_K_M", Some(root.path()));
        assert_eq!(cached(), None);
        std::fs::write(&adapter, b"")?;
        assert!(include_adapter(&base, &mut specs).is_err());
        assert_eq!(cached(), None);
        std::fs::write(&adapter, b"adapter")?;
        assert_eq!(cached(), Some((base.clone(), 11)));
        std::fs::write(folder.join("mmproj-ajax-f16.gguf"), b"proj")?;
        assert_eq!(crate::gguf::model_in_dir(&folder), Some(base.clone()));
        assert_eq!(entry()?.checkpoints(), [("pewdsiepie/Ajax-9B-GGUF:Q4_K_M".to_owned(), 11)]);
        include_adapter(&base, &mut specs)?;
        include_adapter(&base, &mut specs)?;
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].path, adapter);
        assert!(include_adapter(&adapter, &mut specs).is_err());
        Ok(())
    }
}
