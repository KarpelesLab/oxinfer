//! SkyCUA packages a Qwen vision-language backbone with a separate GUI action policy.
//! Only the upstream local service consumes both parts of the checkpoint.

use std::path::Path;

pub const REPO: &str = "Accio-Lab/SkyCUA-27B";
pub const MODEL_TYPE: &str = "skycua";

/// A generic model download or chat load would miss the policy.
pub const STATUS: &str = "SkyCUA-27B needs its full bundle and the local SkyCUA CUDA runtime. Download with `hf download Accio-Lab/SkyCUA-27B --local-dir MODEL`, run `skycua-serve --model MODEL --backend vllm` and set --skycua-port 8000 in oxinfer (server feature). For Qwen chat alone use MODEL/backbone. See docs/skycua.md.";

/// Recognize pinned revisions during download planning.
pub fn is_repo(spec: &str) -> bool {
    spec.split('@').next().is_some_and(|id| id.eq_ignore_ascii_case(REPO))
}

/// Recognize the bundle and its policy, leaving the standalone backbone to Qwen.
pub fn is_checkpoint(path: &Path) -> bool {
    fn bundle(dir: &Path) -> bool {
        crate::fsx::read(&dir.join("config.json"))
            .ok()
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
            .is_some_and(|config| config["model_type"] == MODEL_TYPE)
    }
    let dir = if path.ends_with("policy/model.safetensors") {
        path.parent().unwrap_or(path)
    } else {
        path
    };
    bundle(dir) || (dir.ends_with("policy") && dir.parent().is_some_and(bundle))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "hf")]
    #[test]
    fn identify_before_contacting_the_hub() {
        for id in [REPO, "accio-lab/skycua-27b@main"] {
            assert_eq!(crate::hf::plan(id, None).err().unwrap().to_string(), STATUS);
            assert_eq!(crate::hf::resolve(id, None).unwrap_err().to_string(), STATUS);
        }
        assert!(!is_repo("Accio-Lab/SkyCUA-27B-GGUF"));
        assert!(!is_repo("Qwen/Qwen3.8-27B"));
    }

    #[test]
    fn distinguish_policy_from_backbone() {
        let dir = crate::testdir::path("skycua-bundle");
        let backbone = dir.join("backbone");
        let policy = dir.join("policy");
        std::fs::create_dir_all(&backbone).unwrap();
        std::fs::create_dir_all(&policy).unwrap();
        std::fs::write(backbone.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
        assert!(!is_checkpoint(&policy));
        std::fs::write(dir.join("config.json"), r#"{"model_type":"skycua","format_version":1}"#).unwrap();
        assert!(is_checkpoint(&dir));
        assert!(is_checkpoint(&policy));
        assert!(is_checkpoint(&policy.join("model.safetensors")));
        assert!(!is_checkpoint(&backbone));
        assert_eq!(crate::config::model_type(&backbone).unwrap(), "qwen3_5");
    }
}
