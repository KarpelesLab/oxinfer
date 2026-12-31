//! Recognize the public GroovaMusic Producer checkpoint. Its upstream runtime runs only
//! through the local research CLI. A server must never launch Python from a model directory.
use std::path::Path;

pub const REPO: &str = "inclusionAI/GroovaMusic";
pub const STATUS: &str = "GroovaMusic Producer is for noncommercial academic research with a separately installed CUDA runtime. Use `oxinfer music --help` locally. Its license prohibits production deployment and generation services for others. See docs/groovamusic.md.";
pub const FILES: &[&str] = &[
    "config.json",
    "groova/config.json",
    "groova/tokenizer.json",
    "groova/tokenizer_config.json",
    "groova/model.safetensors",
    "msvae/bigvgan_v2_48khz_25hz_base_vae64.json",
    "msvae/model.safetensors",
];

pub fn is_repo(spec: &str) -> bool {
    spec.split('@').next().is_some_and(|id| id.eq_ignore_ascii_case(REPO))
}

pub fn is_checkpoint(dir: &Path) -> bool {
    dir.join("groova/config.json").is_file() && dir.join("msvae/bigvgan_v2_48khz_25hz_base_vae64.json").is_file()
}

pub fn complete(dir: &Path) -> bool {
    FILES
        .iter()
        .all(|path| dir.join(path).metadata().is_ok_and(|m| m.is_file() && m.len() > 0))
}

#[cfg(all(test, feature = "hf"))]
#[test]
fn release_is_local_cli_only() {
    for id in [REPO, "InclusionAI/GroovaMusic@main"] {
        assert_eq!(crate::hf::plan(id, None).err().unwrap().to_string(), STATUS);
        assert_eq!(crate::hf::resolve(id, None).unwrap_err().to_string(), STATUS);
    }
    assert!(!is_repo("inclusionAI/GroovaMusic-XL"));
}

#[cfg(all(test, feature = "server"))]
#[test]
fn groova_cannot_register_a_generation_service() {
    assert!(
        crate::server::ModelSpec::new(REPO)
            .err()
            .unwrap()
            .to_string()
            .contains("oxinfer music")
    );
}
