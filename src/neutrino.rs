//! Fermion Research's looped Neutrino-2. Its platform-specific weights
//! require the local Fermion runtime.

/// Public model ID, shared by the two platform distributions.
pub const REPO: &str = "FermionResearch/Neutrino-2";
/// The model type in the Hugging Face configuration.
pub const MODEL_TYPE: &str = "neutrino2";
/// Actionable diagnostic before starting a native load or download.
pub const STATUS: &str = "Neutrino-2 uses Fermion .weights. Review the Fermion Community License and run `fermion serve neutrino-2` locally. Set `--fermion-port 8000` in oxinfer (server feature). For native Inkling-2 Mini weights use thinkingmachines/Inkling-2-Mini.";

/// Also recognize pinned Hugging Face revisions during download planning.
pub fn is_repo(id: &str) -> bool {
    id.split('@').next().is_some_and(|name| name.eq_ignore_ascii_case(REPO))
}

/// Identify either platform's standalone file without mapping the weights.
pub fn is_file(path: &std::path::Path) -> bool {
    matches!(
        path.file_name().and_then(|name| name.to_str()),
        Some("neutrino-2-mac.weights" | "neutrino-2-server.weights")
    )
}

#[cfg(all(test, feature = "hf"))]
#[test]
fn identify_before_contacting_the_hub() {
    for id in [REPO, "fermionresearch/neutrino-2@main"] {
        assert_eq!(crate::hf::plan(id, None).err().unwrap().to_string(), STATUS);
        assert_eq!(crate::hf::resolve(id, None).unwrap_err().to_string(), STATUS);
    }
    assert!(!is_repo("FermionResearch/Neutrino-2-Draft"));
}
