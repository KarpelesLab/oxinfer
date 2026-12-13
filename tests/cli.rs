//! End-to-end CLI option combinations, on temporary local models and offline caches.
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn temp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("oxinfer-cli-{name}-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(root: &Path, args: &[&str], success: bool) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_oxinfer"))
        .current_dir(root)
        .args(["--offline", "--cache-dir", "cache"])
        .args(args)
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&out.stderr).to_string();
    assert_eq!(out.status.success(), success, "{args:?}: {log}");
    log
}

#[test]
fn download_only_resolves_deferred_files() {
    let dir = temp("download");
    let check = |model: &str, success| run(&dir, &["--download-only", "--model", model], success);
    let zonos = oxinfer::zonos::REPO;
    let drama = oxinfer::fish::REPO;
    for model in [zonos, drama, "kromoss-famegrid"] {
        check(model, false);
    }
    #[cfg(feature = "hf")]
    {
        // Stand-ins for cached files. Download-only should never parse the weights.
        let put = |path: &str, content: &str| {
            let path = dir.join("cache").join(path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, content).unwrap();
        };
        put("Zyphra--ZONOS3-Mini/gguf/backbone-ptq.gguf", "backbone");
        assert!(check(zonos, false).contains("zac-keep2.gguf"));
        put("Zyphra--ZONOS3-Mini/gguf/zac-keep2.gguf", "decoder");
        assert!(check(zonos, true).contains("backbone-ptq.gguf"));
        run(&dir, &["--download-only", "--model", zonos, "--snac", "full"], false);
        put("Zyphra--ZONOS3-Mini/gguf/zac.gguf", "full decoder");
        run(&dir, &["--download-only", "--model", zonos, "--snac", "full"], true);

        put("fishaudio--drama-3/config.json", r#"{"model_type":"fish_omni"}"#);
        put("fishaudio--drama-3/tokenizer.json", "{}");
        put("fishaudio--drama-3/model.safetensors", "weights");
        assert!(check(drama, false).contains("codec.pth"));
        put("fishaudio--drama-3/codec.pth", "codec");
        check(drama, true);

        put("lodestones--Kromoss/model_index.json", r#"{"_class_name":"MOSSImagePipeline"}"#);
        put("lodestones--Kromoss/text_encoder/model.safetensors", "text");
        put("lodestones--Kromoss/tokenizer/tokenizer.json", "{}");
        put("lodestones--Kromoss/transformer/diffusion_pytorch_model.safetensors", "transformer");
        put("lodestones--Kromoss/vae/diffusion_pytorch_model.safetensors", "vae");
        check("kromoss", true);
        assert!(check("kromoss-famegrid", false).contains("Lnypuuuu/txt2image"));
        put("Lnypuuuu--txt2image/FameGrid-MOSS-Preview.safetensors", "adapter");
        run(&dir, &["--download-only", "--preset", "kromoss-famegrid"], true);
    }
    fs::remove_dir_all(dir).unwrap();
}
