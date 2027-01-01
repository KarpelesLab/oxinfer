//! End-to-end CLI option combinations, on temporary local models and offline caches.
mod isolate;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn temp(name: &str) -> PathBuf {
    let dir = oxinfer::testdir::path(&format!("cli-{name}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(root: &Path, args: &[&str], success: bool) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_oxinfer"))
        .current_dir(root)
        .env("OXINFER_PROMPT_CACHE", root.join("default-cache"))
        .args(["--offline", "--cache-dir", "cache"])
        .args(args)
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&out.stderr).to_string();
    assert_eq!(out.status.success(), success, "{args:?}: {log}");
    log
}

#[test]
fn gguf_without_a_vision_projector_explains_the_missing_file() {
    use oxinfer::qwen::tiny;
    let dir = temp("missing-mmproj");
    let src = dir.join("src");
    tiny::write_dense_device(&src, false).unwrap();
    tiny::write_qwen3_gguf(&src, &dir.join("model.gguf"), &|_, _| None).unwrap();
    for flag in ["--image", "--video"] {
        let log = run(
            &dir,
            &[
                "--model",
                "model.gguf",
                "--device",
                "cpu",
                "--threads",
                "2",
                "--prompt-cache",
                "none",
                flag,
                "input.png",
                "-p",
                "Describe it.",
            ],
            false,
        );
        assert!(log.contains("no vision tower") && log.contains("--mmproj FILE"), "{log}");
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn atomic_magi2_is_identified_before_any_download() {
    let dir = temp("magi2-w3a8");
    let local = dir.join("renamed");
    fs::create_dir_all(&local).unwrap();
    fs::write(
        local.join("quantization.json"),
        r#"{"source":"sand-ai/MAGI-2","format":"w3a8_int8"}"#,
    )
    .unwrap();
    for spec in [oxinfer::magi2::W3A8_REPO, "atomicchat/magi-2-w3a8/", "renamed"] {
        let log = run(&dir, &["--model", spec, "-p", "snow"], false);
        assert!(log.contains("catalog-only") && log.contains("sand-ai/MAGI-2-preview"), "{log}");
    }
    assert!(!dir.join("cache").join("AtomicChat--MAGI-2-W3A8").exists());
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(feature = "hf")]
#[test]
fn zonos_small_download_only_checks_the_selected_variant_and_shared_files() {
    let dir = temp("zonos-small");
    let files = dir.join("cache/Zyphra--ZONOS3-Small/gguf");
    fs::create_dir_all(&files).unwrap();
    let repo = oxinfer::zonos::small::REPO;
    let q8 = format!("{repo}:Q8_0");
    let check = |model: &str, success| run(&dir, &["--download-only", "--model", model], success);
    for name in ["backbone-q8_0.gguf", "wave-encoder.gguf", "zac.gguf"] {
        fs::write(files.join(name), "stand-in").unwrap();
    }
    assert!(check(&q8, false).contains("refcomp.gguf"));
    fs::write(files.join("refcomp.gguf"), "stand-in").unwrap();
    assert!(check(&q8, true).contains("backbone-q8_0.gguf"));
    check(repo, false);
    fs::write(files.join("backbone-q4_0.gguf"), "stand-in").unwrap();
    assert!(check(repo, true).contains("backbone-q4_0.gguf"));
    assert!(check(&format!("{repo}/gguf/backbone-q8_0.gguf"), true).contains("backbone-q8_0.gguf"));
    assert!(run(&dir, &["--model", repo, "--speak", "Hi", "--voice", "Savannah"], false).contains("no stock voices"));
    fs::remove_dir_all(dir).unwrap();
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

/// A raw prompt of the plain runner (`--prompt-cache none`) starts with the token the
/// engine's completions write first (`--prompt-cache` on): Gemma 3's `<bos>` and Muse
/// Glimmer's `<|begin_of_text|>`, which the plain runner left out until December 2026.
#[test]
fn raw_prompts_start_as_the_engine_does() {
    let dir = temp("raw-start");
    oxinfer::gemma3_tiny::write_mm(
        &dir.join("gemma3"),
        &oxinfer::gemma3_tiny::config_mm(serde_json::json!({})),
        oxinfer::gemma3_tiny::Layout::Hf,
    )
    .unwrap();
    oxinfer::glimmer::tiny::write_engine_model(&dir.join("glimmer")).unwrap();
    for (model, bos) in [("gemma3", "<bos>"), ("glimmer", "<|begin_of_text|>")] {
        let ask = |cache: &str| {
            let args = [
                "--model",
                model,
                "--device",
                "cpu",
                "--threads",
                "2",
                "--show-tokens",
                "--max-tokens",
                "1",
                "--raw",
                "--prompt-cache",
                cache,
                "-p",
                "abc",
            ];
            let log = run(&dir, &args, true);
            let line = |what: &str| {
                log.lines()
                    .find(|l| l.starts_with(what))
                    .unwrap_or_else(|| panic!("{what}: {log}"))
                    .to_string()
            };
            (line("[prompt ids"), line("[output ids"))
        };
        let plain = ask("none");
        assert_eq!(plain, ask("pc"), "{model}");
        let tok = oxinfer::tokenizer::Tokenizer::from_file(dir.join(model).join("tokenizer.json")).unwrap();
        let id = tok.token_to_id(bos).unwrap();
        assert!(plain.0.contains(&format!("[{id}, ")), "{model}: {}", plain.0);
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn persistence_preserves_inputs() {
    let dir = temp("session");
    oxinfer::qwen::tiny::write_dense(&dir.join("tiny"), false).unwrap();
    let ask = |prompt: &str, options: &[&str], success| {
        let mut args = vec![
            "--model",
            "tiny",
            "--device",
            "cpu",
            "--threads",
            "2",
            "--show-tokens",
            "--max-tokens",
            "1",
            "-p",
            prompt,
        ];
        args.extend_from_slice(options);
        run(&dir, &args, success)
    };
    let ids = |log: &str, what: &str| {
        log.lines()
            .find(|line| line.starts_with(what))
            .unwrap_or_else(|| panic!("missing {what} in {log}"))
            .to_string()
    };
    let plain = ask("abc", &["--raw", "--prompt-cache", "none"], true);
    let cached = ask("abc", &["--raw", "--prompt-cache", "pc"], true);
    assert_eq!(ids(&plain, "[prompt ids"), ids(&cached, "[prompt ids"));
    assert_eq!(ids(&plain, "[output ids"), ids(&cached, "[output ids"));
    let long = "abc".repeat(40);
    let default_cache = dir.join("default-cache");
    assert!(!default_cache.exists());
    fs::write(&default_cache, b"unavailable").unwrap();
    let fallback = ask(&long, &["--raw"], true);
    assert!(fallback.contains("prompt cache"), "{fallback}");
    ask(&long, &["--raw", "--prompt-cache", "default-cache"], false);
    fs::remove_file(&default_cache).unwrap();
    let cold = ask(&long, &["--raw"], true);
    let warm = ask(&long, &["--raw"], true);
    assert!(warm.contains("restored from the prompt cache"), "{warm}");
    let divergent = ask(&format!("abc{}", "xyz".repeat(40)), &["--raw"], true);
    assert!(!divergent.contains("restored from the prompt cache"), "{divergent}");
    let disabled = ask(&long, &["--raw", "--prompt-cache", "none"], true);
    assert!(!disabled.contains("prompt cache"), "{disabled}");
    for result in [&cold, &warm, &fallback] {
        assert_eq!(ids(result, "[output ids"), ids(&disabled, "[output ids"));
    }
    let cached_raw = ["--raw", "--prompt-cache", "pc"];
    ask(&long, &cached_raw, true);
    let restored = ask(&long, &cached_raw, true);
    assert!(restored.contains("restored from the prompt cache"), "{restored}");
    let saved = ask("abc", &["--raw", "--save-session", "raw.snap"], true);
    assert_eq!(ids(&plain, "[prompt ids"), ids(&saved, "[prompt ids"));
    let resumed = ask("abc", &["--raw", "--load-session", "raw.snap", "--prompt-cache", "off"], true);
    // A raw continuation adds only the generated token still pending and the prompt.
    assert!(resumed.contains("[prefill 4 tok"), "{resumed}");

    let tools = ask("abc", &["--tools", "--no-system", "--prompt-cache", "none"], true);
    let cached_tools = ask("abc", &["--tools", "--no-system", "--prompt-cache", "pc"], true);
    assert_eq!(ids(&tools, "[prompt ids"), ids(&cached_tools, "[prompt ids"));
    let edit = "0:1,add=50,positions=prompt";
    let edited = ask("abc", &["--raw", "--neuron-edit", edit], true);
    let cached_edit = ask("abc", &["--raw", "--neuron-edit", edit, "--prompt-cache", "pc"], true);
    assert_eq!(ids(&edited, "[output ids"), ids(&cached_edit, "[output ids"));
    assert!(cached_edit.contains("bypassing prompt cache"));

    ask("abc", &["--save-session", "chat.snap"], true);
    for opt in [
        ["--prompt-cache", "pc"],
        ["--save-session", "out.snap"],
        ["--load-session", "chat.snap"],
    ] {
        let log = ask("abc", &[opt[0], opt[1], "--image", "missing.jpg"], false);
        assert!(log.contains("vision tower") || log.contains("media"), "{log}");
    }
    assert!(!dir.join("out.snap").exists());
    for flag in ["--tools", "--chat", "--think"] {
        let log = ask("abc", &["--prompt-cache", "pc", "--raw", flag], false);
        assert!(log.contains("--raw"), "{log}");
    }
    for flag in ["--print-prompt", "--embed", "--stream-trace"] {
        let log = ask("abc", &["--prompt-cache", "pc", flag], false);
        assert!(log.contains(flag), "{log}");
    }
    fs::remove_dir_all(dir).unwrap();
}

/// `--lora` on a DeepSeek V4.1 GGUF file (the tiny model, an adapter in the layout of AtomicChat's
/// "Uncensored" one: `attn_output_b`, `ffn_down_shexp`, every expert of `ffn_down_exps`,
/// `engram_kv`): the adapter is attached and reported, at scale 0 the reply is the base model's,
/// merged (`--lora-merge`) it is the runtime adapter's; an adapter of another architecture is
/// refused.
#[test]
fn deepseek41_gguf_takes_a_lora() {
    use oxinfer::deepseek4::tiny;
    let dir = temp("ds41-gguf-lora");
    tiny::write_chat(&dir.join("ckpt"), true, serde_json::json!({})).unwrap();
    let eos = format!("{{\"eos_token_id\": {}}}", tiny::SPECIAL_BASE + 1);
    fs::write(dir.join("ckpt/generation_config.json"), eos).unwrap();
    fs::create_dir_all(dir.join("gguf")).unwrap();
    let model = dir.join("gguf/Tiny-V41-F32.gguf");
    tiny::write_gguf(&dir.join("ckpt"), &model).unwrap();
    let updates = tiny::write_lora(&model, &dir.join("Tiny-LoRA.gguf"), "deepseek41").unwrap();
    tiny::write_lora(&model, &dir.join("Other-LoRA.gguf"), "deepseek4").unwrap();
    let ask = |options: &[&str], ok: bool| -> String {
        let mut args = vec![
            "--model",
            "gguf/Tiny-V41-F32.gguf",
            "--device",
            "cpu",
            "--threads",
            "2",
            "--show-tokens",
            "--max-tokens",
            "12",
            "--no-system",
            "--prompt-cache",
            "none",
            "-p",
            "What is it?",
        ];
        args.extend_from_slice(options);
        run(&dir, &args, ok)
    };
    let reply = |log: &str| -> String {
        let line = log
            .lines()
            .find(|l| l.starts_with("[output ids"))
            .unwrap_or_else(|| panic!("no output ids in {log}"));
        line.to_string()
    };
    let base = reply(&ask(&[], true));
    let log = ask(&["--lora", "Tiny-LoRA.gguf:2"], true);
    assert!(log.contains("[LoRA ") && log.contains(&format!("{updates} ")), "{log}");
    let adapted = reply(&log);
    assert_ne!(adapted, base, "the adapter changes nothing");
    assert_eq!(reply(&ask(&["--lora", "Tiny-LoRA.gguf:0"], true)), base);
    assert_eq!(reply(&ask(&["--lora", "Tiny-LoRA.gguf:2", "--lora-merge"], true)), adapted);
    let log = ask(&["--lora", "Other-LoRA.gguf"], false);
    assert!(log.contains("deepseek4"), "{log}");
}

/// DeepSeek V4.1 from a GGUF file with its tokenizer and the projector file beside it, with a
/// picture: the prompt is the template's tokens around the picture's span (17 positions of the
/// placeholder for 24 x 16 pixels), a blank line and the text, through the plain decoding loop
/// and through the engine alike, and as from the checkpoint the file was converted from; with
/// `--mmproj none` the picture is refused.
#[test]
fn deepseek41_gguf_with_mmproj_takes_an_image() {
    use oxinfer::deepseek4::tiny;
    let dir = temp("ds41-gguf-image");
    tiny::write_chat_vision(&dir.join("ckpt"), serde_json::json!({})).unwrap();
    // The checkpoint's stop token as the GGUF's header gives it (without one a checkpoint falls
    // back on other models' ids, which are bytes here).
    let eos = format!("{{\"eos_token_id\": {}}}", tiny::SPECIAL_BASE + 1);
    fs::write(dir.join("ckpt/generation_config.json"), eos).unwrap();
    fs::create_dir_all(dir.join("gguf")).unwrap();
    tiny::write_gguf(&dir.join("ckpt"), &dir.join("gguf/Tiny-V41-F32.gguf")).unwrap();
    tiny::write_mmproj(&dir.join("ckpt"), &dir.join("gguf/mmproj-Tiny-V41-F32.gguf")).unwrap();
    // A 24 x 16 BMP (24 bits a pixel, rows of 72 bytes).
    let mut bmp = b"BM".to_vec();
    bmp.extend((54u32 + 72 * 16).to_le_bytes());
    bmp.extend([0; 4]);
    bmp.extend(54u32.to_le_bytes());
    bmp.extend(40u32.to_le_bytes());
    bmp.extend(24i32.to_le_bytes());
    bmp.extend(16i32.to_le_bytes());
    bmp.extend(1u16.to_le_bytes());
    bmp.extend(24u16.to_le_bytes());
    bmp.extend([0; 4]);
    bmp.extend((72u32 * 16).to_le_bytes());
    bmp.extend([0; 16]);
    bmp.extend((0..72 * 16).map(|i| (i * 7 % 251) as u8));
    fs::write(dir.join("pic.bmp"), bmp).unwrap();
    let ask = |model: &str, options: &[&str], ok: bool| -> String {
        let mut args = vec![
            "--model",
            model,
            "--device",
            "cpu",
            "--threads",
            "2",
            "--show-tokens",
            "--max-tokens",
            "4",
            "--no-system",
            "--image",
            "pic.bmp",
            "-p",
            "What is it?",
        ];
        args.extend_from_slice(options);
        run(&dir, &args, ok)
    };
    let prompt_ids = |log: &str| -> Vec<u32> {
        let line = log
            .lines()
            .find(|l| l.starts_with("[prompt ids"))
            .unwrap_or_else(|| panic!("no prompt ids in {log}"));
        let list = &line[line.find(": [").unwrap() + 3..line.rfind("]]").unwrap()];
        list.split(", ").map(|n| n.parse().unwrap()).collect()
    };
    let base = tiny::SPECIAL_BASE;
    let (bos, user, assistant, think_end) = (base, base + 2, base + 3, base + 6);
    let mut want = vec![bos, user];
    want.extend([tiny::IMAGE_TOKEN; 17]);
    want.extend("\n\nWhat is it?".bytes().map(u32::from));
    want.extend([assistant, think_end]);
    let reply = |log: &str| -> String {
        let line = log
            .lines()
            .find(|l| l.starts_with("[output ids"))
            .unwrap_or_else(|| panic!("no output ids in {log}"));
        line.to_string()
    };
    let mut replies = Vec::new();
    for model in ["gguf/Tiny-V41-F32.gguf", "gguf", "ckpt"] {
        for cache in ["none", "pc"] {
            let log = ask(model, &["--prompt-cache", cache], true);
            assert_eq!(prompt_ids(&log), want, "{model}, prompt cache {cache}");
            assert!(log.contains("17 positions"), "{log}");
            replies.push(reply(&log));
        }
    }
    assert!(replies.iter().all(|r| r == &replies[0]), "{replies:?}");
    // Several `-p`: the texts and the picture in the order given, joined by blank lines.
    let mut ordered = vec![bos, user];
    ordered.extend("Look.\n\n".bytes().map(u32::from));
    ordered.extend([tiny::IMAGE_TOKEN; 17]);
    ordered.extend("\n\nWhat is it?".bytes().map(u32::from));
    ordered.extend([assistant, think_end]);
    for model in ["gguf/Tiny-V41-F32.gguf", "ckpt"] {
        for cache in ["none", "pc"] {
            let mut args = vec![
                "--model",
                model,
                "--device",
                "cpu",
                "--threads",
                "2",
                "--show-tokens",
                "--max-tokens",
                "4",
            ];
            args.extend([
                "--no-system",
                "-p",
                "Look.",
                "--image",
                "pic.bmp",
                "-p",
                "What is it?",
                "--prompt-cache",
                cache,
            ]);
            assert_eq!(prompt_ids(&run(&dir, &args, true)), ordered, "{model}, prompt cache {cache}");
        }
    }
    let log = ask("gguf/Tiny-V41-F32.gguf", &["--prompt-cache", "none", "--mmproj", "none"], false);
    assert!(log.contains("mmproj none"), "{log}");
    fs::remove_dir_all(dir).unwrap();
}

/// Muse Glimmer reads an attachment and decodes with a draft in the engine's loop only, which
/// the command line took with the prompt cache alone: `--prompt-cache none` gave "not supported
/// ... without the prompt cache". The cache was never needed for either: with
/// `--prompt-cache none` the run takes the engine's loop without one, and its prompt and reply
/// are the tokens of the run with a cache. A raw prompt (`--raw`), in the plain loop and in the
/// engine's, prints the text of what the model writes (a reply is messages with a header each,
/// and the text after a raw prompt was read as a header that never ended: nothing was printed).
#[test]
fn glimmer_image_and_draft_without_the_prompt_cache() {
    use oxinfer::glimmer::tiny;
    let dir = temp("glimmer-no-cache");
    let config = tiny::tiny_config(tiny::TINY_VOCAB, serde_json::json!({}));
    tiny::write_tiny(&dir.join("ckpt"), &config).unwrap();
    tiny::write_tiny_draft(
        &dir.join("draft"),
        &tiny::tiny_draft_config(tiny::TINY_VOCAB),
        tiny::DraftForm::Bf16,
    )
    .unwrap();
    // A 24 x 16 BMP (24 bits a pixel, rows of 72 bytes).
    let mut bmp = b"BM".to_vec();
    bmp.extend((54u32 + 72 * 16).to_le_bytes());
    bmp.extend([0; 4]);
    bmp.extend(54u32.to_le_bytes());
    bmp.extend(40u32.to_le_bytes());
    bmp.extend(24i32.to_le_bytes());
    bmp.extend(16i32.to_le_bytes());
    bmp.extend(1u16.to_le_bytes());
    bmp.extend(24u16.to_le_bytes());
    bmp.extend([0; 4]);
    bmp.extend((72u32 * 16).to_le_bytes());
    bmp.extend([0; 16]);
    bmp.extend((0..72 * 16).map(|i| (i * 7 % 251) as u8));
    fs::write(dir.join("pic.bmp"), bmp).unwrap();
    let ask = |options: &[&str]| {
        let mut args = vec!["--model", "ckpt", "--max-tokens", "6", "--no-system", "-p", "What is it?"];
        args.extend_from_slice(options);
        let (prompts, (outputs, _), log) = chat_turns_logged(&dir, &args, "");
        assert_eq!((prompts.len(), outputs.len()), (1, 1), "{options:?}: {log}");
        (prompts[0].clone(), outputs[0].clone(), log)
    };
    let plain = ask(&["--prompt-cache", "none"]);
    let patch = tiny::SPECIAL_BASE + tiny::SPECIAL.iter().position(|s| *s == "<|patch|>").unwrap() as u32;
    let mut cases: Vec<&[&str]> = vec![&["--draft", "draft"]];
    if cfg!(feature = "media") {
        cases.push(&["--image", "pic.bmp"]);
        cases.push(&["--image", "pic.bmp", "--draft", "draft"]);
    }
    for case in cases {
        let with = |cache: &str| ask(&[case, &["--prompt-cache", cache]].concat());
        let (cached, uncached) = (with("pc"), with("none"));
        assert_eq!(uncached.0, cached.0, "{case:?}: the prompt");
        assert_eq!(uncached.1, cached.1, "{case:?}: the reply");
        assert!(!uncached.2.contains("prompt cache"), "{case:?}: {}", uncached.2);
        let soft = uncached.0.iter().filter(|&&t| t == patch).count();
        if case.contains(&"--image") {
            assert!(
                soft > 0 && uncached.0.len() == plain.0.len() + soft + 2,
                "{case:?}: {:?}",
                uncached.0
            );
        } else {
            // (The draft changes no token: the reply is the plain loop's.)
            assert_eq!((&uncached.0, &uncached.1), (&plain.0, &plain.1), "{case:?}");
        }
        if case.contains(&"--draft") {
            assert!(uncached.2.contains("speculative Dspark"), "{case:?}: {}", uncached.2);
        }
    }
    assert!(!dir.join("default-cache").exists(), "a run without the cache wrote one");
    // A mode of the plain runner does not go with them, and the message says which.
    let log = run(
        &dir,
        &[
            "--model",
            "ckpt",
            "--draft",
            "draft",
            "--print-prompt",
            "-p",
            "Hi",
            "--prompt-cache",
            "none",
        ],
        false,
    );
    assert!(log.contains("--print-prompt") && !log.contains("without the prompt cache"), "{log}");
    // A raw prompt: the text of the tokens the model writes, in both loops.
    let raw = |prompt: &str, cache: &str| {
        let args = [
            "--model",
            "ckpt",
            "--max-tokens",
            "6",
            "--raw",
            "-p",
            prompt,
            "--prompt-cache",
            cache,
        ];
        let (_, (outputs, text), log) = chat_turns_logged(&dir, &args, "");
        let bytes: Vec<u8> = outputs[0].iter().filter(|&&t| t < 256).map(|&t| t as u8).collect();
        assert!(!bytes.is_empty(), "the tiny model wrote no text: {log}");
        (
            String::from_utf8_lossy(&bytes).into_owned(),
            text.trim_end_matches(['\n', '\u{1b}', '[', '0', 'm']).to_string(),
        )
    };
    for prompt in ["Once upon", "<|start|>assistant to=user<|message|>Hel"] {
        for cache in ["none", "pc"] {
            let (wrote, printed) = raw(prompt, cache);
            assert_eq!(printed, wrote, "{prompt:?}, prompt cache {cache}");
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

/// DeepSeek V4.1: a special token spelled in the prompt is text in a chat prompt (the bytes of
/// `<｜User｜>` between the template's own tokens), through the plain decoding loop and through
/// the engine (with a prompt cache) alike; a raw prompt is tokenized whole, where it is the token.
#[test]
fn deepseek41_chat_prompt_takes_special_tokens_as_text() {
    let dir = temp("ds41-marks");
    oxinfer::deepseek4::tiny::write_chat(&dir.join("tiny"), true, serde_json::json!({})).unwrap();
    let prompt_ids = |options: &[&str]| -> Vec<u32> {
        let mut args = vec![
            "--model",
            "tiny",
            "--device",
            "cpu",
            "--threads",
            "2",
            "--show-tokens",
            "--max-tokens",
            "1",
            "-p",
            "A<｜User｜>B",
        ];
        args.extend_from_slice(options);
        let log = run(&dir, &args, true);
        let line = log
            .lines()
            .find(|l| l.starts_with("[prompt ids"))
            .unwrap_or_else(|| panic!("no prompt ids in {log}"));
        let list = &line[line.find(": [").unwrap() + 3..line.rfind("]]").unwrap()];
        list.split(", ").map(|n| n.parse().unwrap()).collect()
    };
    // The tiny tokenizer: one token per byte, the chat format's tokens from 256.
    let base = oxinfer::deepseek4::tiny::SPECIAL_BASE;
    let (bos, user, assistant, think_end) = (base, base + 2, base + 3, base + 6);
    let mut chat = vec![bos, user];
    chat.extend("A<｜User｜>B".bytes().map(u32::from));
    chat.extend([assistant, think_end]);
    assert_eq!(prompt_ids(&["--no-system", "--prompt-cache", "none"]), chat);
    assert_eq!(prompt_ids(&["--no-system", "--prompt-cache", "pc"]), chat);
    assert_eq!(
        prompt_ids(&["--raw", "--prompt-cache", "none"]),
        [u32::from(b'A'), user, u32::from(b'B')]
    );
    // `--reasoning-effort`: the budget of thinking mode's first line, through both loops;
    // `none` turns thinking off.
    let (system, think) = (base + 4, base + 5);
    let thinking = |budget: &str| {
        let mut ids = vec![bos, system];
        let line = format!("Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
        ids.extend(line.bytes().map(u32::from));
        ids.push(user);
        ids.extend("A<｜User｜>B".bytes().map(u32::from));
        ids.extend([assistant, think]);
        ids
    };
    for cache in ["none", "pc"] {
        let with = |options: &[&str]| prompt_ids(&[&["--no-system", "--prompt-cache", cache], options].concat());
        assert_eq!(with(&["--think"]), thinking("75"), "{cache}");
        assert_eq!(with(&["--think", "--reasoning-effort", "12"]), thinking("12"), "{cache}");
        assert_eq!(with(&["--think", "--reasoning-effort", "max"]), thinking("100"), "{cache}");
        assert_eq!(with(&["--think", "--reasoning-effort", "low"]), thinking("50"), "{cache}");
        assert_eq!(with(&["--think", "--reasoning-effort", "none"]), chat, "{cache}");
        assert_eq!(with(&["--reasoning-effort", "max"]), chat, "{cache}");
    }
    let log = run(&dir, &["--model", "tiny", "-p", "x", "--reasoning-effort", "101"], false);
    assert!(log.contains("--reasoning-effort") && log.contains("1 to 100"), "{log}");
    fs::remove_dir_all(dir).unwrap();
}

/// `--latest-reminder`, `--task` and `--keep-reasoning` on tiny DeepSeek V4 / V4.1 models whose
/// tokenizer has the reminder and task tokens: the reminder after the system prompt, the task's
/// token in place of the generation prompt (`action` after it), through the plain decoding loop
/// and through the engine alike, and in `--print-prompt`; a tokenizer without these tokens is an
/// error.
#[test]
fn deepseek_reminder_and_task_flags() {
    let dir = temp("ds4-tasks");
    oxinfer::deepseek4::tiny::write_chat_tasks(&dir.join("v4"), false, false, serde_json::json!({})).unwrap();
    oxinfer::deepseek4::tiny::write_chat_tasks(&dir.join("v41"), true, false, serde_json::json!({})).unwrap();
    oxinfer::deepseek4::tiny::write_chat(&dir.join("plain"), true, serde_json::json!({})).unwrap();
    let base = oxinfer::deepseek4::tiny::SPECIAL_BASE;
    let (bos, user, assistant, system, think, think_end) = (base, base + 2, base + 3, base + 4, base + 5, base + 6);
    // (After the chat format's 7 tokens and the 9 it marks: the reminder, then the tasks.)
    let (reminder, action, query) = (base + 16, base + 17, base + 18);
    let bytes = |s: &str| s.bytes().map(u32::from).collect::<Vec<u32>>();
    for model in ["v4", "v41"] {
        let prompt_ids = |options: &[&str]| -> Vec<u32> {
            let mut args = vec![
                "--model",
                model,
                "--device",
                "cpu",
                "--threads",
                "2",
                "--show-tokens",
                "--max-tokens",
                "1",
                "--system",
                "Be brief.",
                "-p",
                "Hi",
            ];
            args.extend_from_slice(options);
            let log = run(&dir, &args, true);
            let line = log
                .lines()
                .find(|l| l.starts_with("[prompt ids"))
                .unwrap_or_else(|| panic!("no prompt ids in {log}"));
            let list = &line[line.find(": [").unwrap() + 3..line.rfind("]]").unwrap()];
            list.split(", ").map(|n| n.parse().unwrap()).collect()
        };
        let head = || {
            let mut ids = vec![bos];
            ids.extend((model == "v41").then_some(system));
            ids.extend(bytes("Be brief."));
            ids
        };
        let expect = |note: Option<&str>, tail: &[u32]| {
            let mut ids = head();
            if let Some(note) = note {
                ids.push(reminder);
                ids.extend(bytes(note));
            }
            ids.push(user);
            ids.extend(bytes("Hi"));
            ids.extend_from_slice(tail);
            ids
        };
        for cache in ["none", "pc"] {
            let with = |options: &[&str]| prompt_ids(&[&["--prompt-cache", cache], options].concat());
            assert_eq!(with(&[]), expect(None, &[assistant, think_end]), "{model} {cache}");
            assert_eq!(
                with(&["--latest-reminder", "Saturday"]),
                expect(Some("Saturday"), &[assistant, think_end]),
                "{model} {cache}"
            );
            assert_eq!(with(&["--task", "query"]), expect(None, &[query]), "{model} {cache}");
            assert_eq!(
                with(&["--latest-reminder", "Saturday", "--task", "action"]),
                expect(Some("Saturday"), &[assistant, think_end, action]),
                "{model} {cache}"
            );
            // (`--keep-reasoning` changes nothing of a first turn.)
            assert_eq!(
                with(&["--keep-reasoning"]),
                expect(None, &[assistant, think_end]),
                "{model} {cache}"
            );
        }
        // Thinking mode: `action` after `<think>`, another task in place of it.
        if model == "v4" {
            let with = |options: &[&str]| prompt_ids(&[&["--prompt-cache", "none", "--think"], options].concat());
            assert_eq!(with(&["--task", "action"]), expect(None, &[assistant, think, action]));
            assert_eq!(with(&["--task", "query"]), expect(None, &[query]));
        }
        let out = Command::new(env!("CARGO_BIN_EXE_oxinfer"))
            .current_dir(&dir)
            .args([
                "--offline",
                "--cache-dir",
                "cache",
                "--model",
                model,
                "--system",
                "Be brief.",
                "-p",
                "Hi",
            ])
            .args(["--print-prompt", "--latest-reminder", "Saturday", "--task", "title"])
            .output()
            .unwrap();
        let out = String::from_utf8_lossy(&out.stdout).to_string();
        assert!(
            out.ends_with("Be brief.<｜latest_reminder｜>Saturday<｜User｜>Hi<｜title｜>"),
            "{model}: {out}"
        );
    }
    let log = run(&dir, &["--model", "v41", "-p", "Hi", "--task", "summary"], false);
    assert!(log.contains("--task") && log.contains("read_url"), "{log}");
    // A tokenizer without the tokens.
    for cache in ["none", "pc"] {
        let log = run(
            &dir,
            &[
                "--model",
                "plain",
                "--device",
                "cpu",
                "-p",
                "Hi",
                "--prompt-cache",
                cache,
                "--latest-reminder",
                "Saturday",
            ],
            false,
        );
        assert!(log.contains("latest_reminder"), "{cache}: {log}");
    }
    fs::remove_dir_all(dir).unwrap();
}

/// `--chat` with `lines` on standard input: the ids of each turn's prompt as `--show-tokens`
/// prints them (the engine: the conversation's prompt; the plain decoding loop: the tokens it
/// appends), each reply's ids, and the standard output.
fn chat_turns(root: &Path, args: &[&str], lines: &str) -> (Vec<Vec<u32>>, Vec<Vec<u32>>, String) {
    let (prompts, outputs, _) = chat_turns_logged(root, args, lines);
    (prompts, outputs.0, outputs.1)
}

/// [`chat_turns`] (the prompts; the replies' ids and the standard output), and the log.
#[allow(clippy::type_complexity)]
fn chat_turns_logged(root: &Path, args: &[&str], lines: &str) -> (Vec<Vec<u32>>, (Vec<Vec<u32>>, String), String) {
    use std::io::Write;
    let mut child = Command::new(env!("CARGO_BIN_EXE_oxinfer"))
        .current_dir(root)
        .env("OXINFER_PROMPT_CACHE", root.join("default-cache"))
        .args([
            "--offline",
            "--cache-dir",
            "cache",
            "--device",
            "cpu",
            "--threads",
            "2",
            "--show-tokens",
        ])
        .args(args)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(lines.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    let log = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(out.status.success(), "{args:?}: {log}");
    let ids = |mark: &str| -> Vec<Vec<u32>> {
        log.lines()
            .filter_map(|l| l.find(mark).map(|at| &l[at..]))
            .map(|l| {
                let list = &l[l.find(": [").unwrap() + 3..l.rfind("]]").unwrap()];
                list.split(", ").filter(|n| !n.is_empty()).map(|n| n.parse().unwrap()).collect()
            })
            .collect()
    };
    let (prompts, outputs) = (ids("[prompt ids"), ids("[output ids"));
    (prompts, (outputs, String::from_utf8_lossy(&out.stdout).to_string()), log)
}

/// A family's own decoding loop (`--prompt-cache off`) reads a prompt as the engine's loop (the
/// default) does: the same ids, fed in the same passes (`generate::prompt_cuts`: a session
/// with checkpoints is cut after the head its conversations share and before the last token),
/// so the logits after the prompt are the same bits. They were not: the own loop fed a prompt
/// whole, and a pass's kernels follow from its length (on real weights the CPU rounds the
/// activations of a pass of up to 7 tokens otherwise than a longer one's), so the two greedy
/// texts could part at a near-tie. On the tiny DeepSeek V4 and V4.1, in chat and thinking mode:
/// the ids of the own loop, with and without a draft, are the engine loop's, and the own
/// loop's logits (`--dump-logits`) are those of an engine without a prompt cache, of one that
/// takes no checkpoints, of one that stores the prompt, of one that restores it and of one
/// with a draft.
#[test]
fn deepseek_own_loop_feeds_the_engines_passes() {
    let dir = temp("ds4-passes");
    for (name, v41) in [("v4", false), ("v41", true)] {
        let cfg = oxinfer::deepseek4::tiny::write_chat(&dir.join(name), v41, serde_json::json!({})).unwrap();
        let draft = dir.join(format!("{name}-dspark.gguf"));
        oxinfer::deepseek4::tiny::write_draft(&draft, &cfg, 7, 5).unwrap();
        own_loop_feeds_the_engines_passes(&dir, name, draft.to_str(), &[false, true]);
    }
    fs::remove_dir_all(&dir).unwrap();
}

/// The other families whose sessions keep checkpoints, and whose own loops are therefore cut
/// as the engine cuts ([`deepseek_own_loop_feeds_the_engines_passes`]): the tiny Inkling-2 and
/// the tiny Qwen3.5 (recurrent layers).
#[test]
fn checkpointed_own_loops_feed_the_engines_passes() {
    let dir = temp("ckpt-passes");
    oxinfer::inkling::tiny::write_tiny(&dir.join("inkling"), 3).unwrap();
    oxinfer::qwen::tiny::write(&dir.join("qwen35"), false, false).unwrap();
    for name in ["inkling", "qwen35"] {
        own_loop_feeds_the_engines_passes(&dir, name, None, &[false]);
    }
    fs::remove_dir_all(&dir).unwrap();
}

/// For the model `name` of `dir` (with `draft`, its DSpark draft) and each of `thinks`
/// (`--think`): the prompt's ids are the same in the engine's loop and in the family's own
/// (`--prompt-cache off`), with and without the draft and without a system prompt; and the
/// own loop's logits after the prompt (`--dump-logits`) are, bit for bit, those of the first
/// step of an engine without a prompt cache, of one that takes no checkpoints, of one that
/// stores the prompt, of one that restores it and of one with the draft.
fn own_loop_feeds_the_engines_passes(dir: &Path, name: &str, draft: Option<&str>, thinks: &[bool]) {
    use oxinfer::engine::{Engine, EngineOptions, Flow, Message, SystemPrompt, TokenLogprob};
    let system = "You answer briefly. ".repeat(3);
    let prompt = "Name a famous library, please.";
    for &think in thinks {
        let what = format!("{name} think {think}");
        let args = |sys: &[&str], more: &[&str]| -> Vec<String> {
            let base = ["--model", name, "-p", prompt, "--max-tokens", "1", "--temp", "0"];
            let think = if think { &["--think"][..] } else { &[] };
            [&base[..], sys, think, more].concat().into_iter().map(String::from).collect()
        };
        let sys = ["--system", system.as_str()];
        let ids = |sys: &[&str], more: &[&str]| -> Vec<u32> {
            let a = args(sys, more);
            let (p, ..) = chat_turns_logged(dir, &a.iter().map(String::as_str).collect::<Vec<_>>(), "");
            assert_eq!(p.len(), 1, "{what} {more:?}");
            p[0].clone()
        };
        // The ids: the engine's loop, the own loop, each with a draft, and without a system
        // prompt.
        let fed = ids(&sys, &["--no-draft"]);
        assert_eq!(ids(&sys, &["--no-draft", "--prompt-cache", "off"]), fed, "{what}");
        let bare = ids(&["--no-system"], &["--no-draft"]);
        assert!(bare.len() < fed.len(), "{what}");
        assert_eq!(
            ids(&["--no-system"], &["--no-draft", "--prompt-cache", "off"]),
            bare,
            "{what}: no system prompt"
        );
        if let Some(draft) = draft {
            assert_eq!(ids(&sys, &["--draft", draft, "--prompt-cache", "off"]), fed, "{what}: with a draft");
            assert_eq!(ids(&sys, &["--draft", draft]), fed, "{what}: the engine with a draft");
        }
        // The own loop's logits after the prompt.
        let dump = dir.join(format!("{name}-{think}.logits"));
        let a = args(
            &sys,
            &["--prompt-cache", "off", "--dump-logits", dump.to_str().unwrap(), "--device", "cpu"],
        );
        run(dir, &a.iter().map(String::as_str).collect::<Vec<_>>(), true);
        let own: Vec<f32> = fs::read(&dump)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let vocab = own.len();
        let own = TokenLogprob::of(&own, 0, vocab).top;
        // The engine's first step, as its options have it.
        let cache = dir.join(format!("pc-{name}-{think}"));
        let first = |options: &[(&str, &str)]| -> (Vec<(u32, f32)>, usize) {
            let mut o = EngineOptions::default();
            o.set("device", "cpu").unwrap();
            o.set("prompt_cache", "off").unwrap();
            o.set("draft", "none").unwrap();
            for (k, v) in options {
                o.set(k, v).unwrap();
            }
            let mut e = Engine::load(dir.join(name).to_str().unwrap(), &o).unwrap();
            let c = e.config_mut();
            (c.system, c.think) = (SystemPrompt::Text(system.clone()), think);
            (c.max_tokens, c.logprobs) = (1, Some(vocab));
            let r = e.chat(&[Message::user(prompt)], &mut |_| Flow::Continue).unwrap();
            e.flush_prompt_cache().unwrap();
            assert_eq!(r.stats.cached_tokens + r.stats.prompt_tokens, fed.len(), "{what} {options:?}");
            (r.logprobs[0].top.clone(), r.stats.restored_tokens)
        };
        let bits = |v: &[(u32, f32)]| v.iter().map(|&(t, p)| (t, p.to_bits())).collect::<Vec<_>>();
        let pc = cache.to_str().unwrap();
        let stored = [("prompt_cache", pc), ("prompt_cache_min_tokens", "8")];
        let with_draft = [("draft", draft.unwrap_or("none")), ("lookup", "off")];
        let mut settings = vec![
            (&[][..], false),
            (&[("prompt_checkpoints", "0")], false),
            (&stored, false),
            (&stored, true),
        ];
        if draft.is_some() {
            settings.push((&with_draft, false));
        }
        for (options, restored) in settings {
            let (top, n) = first(options);
            assert_eq!(n > 0, restored, "{what} {options:?}: {n} tokens restored");
            // (Not `assert_eq`: a failure would print two vocabularies.)
            let differ = bits(&top).iter().zip(bits(&own)).filter(|(a, b)| *a != b).count();
            assert!(
                top.len() == own.len() && differ == 0,
                "{what} {options:?}: {differ} of the engine's {} first-step log-probabilities are not the own loop's",
                top.len()
            );
        }
    }
}

/// `--chat` on DeepSeek V4 / V4.1 keeps a past reply's reasoning where their encoder keeps it
/// (tools declared, or `--keep-reasoning`: `<think>reasoning</think>reply`) and drops it where
/// the encoder drops it (thinking mode without tools: `</think>reply`), without a flag. The
/// expected ids are the encoder's form of the conversation, written from the first prompt and
/// the reply the first turn printed. The plain decoding loop (`--prompt-cache none`) renders
/// the conversation again each turn and feeds the same ids, its session cut back to what it
/// shares with them.
#[test]
fn deepseek_chat_keeps_reasoning_as_the_encoder() {
    let dir = temp("ds4-chat-reasoning");
    oxinfer::deepseek4::tiny::write_chat_tasks(&dir.join("v4"), false, false, serde_json::json!({})).unwrap();
    oxinfer::deepseek4::tiny::write_chat_tasks(&dir.join("v41"), true, false, serde_json::json!({})).unwrap();
    let base = oxinfer::deepseek4::tiny::SPECIAL_BASE;
    let (eos, user, assistant, think, think_end) = (base + 1, base + 2, base + 3, base + 5, base + 6);
    let query = base + 18;
    let bytes = |s: &str| s.bytes().map(u32::from).collect::<Vec<u32>>();
    let run_cli = run;
    for model in ["v4", "v41"] {
        let run = |cache: &str, options: &[&str], lines: &str| {
            let args = [
                &["--model", model, "--chat", "--system", "Be brief.", "--max-tokens", "6"][..],
                &["--prompt-cache", cache],
                options,
            ]
            .concat();
            chat_turns(&dir, &args, lines)
        };
        // (With the log.)
        let run_logged = |cache: &str, options: &[&str], lines: &str| {
            let args = [
                &["--model", model, "--chat", "--system", "Be brief.", "--max-tokens", "6"][..],
                &["--prompt-cache", cache],
                options,
            ]
            .concat();
            chat_turns_logged(&dir, &args, lines)
        };
        // The second turn's prompt after the first turn's `first` and its reply.
        let next = |first: &[u32], reply: &[u32], open: u32| [first, reply, &[eos, user], &bytes("Bye"), &[assistant, open]].concat();
        // What a loop printed of a reply, without the styling of the plain loop's reasoning.
        let printed = |shown: &str| shown.replace("\x1b[2m", "").replace("\x1b[0m", "");
        // A first turn whose reply (of a random model) has no token of the chat format among
        // its 6, so that the reply is the text it prints: the message, the prompt's ids and
        // that text. (Each loop finds its own: the engine's also drafts by prompt lookup.)
        let first_turn = |cache: &str, options: &[&str]| {
            ["Hi", "Hello", "Hey", "Yes", "No", "One", "Two", "Six"]
                .into_iter()
                .find_map(|line| {
                    let (p, o, shown) = run(cache, options, &format!("{line}\n"));
                    let text = printed(&shown).strip_suffix('\n').unwrap().to_string();
                    (o[0].iter().all(|&t| t < base) && !text.is_empty()).then(|| (line, p[0].clone(), text))
                })
                .unwrap_or_else(|| panic!("{model} {cache} {options:?}: every reply has a token of the chat format"))
        };
        let common = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
        for (options, kept) in [
            (&["--think", "--tools"][..], true),
            (&["--think"], false),
            (&["--think", "--keep-reasoning"], true),
        ] {
            // The engine's loop, then the plain decoding loop (`--prompt-cache none`), which
            // renders the conversation again each turn: the same form of the second prompt.
            for cache in ["pc", "none"] {
                // (In thinking mode all of these tokens are reasoning.)
                let (line, first, reasoning) = first_turn(cache, options);
                let (p, (o, _), log) = run_logged(cache, options, &format!("{line}\nBye\nBye\n"));
                assert_eq!(p[0], first, "{model} {cache} {options:?}");
                let want = if kept {
                    // `<think>reasoning</think>` and an empty reply.
                    next(&first, &[bytes(&reasoning), vec![think_end]].concat(), think)
                } else {
                    // `</think>` in place of the first turn's `<think>`, and an empty reply.
                    next(&first[..first.len() - 1], &[think_end], think)
                };
                assert_eq!(p[1], want, "{model} {cache} {options:?}");
                // A third turn, when the second reply is reasoning alone too: the first two
                // as the second prompt has them, the second reply as the first one was.
                if o[1].iter().all(|&t| t < base) && !kept {
                    assert_eq!(p[2], next(&want[..want.len() - 1], &[think_end], think), "{model} {cache}");
                }
                if cache == "none" {
                    // The plain loop's session goes back to what it shares with the prompt:
                    // the first prompt but its last token where the reasoning is dropped (the
                    // second prompt has `</think>` in place of that `<think>`); where it is
                    // kept, the first prompt and the reply as far as its text gives the
                    // tokens the model wrote (a byte that is no character does not).
                    let reused = common(&[&first[..], &o[0]].concat(), &want);
                    if kept {
                        assert!(reused >= first.len(), "{model} {options:?}: {reused}");
                    } else {
                        assert_eq!(reused, first.len() - 1, "{model} {options:?}");
                    }
                    assert!(
                        log.contains(&format!("[{reused} prompt tokens reused]")),
                        "{model} {options:?}: {log}"
                    );
                }
            }
        }
        // Chat mode with tools: the reply's text, nothing to keep or drop.
        for cache in ["pc", "none"] {
            let (line, first, text) = first_turn(cache, &["--tools"]);
            let (p, _, _) = run(cache, &["--tools"], &format!("{line}\nBye\n"));
            assert_eq!(p[1], next(&first, &bytes(&text), think_end), "{model} {cache}");
        }
        // `--task` in the turns after the first, in both loops.
        let (p, _, _) = run("pc", &["--task", "query"], "Hi\nBye\n");
        assert_eq!(
            p[1][p[1].len() - 6..],
            [&[eos, user][..], &bytes("Bye"), &[query]].concat()[..],
            "{model}"
        );
        let (plain, _, _) = run("none", &["--task", "query"], "Hi\nBye\n");
        assert!(plain[1].starts_with(&plain[0]), "{model}");
        assert_eq!(
            plain[1][plain[1].len() - 6..],
            [&[eos, user][..], &bytes("Bye"), &[query]].concat()[..],
            "{model}"
        );
        // The answer to a task is not split into reasoning and text: under `--think` it is
        // not printed as reasoning (dimmed), which a reply in thinking mode starts as. In the
        // plain loop, for a prompt and in a conversation.
        let dim = "\x1b[2m";
        for chat in [&["--chat"][..], &["-p", "Hi"]] {
            let printed = |options: &[&str]| {
                let args = [
                    &["--model", model, "--prompt-cache", "none", "--max-tokens", "6"][..],
                    chat,
                    options,
                ]
                .concat();
                chat_turns(&dir, &args, "Hi\nBye\n").2
            };
            assert!(printed(&["--think"]).starts_with(dim), "{model} {chat:?}");
            // (A random model may still write `<think>` itself, further on.)
            let task = printed(&["--think", "--task", "query"]);
            assert!(!task.starts_with(dim), "{model} {chat:?}: {task:?}");
        }
        // A restored session: the turn is appended, with the reminder and the task (after
        // the reply's last token when the model has not run it).
        let session = ["--model", model, "--device", "cpu", "--threads", "2", "--max-tokens", "4"];
        run_cli(
            &dir,
            &[&session[..], &["--system", "Be brief.", "-p", "Hi", "--save-session", "s.oxsnap"]].concat(),
            true,
        );
        let log = run_cli(
            &dir,
            &[
                &session[..],
                &["-p", "Bye", "--load-session", "s.oxsnap", "--show-tokens"],
                &["--latest-reminder", "Sat", "--task", "query"],
            ]
            .concat(),
            true,
        );
        let want = [&[eos, base + 16][..], &bytes("Sat"), &[user], &bytes("Bye"), &[query]].concat();
        let want = format!("{want:?}");
        let line = log.lines().find(|l| l.starts_with("[prompt ids")).unwrap();
        assert!(line.ends_with(&format!("{}]", &want[1..])), "{model}: {line}");
    }
    fs::remove_dir_all(dir).unwrap();
}

/// The `--draft` chat loop (`--prompt-cache none`, a DSpark draft) on DeepSeek V4 / V4.1 feeds
/// what the encoder writes, as the plain loop does: the conversation is rendered again each
/// turn, so a past reply's reasoning is gone where the encoder drops it (thinking mode) and
/// stays with `--keep-reasoning`. The decoder (the target's session and the draft's context)
/// goes back to what it shares with the new prompt and the rest is fed; its greedy replies are
/// those of the plain loop without a draft, turn after turn.
#[test]
fn deepseek_draft_chat_keeps_reasoning_as_the_encoder() {
    let dir = temp("ds4-draft-chat-reasoning");
    let base = oxinfer::deepseek4::tiny::SPECIAL_BASE;
    let (eos, user, assistant, think, think_end) = (base + 1, base + 2, base + 3, base + 5, base + 6);
    let bytes = |s: &str| s.bytes().map(u32::from).collect::<Vec<u32>>();
    for (model, v41) in [("v4", false), ("v41", true)] {
        let cfg = oxinfer::deepseek4::tiny::write_chat_tasks(&dir.join(model), v41, false, serde_json::json!({})).unwrap();
        // (Not beside the model: only the runs that name it draft.)
        let draft = format!("{model}-draft.gguf");
        oxinfer::deepseek4::tiny::write_draft(&dir.join(&draft), &cfg, 7, 5).unwrap();
        let run = |with_draft: bool, options: &[&str], lines: &str| {
            let drafting = ["--draft", &draft];
            let args = [
                &["--model", model, "--chat", "--system", "Be brief.", "--max-tokens", "6"][..],
                &["--prompt-cache", "none"],
                if with_draft { &drafting[..] } else { &[] },
                options,
            ]
            .concat();
            chat_turns_logged(&dir, &args, lines)
        };
        let next = |first: &[u32], reply: &[u32], open: u32| [first, reply, &[eos, user], &bytes("Bye"), &[assistant, open]].concat();
        let printed = |shown: &str| shown.replace("\x1b[2m", "").replace("\x1b[0m", "");
        let common = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
        // (thinking mode, the reasoning kept, the token the reply's prompt ends with)
        for (options, kept, open) in [
            (&["--think"][..], false, think),
            (&["--think", "--keep-reasoning"], true, think),
            (&[], false, think_end),
        ] {
            let thinks = options.contains(&"--think");
            // A first turn whose reply (of a random model) has no token of the chat format
            // among its 6, so that the reply is the text it prints.
            let (line, first, said) = ["Hi", "Hello", "Hey", "Yes", "No", "One", "Two", "Six"]
                .into_iter()
                .find_map(|line| {
                    let (p, (o, shown), _) = run(true, options, &format!("{line}\n"));
                    let text = printed(&shown).strip_suffix('\n').unwrap().to_string();
                    (o[0].iter().all(|&t| t < base) && !text.is_empty()).then(|| (line, p[0].clone(), text))
                })
                .unwrap_or_else(|| panic!("{model} {options:?}: every reply has a token of the chat format"));
            let lines = format!("{line}\nBye\nBye\n");
            let (p, (o, _), log) = run(true, options, &lines);
            assert_eq!(p[0], first, "{model} {options:?}");
            let want = match (thinks, kept) {
                // `<think>reasoning</think>` and an empty reply.
                (true, true) => next(&first, &[bytes(&said), vec![think_end]].concat(), open),
                // `</think>` in place of the first turn's `<think>`, and an empty reply.
                (true, false) => next(&first[..first.len() - 1], &[think_end], open),
                // The reply's text.
                (false, _) => next(&first, &bytes(&said), open),
            };
            assert_eq!(p[1], want, "{model} {options:?}");
            if thinks && !kept && o[1].iter().all(|&t| t < base) {
                assert_eq!(p[2], next(&want[..want.len() - 1], &[think_end], think), "{model} {options:?}");
            }
            // The decoder goes back to what it shares with the prompt: the first prompt but its
            // last token where the reasoning is dropped, the first prompt and the reply's
            // tokens it ran otherwise.
            let reused = common(&[&first[..], &o[0][..o[0].len() - 1]].concat(), &want);
            if thinks && !kept {
                assert_eq!(reused, first.len() - 1, "{model} {options:?}");
            } else {
                assert!(reused >= first.len(), "{model} {options:?}: {reused}");
            }
            assert!(
                log.contains(&format!("[{reused} prompt tokens reused]")),
                "{model} {options:?}: {reused} not reused: {log}"
            );
            assert_eq!(log.matches("[DSpark: ").count(), 3, "{model} {options:?}: {log}");
            // The plain loop without a draft: the same prompts and the same greedy replies
            // (the draft's rounds verify on the kernels of one-token steps).
            let (pp, (po, _), _) = run(false, options, &lines);
            assert_eq!(p, pp, "{model} {options:?}: prompts");
            assert_eq!(o, po, "{model} {options:?}: replies");
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

/// `--latest-reminder` and `--task` with a model whose chat format has neither: an error that
/// names the flag, in the plain decoding loop and through the engine alike.
#[test]
fn reminder_and_task_flags_need_a_format_that_has_them() {
    let dir = temp("no-tasks");
    oxinfer::qwen::tiny::write_dense(&dir.join("tiny"), false).unwrap();
    for cache in ["none", "pc"] {
        for (flag, value) in [("--latest-reminder", "Saturday"), ("--task", "query")] {
            let log = run(
                &dir,
                &[
                    "--model",
                    "tiny",
                    "--device",
                    "cpu",
                    "-p",
                    "Hi",
                    "--prompt-cache",
                    cache,
                    flag,
                    value,
                ],
                false,
            );
            assert!(log.contains(flag), "{cache} {flag}: {log}");
        }
    }
    run(
        &dir,
        &[
            "--model",
            "tiny",
            "--device",
            "cpu",
            "-p",
            "Hi",
            "--max-tokens",
            "1",
            "--prompt-cache",
            "none",
        ],
        true,
    );
    fs::remove_dir_all(dir).unwrap();
}

/// Two `oxinfer` processes that download one file into one cache, against a local hub.
#[cfg(feature = "hf")]
mod concurrent_downloads {
    use super::temp;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{SocketAddr, TcpListener};
    use std::path::Path;
    use std::process::{Child, Command, Stdio};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, mpsc};
    use std::time::Duration;

    /// Far longer than any step takes; a step that never comes fails the test instead of
    /// hanging it.
    const LONG: Duration = Duration::from_secs(120);

    /// A hub with one repository, `org/pair` (`config.json`, and `model.safetensors` in LFS).
    /// The first answer with the weights stops half way, says so on `started`, and goes on
    /// when `open` is called.
    struct Hub {
        at: SocketAddr,
        weights: Arc<Vec<u8>>,
        /// Requests for the weights.
        gets: Arc<AtomicUsize>,
        started: mpsc::Receiver<()>,
        gate: Arc<(Mutex<bool>, Condvar)>,
    }

    impl Hub {
        fn start() -> Hub {
            use purecrypto::hash::{Digest, Sha256};
            let weights: Arc<Vec<u8>> = Arc::new((0..300_000u32).map(|i| (i % 251) as u8 + 1).collect());
            let sha: String = Sha256::digest(&weights).iter().map(|b| format!("{b:02x}")).collect();
            let n = weights.len();
            let listing = format!(
                r#"{{"siblings":[{{"rfilename":"config.json","size":2}},{{"rfilename":"model.safetensors","size":{n},"lfs":{{"sha256":"{sha}","size":{n}}}}}]}}"#
            );
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let at = l.local_addr().unwrap();
            let gets = Arc::new(AtomicUsize::new(0));
            let gate = Arc::new((Mutex::new(false), Condvar::new()));
            let (tx, started) = mpsc::channel();
            let (data, count, wait) = (weights.clone(), gets.clone(), gate.clone());
            std::thread::spawn(move || {
                for mut s in l.incoming().flatten() {
                    let (data, count, wait, tx, listing) = (data.clone(), count.clone(), wait.clone(), tx.clone(), listing.clone());
                    std::thread::spawn(move || {
                        let mut head = Vec::new();
                        let mut b = [0u8; 1];
                        while !head.ends_with(b"\r\n\r\n") {
                            match s.read(&mut b) {
                                Ok(1) => head.push(b[0]),
                                _ => return,
                            }
                        }
                        let head = String::from_utf8_lossy(&head).to_string();
                        let path = head.split_whitespace().nth(1).unwrap_or("");
                        let small = |s: &mut std::net::TcpStream, body: &[u8]| {
                            let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                            let _ = s.write_all(body);
                        };
                        if path.starts_with("/api/models/org/pair") {
                            return small(&mut s, listing.as_bytes());
                        }
                        if path.ends_with("/config.json") {
                            return small(&mut s, b"{}");
                        }
                        let first = count.fetch_add(1, Ordering::SeqCst) == 0;
                        let from: usize = head
                            .lines()
                            .find_map(|l| l.to_ascii_lowercase().strip_prefix("range: bytes=").map(str::to_string))
                            .and_then(|r| r.trim().trim_end_matches('-').parse().ok())
                            .unwrap_or(0);
                        let n = data.len();
                        let _ = if from == 0 {
                            write!(
                                s,
                                "HTTP/1.1 200 OK\r\nContent-Length: {n}\r\nAccept-Ranges: bytes\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n"
                            )
                        } else {
                            write!(
                                s,
                                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {from}-{}/{n}\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n",
                                n - from,
                                n - 1
                            )
                        };
                        let half = from + (n - from) / 2;
                        let _ = s.write_all(&data[from..half]);
                        let _ = s.flush();
                        if first {
                            let _ = tx.send(());
                            let mut open = wait.0.lock().unwrap();
                            while !*open {
                                open = wait.1.wait(open).unwrap();
                            }
                        }
                        let _ = s.write_all(&data[half..]);
                    });
                }
            });
            Hub {
                at,
                weights,
                gets,
                started,
                gate,
            }
        }

        fn open(&self) {
            *self.gate.0.lock().unwrap() = true;
            self.gate.1.notify_all();
        }

        fn gets(&self) -> usize {
            self.gets.load(Ordering::SeqCst)
        }

        /// `oxinfer --download-only --model org/pair` with the cache in `root`. Its stderr is
        /// read to the end on a thread, which sends each line that contains `mark` and, at the
        /// end, the whole log.
        fn download(&self, root: &Path, mark: &'static str) -> (Child, mpsc::Receiver<String>) {
            self.oxinfer(root, &["--download-only", "--model", "org/pair"], mark)
        }

        /// `oxinfer ARGS` against this hub with the cache in `root`, as [`Hub::download`].
        fn oxinfer(&self, root: &Path, args: &[&str], mark: &'static str) -> (Child, mpsc::Receiver<String>) {
            let mut child = Command::new(env!("CARGO_BIN_EXE_oxinfer"))
                .current_dir(root)
                .env("HF_ENDPOINT", format!("http://{}", self.at))
                .env("OXINFER_HUB", "hf")
                .env("HF_HUB_DOWNLOAD_TIMEOUT", "120")
                .env("HOME", root)
                .env("OXINFER_PROMPT_CACHE", root.join("default-cache"))
                .env_remove("HF_TOKEN")
                .env_remove("HF_HUB_OFFLINE")
                .env_remove("OXINFER_OFFLINE")
                .env_remove("OXINFER_CACHE")
                .args(args)
                .args(["--cache-dir", "cache"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            let err = child.stderr.take().unwrap();
            let (tx, rx) = mpsc::channel();
            std::thread::spawn(move || {
                let mut log = String::new();
                for line in BufReader::new(err).lines().map_while(Result::ok) {
                    if line.contains(mark) {
                        let _ = tx.send(line.clone());
                    }
                    log += &line;
                    log.push('\n');
                }
                let _ = tx.send(log);
            });
            (child, rx)
        }
    }

    /// The whole log of a process that [`Hub::download`] started, once it has ended.
    fn whole(log: mpsc::Receiver<String>) -> String {
        log.iter().last().unwrap_or_default()
    }

    const WAITING: &str = "waiting for another download of org/pair/model.safetensors";

    /// The second process waits for the first one's download (one note), then finds the file
    /// whole: both succeed, the weights were asked for once and are what the hub has.
    #[test]
    fn two_processes_download_a_file_once() {
        let root = temp("pair");
        let hub = Hub::start();
        let (mut a, a_log) = hub.download(&root, WAITING);
        hub.started.recv_timeout(LONG).expect("the first download starts");
        let (mut b, b_log) = hub.download(&root, WAITING);
        let note = b_log.recv_timeout(LONG).expect("the second download says that it waits");
        assert!(note.contains(WAITING), "{note}");
        assert_eq!(hub.gets(), 1);
        hub.open();
        let (a_log, b_log) = (whole(a_log), whole(b_log));
        assert!(a.wait().unwrap().success(), "{a_log}");
        assert!(b.wait().unwrap().success(), "{b_log}");
        assert!(!a_log.contains(WAITING), "{a_log}");
        assert!(a_log.contains("sha256 checked"), "{a_log}");
        assert!(
            b_log.contains("[model at") && !b_log.contains("fetching org/pair/model.safetensors"),
            "{b_log}"
        );
        assert_eq!(hub.gets(), 1);
        let at = root.join("cache").join("org--pair");
        assert!(std::fs::read(at.join("model.safetensors")).unwrap() == *hub.weights);
        assert!(!at.join("model.safetensors.rsurlpart").exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    /// `--verify` on what a download left: verified already. On a file of the right size that
    /// holds zeros, as two downloads at once used to leave: it fails and touches nothing, a load
    /// refuses the file and names the command, and `--refetch` puts the right file there.
    #[test]
    fn verify_and_refetch_a_file_of_zeros() {
        let root = temp("verify");
        let hub = Hub::start();
        hub.open();
        let run = |args: &[&str], success: bool| {
            let (mut p, log) = hub.oxinfer(&root, args, WAITING);
            let log = whole(log);
            assert_eq!(p.wait().unwrap().success(), success, "{args:?}: {log}");
            log
        };
        run(&["--download-only", "--model", "org/pair"], true);
        let log = run(&["--verify", "--model", "org/pair"], true);
        assert!(
            log.contains("model.safetensors") && log.contains("sha256 verified earlier"),
            "{log}"
        );
        assert!(log.contains("2 files, 1 verified, 1 without a hash to check against"), "{log}");
        let at = root.join("cache").join("org--pair").join("model.safetensors");
        std::fs::write(&at, vec![0u8; hub.weights.len()]).unwrap();
        // (Two writes within a tick of the clock leave one modification time.)
        let f = std::fs::File::options().write(true).open(&at).unwrap();
        f.set_modified(std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(1_500_000_000))
            .unwrap();
        drop(f);
        let log = run(&["--download-only", "--model", "org/pair"], false);
        assert!(
            log.contains("zeros") && log.contains("--model org/pair/model.safetensors --verify"),
            "{log}"
        );
        let log = run(&["--verify", "--model", "org/pair"], false);
        assert!(log.contains("WRONG") && log.contains("--refetch"), "{log}");
        assert!(std::fs::read(&at).unwrap().iter().all(|b| *b == 0));
        assert_eq!(hub.gets(), 1);
        let log = run(&["--refetch", "--model", "org/pair/model.safetensors"], true);
        assert!(log.contains("refetched") && log.contains("1 of them fetched again"), "{log}");
        assert!(std::fs::read(&at).unwrap() == *hub.weights);
        assert_eq!(hub.gets(), 2);
        run(&["--verify", "--model", "org/pair"], true);
        run(&["--download-only", "--model", "org/pair"], true);
        assert_eq!(hub.gets(), 2);
        assert!(!run(&["--verify"], false).contains("panicked"));
        std::fs::remove_dir_all(root).unwrap();
    }

    /// A process killed in the middle of a download leaves its lock file and its part file:
    /// neither holds up the next process, which downloads the file.
    #[test]
    fn a_killed_download_blocks_nobody() {
        let root = temp("killed");
        let hub = Hub::start();
        let (mut a, _a_log) = hub.download(&root, WAITING);
        hub.started.recv_timeout(LONG).expect("the first download starts");
        a.kill().unwrap();
        a.wait().unwrap();
        hub.open();
        let at = root.join("cache").join("org--pair");
        assert!(at.join(".oxinfer-locks").join("model.safetensors.lock").exists());
        assert!(!at.join("model.safetensors").exists());
        let (mut b, b_log) = hub.download(&root, WAITING);
        let b_log = whole(b_log);
        assert!(b.wait().unwrap().success(), "{b_log}");
        assert!(!b_log.contains(WAITING), "{b_log}");
        assert_eq!(hub.gets(), 2);
        assert!(std::fs::read(at.join("model.safetensors")).unwrap() == *hub.weights);
        assert!(!at.join("model.safetensors.rsurlpart").exists());
        std::fs::remove_dir_all(root).unwrap();
    }
}

#[cfg(feature = "media")]
#[test]
fn hunyuan_world_offline_panorama_to_layered_scene() {
    let dir = temp("hunyuan-world");
    let pixels = 32 * 16;
    let image = |name: &str, data: &[u8]| fs::write(dir.join(name), oxinfer::png::encode_rgb(32, 16, data)).unwrap();
    image("pano.png", &vec![140; 3 * pixels]);
    let mut sky = vec![0; 3 * pixels];
    sky[..3 * 32 * 5].fill(255);
    image("sky.png", &sky);
    fs::write(dir.join("range.f32"), 2f32.to_le_bytes().repeat(pixels)).unwrap();
    let log = run(
        &dir,
        &[
            "--model",
            "tencent/HunyuanWorld-1",
            "--device",
            "cpu",
            "--panorama",
            "pano.png",
            "--depth-map",
            "range.f32",
            "--sky-mask",
            "sky.png",
            "-o",
            "scene.glb",
            "--viewer",
            "scene.html",
            "--layers-dir",
            "layers",
        ],
        true,
    );
    assert!(log.contains("2 layers"), "{log}");
    let glb = fs::read(dir.join("scene.glb")).unwrap();
    assert_eq!(&glb[..4], b"glTF");
    let viewer = fs::read_to_string(dir.join("scene.html")).unwrap();
    assert!(viewer.contains("application/octet-stream\">Z2xU"));
    assert!(!viewer.contains("{{GLB}}"));
    for i in 0..2 {
        let ply = fs::read(dir.join(format!("layers/mesh_layer{i}.ply"))).unwrap();
        assert!(ply.starts_with(b"ply\nformat binary_little_endian"));
    }
    // A layer named sky would overwrite its input mask in this directory.
    let original = fs::read(dir.join("sky.png")).unwrap();
    let log = run(
        &dir,
        &[
            "--model",
            "HunyuanWorld-1.0",
            "--panorama",
            "pano.png",
            "--depth-map",
            "range.f32",
            "--sky-mask",
            "sky.png",
            "--layers-dir",
            ".",
            "-o",
            "conflict.glb",
        ],
        false,
    );
    assert!(log.contains("sky.png") && log.contains("used more than once"), "{log}");
    assert_eq!(fs::read(dir.join("sky.png")).unwrap(), original);
    assert!(!dir.join("conflict.glb").exists());
    assert!(!dir.join("background.png").exists());
    let log = run(
        &dir,
        &[
            "--model",
            "HunyuanWorld-1.0",
            "--panorama",
            "pano.png",
            "--depth-map",
            "sky.png",
            "-o",
            "bad.ply",
        ],
        false,
    );
    assert!(log.contains("512 little-endian f32 distances"), "{log}");
    assert!(!dir.join("bad.ply").exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn rerank_scores_local_documents_as_json() {
    let root = temp("rerank");
    let model = root.join("tiny");
    oxinfer::qwen::tiny::write_dense(&model, false).unwrap();
    fs::write(model.join("modules.json"), r#"[{"type":"test.LogitScore"}]"#).unwrap();
    let path = model.join("tokenizer.json");
    let tokenizer = fs::read_to_string(&path)
        .unwrap()
        .replace("<tool_call>", "yes")
        .replace("</tool_call>", "no");
    fs::write(path, tokenizer).unwrap();
    let args = ["--model", "tiny", "--device", "cpu", "-p", "answer"];
    assert!(run(&root, &args, false).contains("--rerank"));
    let out = Command::new(env!("CARGO_BIN_EXE_oxinfer"))
        .current_dir(&root)
        .args(["--offline", "--cache-dir", "cache"])
        .args(args)
        .args(["--rerank", "question", "--rank-instruction", "find answer", "--top-n", "1"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(value["results"][0]["index"], 0);
    let score = value["results"][0]["relevance_score"].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&score));
    assert!(value["usage"]["prompt_tokens"].as_u64().unwrap() > 100);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn stable_diffusion_batches_write_numbered_files_with_replayable_seeds() {
    let dir = oxinfer::testdir::TestDir::new("cli-sd-batch");
    oxinfer::sd::tiny::write_pipeline(&dir.join("sd")).unwrap();
    oxinfer::sd::tiny::write_lora(&dir.join("ink.safetensors")).unwrap();
    let render = |opts: &[&str], ok| {
        let mut args = vec![
            "--model",
            "sd",
            "--device",
            "cpu",
            "--threads",
            "2",
            "--lora",
            "ink.safetensors:0.7",
            "--sampler",
            "lcm",
            "--size",
            "64x64",
            "-p",
            "pine trees",
        ];
        args.extend_from_slice(opts);
        run(&dir, &args, ok)
    };
    let max = u64::MAX.to_string();
    for n in ["0", "11"] {
        assert!(render(&["--num-images", n], false).contains("--num-images"));
    }
    let log = render(&["--num-images", "2", "--seed", &max, "-o", "lake.v1.png"], true);
    assert!(log.contains("4 steps, guidance 1, Lcm"), "{log}");
    assert!(!dir.join("lake.v1.png").exists());
    let read = |path: &str| fs::read(dir.join(path)).unwrap();
    assert_ne!(read("lake.v1-0.png"), read("lake.v1-1.png"));
    for (i, seed) in [max.as_str(), "0"].into_iter().enumerate() {
        render(&["--seed", seed, "-o", "one.png"], true);
        assert_eq!(read(&format!("lake.v1-{i}.png")), read("one.png"));
    }
    #[cfg(feature = "media")]
    {
        render(
            &["--num-images", "2", "--init-image", "one.png", "--seed", "41", "-o", "edit"],
            true,
        );
        render(&["--init-image", "one.png", "--seed", "42", "-o", "reference.png"], true);
        assert_eq!(read("edit-1.png"), read("reference.png"));
    }
}

#[test]
fn sdxl_size_hints_guide_without_resizing() {
    let dir = oxinfer::testdir::TestDir::new("cli-sdxl-hints");
    oxinfer::sd::tiny::write_xl_pipeline(&dir.join("xl")).unwrap();
    let render = |options: &[&str], success| {
        let mut args = vec![
            "--model",
            "xl",
            "--device",
            "cpu",
            "--threads",
            "2",
            "-p",
            "green lake",
            "--steps",
            "2",
            "--size",
            "128x64",
            "--guidance",
            "5",
        ];
        args.extend_from_slice(options);
        run(&dir, &args, success)
    };
    let png = || fs::read(dir.join("image.png")).unwrap();
    render(&[], true);
    let base = png();
    render(
        &[
            "--original-size",
            "64,128",
            "--target-size",
            "64,128",
            "--crops-coords-top-left",
            "0,0",
        ],
        true,
    );
    assert!(png() == base);
    render(
        &[
            "--negative-target-size",
            "640,960",
            "--negative-original-size",
            "1200,1920",
            "--negative-crops-coords-top-left",
            "9,5",
        ],
        true,
    );
    let changed = png();
    assert!(changed != base);
    assert_eq!(&changed[16..24], &base[16..24]);
    for (key, value) in [
        ("--target-size", "0,8"),
        ("--original-size", "5,6,7"),
        ("--crops-coords-top-left", "-1,2"),
    ] {
        assert!(render(&[key, value], false).contains(key));
    }
}
