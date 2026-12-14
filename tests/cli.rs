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
