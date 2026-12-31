//! Local CLI for the separately installed GroovaMusic Producer research runtime.
use anyhow::{Context, Result, bail, ensure};
use oxinfer::groova;
use serde_json::{Value, json};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

const HELP: &str = "oxinfer music --runtime DIR --prompt STYLE --lyrics-file FILE -o song.wav
oxinfer music --runtime DIR --input request.json -o song.wav
oxinfer music --download-only [--cache-dir DIR]

  --model DIR|ID      local checkpoint or inclusionAI/GroovaMusic (default, 12.39 GB)
  --runtime DIR       separately installed GroovaMusic source tree ($OXINFER_GROOVA_RUNTIME)
  --python EXE        interpreter with upstream dependencies (default python3)
  --prompt STYLE      style description
  --lyrics TEXT       structured lyrics, or use --lyrics-file FILE (- for stdin)
  --input FILE        JSON with style_prompt and lyrics strings (- for stdin)
  --backend NAME      native (default) or sglang
  --cot               enable the runtime's optional ABC planning
  --streaming         let the runtime decode the waveform in chunks
  --offline           use only local checkpoint files
  --download-only     fetch the checkpoint and its license, then exit
  --cache-dir DIR     override the model cache
  -o, --output FILE   48 kHz stereo PCM WAV

Requires CUDA. For noncommercial academic research only.
https://huggingface.co/inclusionAI/GroovaMusic/blob/main/LICENSE.txt";

fn read_text(path: &str) -> Result<String> {
    if path == "-" {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s)?;
        Ok(s)
    } else {
        fs::read_to_string(path).with_context(|| format!("reading {path}"))
    }
}

fn request(input: Option<&str>, style: Option<&str>, lyrics: Option<&str>, file: Option<&str>) -> Result<Value> {
    let req = if let Some(path) = input {
        ensure!(
            style.is_none() && lyrics.is_none() && file.is_none(),
            "--input supplies both style and lyrics"
        );
        serde_json::from_str(&read_text(path)?).context("parsing GroovaMusic input JSON")?
    } else {
        let words = match (lyrics, file) {
            (Some(text), None) => text.to_owned(),
            (None, Some(path)) => read_text(path)?,
            _ => bail!("set one of --lyrics and --lyrics-file"),
        };
        json!({"style_prompt":style.context("missing --prompt STYLE")?, "lyrics":words})
    };
    let style = req["style_prompt"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .context("expected a nonempty style_prompt")?;
    let lyrics = req["lyrics"].as_str().context("expected a lyrics string")?;
    Ok(json!({"style_prompt":style,"lyrics":lyrics}))
}

fn checkpoint(spec: &str, _cache: Option<&Path>) -> Result<PathBuf> {
    let dir = if Path::new(spec).is_dir() {
        PathBuf::from(spec)
    } else {
        ensure!(groova::is_repo(spec), "expected a local GroovaMusic directory or {}", groova::REPO);
        #[cfg(feature = "hf")]
        {
            let mut files = groova::FILES.to_vec();
            files.insert(0, "LICENSE.txt");
            oxinfer::hf::resolve_files(spec, &files, _cache)?
        }
        #[cfg(not(feature = "hf"))]
        bail!("use a local --model DIR or enable the hf feature")
    };
    for name in groova::FILES {
        ensure!(
            dir.join(name).metadata().is_ok_and(|m| m.is_file() && m.len() != 0),
            "incomplete GroovaMusic checkpoint, missing or empty {name}"
        );
    }
    let root: Value = serde_json::from_slice(&fs::read(dir.join("config.json"))?)?;
    ensure!(
        root["model_type"] == "groovamusic" && root["sampling_rate"] == 48000 && root["audio_channels"] == 2,
        "expected the 48 kHz stereo GroovaMusic Producer checkpoint"
    );
    Ok(dir.canonicalize()?)
}

// Keep the lyrics private and place the temporary waveform on the destination filesystem.
struct Scratch(PathBuf);
impl Scratch {
    fn new(parent: &Path) -> Result<Self> {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
        let path = parent.join(format!(".oxinfer-music-{}-{now}", std::process::id()));
        let builder = &mut fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&path).with_context(|| format!("creating {}", path.display()))?;
        Ok(Self(path))
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// Python's wave writer emits a canonical PCM header. Check it without expanding a long
// track to a second in-memory array of samples.
fn check_wave(path: &Path) -> Result<()> {
    let mut f = fs::File::open(path).context("GroovaMusic did not write song.wav")?;
    let mut h = [0u8; 44];
    f.read_exact(&mut h).context("truncated song.wav")?;
    let n = u32::from_le_bytes(h[40..44].try_into().unwrap());
    ensure!(
        &h[..4] == b"RIFF"
            && &h[8..16] == b"WAVEfmt "
            && h[16..20] == 16u32.to_le_bytes()
            && h[20..24] == [1, 0, 2, 0]
            && h[24..28] == 48000u32.to_le_bytes()
            && h[32..36] == [4, 0, 16, 0]
            && &h[36..40] == b"data"
            && n > 0
            && n.is_multiple_of(4)
            && f.metadata()?.len() == 44 + u64::from(n),
        "expected a complete 48 kHz stereo PCM16 song.wav"
    );
    Ok(())
}

pub fn run(args: &[String]) -> Result<()> {
    if args.is_empty() || args.iter().any(|a| matches!(a.as_str(), "-h" | "--help")) {
        println!("{HELP}");
        return Ok(());
    }
    let mut runtime = std::env::var_os("OXINFER_GROOVA_RUNTIME").map(PathBuf::from);
    let (mut spec, mut python, mut backend) = (groova::REPO, "python3", "native");
    let (mut input, mut style, mut lyrics, mut file, mut out, mut cache) = (None, None, None, None, None, None);
    let (mut cot, mut streaming, mut download) = (false, false, false);
    let mut iter = args.iter().map(String::as_str);
    while let Some(key) = iter.next() {
        let mut val = || iter.next().with_context(|| format!("missing value for {key}"));
        match key {
            "--model" => spec = val()?,
            "--cache-dir" => cache = Some(Path::new(val()?)),
            "--runtime" => runtime = Some(PathBuf::from(val()?)),
            "--python" => python = val()?,
            "--prompt" | "-p" => style = Some(val()?),
            "--lyrics" => lyrics = Some(val()?),
            "--lyrics-file" => file = Some(val()?),
            "--input" => input = Some(val()?),
            "--output" | "-o" => out = Some(Path::new(val()?)),
            "--backend" => backend = val()?,
            "--cot" => cot = true,
            "--streaming" => streaming = true,
            "--download-only" => download = true,
            _ => bail!("unknown option {key}. See oxinfer music --help"),
        }
    }
    eprintln!("{}", groova::STATUS);
    if download {
        ensure!(
            input.is_none() && style.is_none() && lyrics.is_none() && file.is_none() && out.is_none(),
            "--download-only does not take generation inputs or output"
        );
        println!("{}", checkpoint(spec, cache)?.display());
        return Ok(());
    }
    ensure!(matches!(backend, "native" | "sglang"), "--backend must be native or sglang");
    let out = out.context("specify -o song.wav")?;
    ensure!(
        out.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("wav")),
        "GroovaMusic writes WAV files"
    );
    let runtime = runtime.context("set --runtime DIR to the separately installed GroovaMusic repository")?;
    let script = runtime
        .join("infer.py")
        .canonicalize()
        .context("missing infer.py under --runtime DIR")?;
    ensure!(script.is_file(), "expected --runtime DIR containing infer.py");
    let req = request(input, style, lyrics, file)?;
    let scratch = Scratch::new(out.parent().unwrap_or(Path::new(".")))?;
    let req_file = scratch.0.join("request.json");
    fs::write(&req_file, serde_json::to_vec(&req)?)?;
    let model = checkpoint(spec, cache)?;
    // Only the explicitly configured runtime provides code. No shell or script from the hub.
    let mut cmd = Command::new(python);
    cmd.arg(script)
        .arg("--model-dir")
        .arg(model)
        .arg("--input")
        .arg(req_file)
        .arg("--output-dir")
        .arg(&scratch.0)
        .arg("--backend")
        .arg(backend)
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env_remove("HF_TOKEN")
        .env_remove("HUGGING_FACE_HUB_TOKEN")
        .env_remove("OXINFER_API_KEY");
    if cot {
        cmd.arg("--cot");
    }
    if streaming {
        cmd.arg("--streaming");
    }
    let status = cmd.status().context("starting the local GroovaMusic Python runtime")?;
    ensure!(status.success(), "GroovaMusic runtime failed ({status})");
    let song = scratch.0.join("song.wav");
    check_wave(&song)?;
    fs::rename(song, out).with_context(|| format!("saving {}", out.display()))?;
    eprintln!("Saved {}", out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn music_keeps_sections_and_rejects_conflicting_inputs() {
        let req = request(None, Some("folk"), Some("[verse]\nline\n[chorus]"), None).unwrap();
        assert_eq!(req, json!({"style_prompt":"folk","lyrics":"[verse]\nline\n[chorus]"}));
        assert!(request(Some("-"), Some("folk"), None, None).is_err());
        assert!(request(None, Some(" "), Some("word"), None).is_err());
        assert!(request(None, Some("folk"), None, None).is_err());
    }

    #[test]
    fn music_checks_audio_before_replacing_output() {
        let dir = Scratch::new(&std::env::temp_dir()).unwrap();
        let path = dir.0.join("song.wav");
        for (sr, ch) in [(48000, 2), (44100, 2), (48000, 1)] {
            let bytes = oxinfer::tts::wav_bytes_channels(&[0.; 16], sr, ch);
            fs::write(&path, &bytes).unwrap();
            assert_eq!(check_wave(&path).is_ok(), sr == 48000 && ch == 2);
            fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
            assert!(check_wave(&path).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn music_offline_runner_receives_only_the_song_request() {
        let dir = Scratch::new(&std::env::temp_dir()).unwrap();
        let root = dir.0.join("checkpoint with spaces");
        for name in groova::FILES {
            let p = root.join(name);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, "{}").unwrap();
        }
        fs::write(
            root.join("config.json"),
            r#"{"model_type":"groovamusic","sampling_rate":48000,"audio_channels":2}"#,
        )
        .unwrap();
        assert!(groova::complete(&root));
        let runtime = dir.0.join("code");
        fs::create_dir(&runtime).unwrap();
        let output = dir.0.join("final.wav");
        let input = dir.0.join("request.json");
        let req = json!({"style_prompt":"acoustic","lyrics":"[verse]\n行 '$(false)'\n[chorus]"});
        fs::write(&input, serde_json::to_vec(&req).unwrap()).unwrap();
        let wav = oxinfer::tts::wav_bytes_channels(&[0.; 16], 48000, 2);
        fs::write(root.join("fixture.wav"), &wav).unwrap();
        fs::write(
            runtime.join("infer.py"),
            r#"set -eu
test "$1" = --model-dir && test "$3" = --input && test "$5" = --output-dir || exit 2
test "$7" = --backend && test "$8" = native && test "$9" = --cot && test "${10}" = --streaming || exit 3
test "$HF_HUB_OFFLINE" = 1
cp "$4" "$2/received.json"
cp "$2/fixture.wav" "$6/song.wav"
"#,
        )
        .unwrap();
        let args = [
            "--model",
            root.to_str().unwrap(),
            "--runtime",
            runtime.to_str().unwrap(),
            "--python",
            "sh",
            "--input",
            input.to_str().unwrap(),
            "--cot",
            "--streaming",
            "-o",
            output.to_str().unwrap(),
        ]
        .map(String::from);
        run(&args).unwrap();
        assert_eq!(fs::read(&output).unwrap(), wav);
        assert_eq!(
            serde_json::from_slice::<Value>(&fs::read(root.join("received.json")).unwrap()).unwrap(),
            req
        );
        fs::write(runtime.join("infer.py"), "exit 4").unwrap();
        assert!(run(&args).is_err());
        assert_eq!(fs::read(&output).unwrap(), wav);
        assert!(
            !fs::read_dir(&dir.0)
                .unwrap()
                .flatten()
                .any(|e| e.file_name().to_string_lossy().starts_with(".oxinfer-music-"))
        );
        fs::remove_file(root.join("msvae/model.safetensors")).unwrap();
        assert!(!groova::complete(&root));
        assert!(
            checkpoint(root.to_str().unwrap(), None)
                .unwrap_err()
                .to_string()
                .contains("msvae/model.safetensors")
        );
    }
}
