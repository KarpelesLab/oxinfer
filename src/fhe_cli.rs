//! `oxinfer fhe`: the client of the experimental `/v1/fhe` endpoints (docs/fhe.md). It makes
//! and keeps the secret key, uploads the evaluation keys, encrypts a prompt, asks the server to
//! run a model on it and decrypts the answer. The secret key never leaves this process.

use anyhow::{Context as _, Result, bail, ensure};
use oxinfer::fhe::model::{Model, argmax, decrypt_output, encrypt_prompt, hex};
use oxinfer::fhe::rng::OsEntropy;
use oxinfer::fhe::{Context, EvalKeys, KeyPlan, Params, SecretKey, wire};
use oxinfer::server::fhe::call;
use purecrypto::hash::{Digest, Sha256};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const USAGE: &str = "usage: oxinfer fhe COMMAND [options]\n\
\n\
EXPERIMENTAL: research code, unaudited. Do not use it for data that needs protection.\n\
\n\
Inference over fully homomorphic encryption with an oxinfer server started with --fhe\n\
(docs/fhe.md): the prompt is encrypted here, the server computes on ciphertexts with a key that\n\
cannot decrypt, and the answer is decrypted here. The models are tiny prototypes with random\n\
weights; their answers mean nothing.\n\
\n\
commands:\n\
\x20 info                 what the server offers: models, parameter sets, key sizes, limits\n\
\x20 run -p PROMPT        encrypt the prompt, run the model on the server, decrypt the scores.\n\
\x20                      The first run makes a secret key and uploads the evaluation keys;\n\
\x20                      later runs reuse both\n\
\x20 keygen               only make the secret key and upload the evaluation keys\n\
\x20 keys                 the key sets the server holds\n\
\x20 delete-keys ID       delete a key set on the server\n\
\n\
options:\n\
\x20 --server [https://]HOST:PORT[,fingerprint=SHA256]  the server (default 127.0.0.1:8080), as\n\
\x20                      for `oxinfer keys`\n\
\x20 --api-key KEY        an admin key of it (default $OXINFER_API_KEY); not needed on the\n\
\x20                      server's own machine\n\
\x20 --model ID           the model (default tiny-attn-v0; also mlp-v0)\n\
\x20 --params ID          the parameter set (default: the model's 128-bit one; the server offers\n\
\x20                      the insecure test set only when started with --fhe-insecure)\n\
\x20 --key-dir DIR        where the secret key and the record of the uploaded key set are kept\n\
\x20                      (default ~/.config/oxinfer/fhe; files private to the user)\n\
\x20 --check              also run the model in the clear here and compare (the weights are\n\
\x20                      public): the error of the encrypted answer and whether its best\n\
\x20                      score is the same\n\
\x20 --json               print the answer as JSON";

struct Opts {
    server: String,
    key: Option<String>,
    model: String,
    params: Option<String>,
    key_dir: PathBuf,
    prompt: Option<String>,
    check: bool,
    json: bool,
}

fn default_key_dir() -> PathBuf {
    let home = PathBuf::from(
        std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .unwrap_or_else(|| ".".into()),
    );
    home.join(".config").join("oxinfer").join("fhe")
}

/// A JSON request; an error status is an error with the server's message.
fn ask(o: &Opts, method: &str, path: &str, body: Option<&Value>) -> Result<Value> {
    let bytes = body.map(|b| b.to_string().into_bytes()).unwrap_or_default();
    let (status, out) = call(&o.server, o.key.as_deref(), method, path, &bytes)?;
    let v: Value = serde_json::from_slice(&out).unwrap_or_else(|_| json!({"error": {"message": String::from_utf8_lossy(&out)}}));
    if !(200..300).contains(&status) {
        let msg = v.pointer("/error/message").and_then(Value::as_str).unwrap_or("no message");
        let hint = match status {
            404 if path == "/v1/fhe" => " (is the server built with the fhe feature and started with --fhe?)",
            401 | 403 => " (an admin key is needed: --api-key KEY or $OXINFER_API_KEY)",
            _ => "",
        };
        bail!("the server at {} answered {status}: {msg}{hint}", o.server);
    }
    Ok(v)
}

fn write_private(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut f = std::fs::OpenOptions::new();
    f.write(true).create(true).truncate(true);
    #[cfg(any(unix, target_os = "fullrust"))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        f.mode(0o600);
    }
    std::io::Write::write_all(&mut f.open(path).with_context(|| format!("write {}", path.display()))?, bytes)?;
    Ok(())
}

/// What a command works with: the server's offer for the model, the context, the secret key.
struct Session {
    ctx: Arc<Context>,
    model: Model,
    sk: SecretKey,
    plan: KeyPlan,
    /// The file that records the key set uploaded to this server for this secret key.
    record: PathBuf,
}

fn session(o: &Opts) -> Result<Session> {
    let info = ask(o, "GET", "/v1/fhe", None)?;
    let model = Model::build(&o.model).with_context(|| format!("unknown model {:?} (mlp-v0, tiny-attn-v0)", o.model))?;
    let set = o.params.clone().unwrap_or_else(|| model.default_params().to_string());
    let offer = info["models"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|m| m["id"] == o.model.as_str() && m["parameter_set"] == set.as_str())
        .with_context(|| format!("the server does not offer {} with the parameter set {set}", o.model))?;
    let params = Params::named(&set).with_context(|| format!("unknown parameter set {set:?}"))?;
    let ctx = Context::new(params);
    // The server must mean the same parameters and the same model as this build.
    let theirs = info["parameter_sets"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|p| p["id"] == set.as_str());
    ensure!(
        theirs.is_some_and(|p| p["sha256"] == hex(ctx.id()).as_str()),
        "the server's parameter set {set} is not this build's"
    );
    ensure!(
        offer["circuit"]["weights"]["sha256"] == hex(&model.weights_hash()).as_str(),
        "the server's {} has other weights than this build's",
        o.model
    );
    if ctx.params.security == oxinfer::fhe::Security::Insecure {
        eprintln!("[WARNING: {set} is an INSECURE test parameter set: it protects nothing]");
    }
    // The secret key: its seed, in a file of its own per parameter set.
    oxinfer::snapshot::private_dir(&o.key_dir)?;
    let seed_file = o.key_dir.join(format!("{set}.secret"));
    let sk = match std::fs::read(&seed_file) {
        Ok(b) => {
            let seed: [u8; 32] = b
                .as_slice()
                .try_into()
                .ok()
                .with_context(|| format!("{}: not a secret key file", seed_file.display()))?;
            SecretKey::from_seed(&ctx, seed)
        }
        Err(_) => {
            let sk = SecretKey::generate(&ctx, &mut OsEntropy);
            write_private(&seed_file, sk.seed())?;
            eprintln!("[secret key made: {}]", seed_file.display());
            sk
        }
    };
    let plan = model.key_plan(ctx.slots())?;
    let tag = hex(&Sha256::digest_of(&[o.server.as_bytes(), b"\0", o.model.as_bytes()]))[..16].to_string();
    Ok(Session {
        record: o.key_dir.join(format!("{set}.{tag}.keyset")),
        ctx,
        model,
        sk,
        plan,
    })
}

/// SHA-256 of several parts.
trait DigestOf {
    fn digest_of(parts: &[&[u8]]) -> [u8; 32];
}

impl DigestOf for Sha256 {
    fn digest_of(parts: &[&[u8]]) -> [u8; 32] {
        let mut h = Sha256::new();
        for p in parts {
            h.update(p);
        }
        h.finalize()
    }
}

/// The id of a complete key set on the server for this session: the one recorded, if the server
/// still has it; else a new one, generated and uploaded.
fn key_set(o: &Opts, s: &Session) -> Result<String> {
    if let Ok(id) = std::fs::read_to_string(&s.record) {
        let id = id.trim().to_string();
        if let Ok(v) = ask(o, "GET", &format!("/v1/fhe/keys/{id}"), None)
            && v["complete"] == true
        {
            return Ok(id);
        }
    }
    let t = std::time::Instant::now();
    eprintln!(
        "[generating the evaluation keys: 1 relinearisation key, {} rotation keys]",
        s.plan.rotations.len()
    );
    let keys = EvalKeys::generate(&s.ctx, &s.sk, &s.plan, &mut OsEntropy);
    let objects: Vec<Vec<u8>> = keys
        .relin
        .iter()
        .chain(keys.galois.values())
        .map(|k| wire::write_switch_key(&s.ctx, k))
        .collect();
    drop(keys);
    let total: usize = objects.iter().map(Vec::len).sum();
    eprintln!("[{:.1} MB in {:.1}s; uploading]", total as f64 / 1e6, t.elapsed().as_secs_f64());
    let list: Vec<Value> = objects
        .iter()
        .map(|b| json!({ "sha256": hex(&Sha256::digest_of(&[b])), "size": b.len() }))
        .collect();
    let set = ask(
        o,
        "POST",
        "/v1/fhe/keys",
        Some(&json!({ "parameter_set": s.ctx.params.name, "objects": list })),
    )?;
    let id = set["id"].as_str().context("the server made no key set")?.to_string();
    let chunk = set["chunk_bytes"].as_u64().unwrap_or(1 << 20).max(1) as usize;
    let t = std::time::Instant::now();
    for (bytes, entry) in objects.iter().zip(&list) {
        let sha = entry["sha256"].as_str().unwrap();
        let mut offset = 0;
        while offset < bytes.len() {
            let end = (offset + chunk).min(bytes.len());
            let path = format!("/v1/fhe/keys/{id}/objects/{sha}?offset={offset}");
            let (status, out) = call(&o.server, o.key.as_deref(), "POST", &path, &bytes[offset..end])?;
            let v: Value = serde_json::from_slice(&out).unwrap_or_default();
            ensure!(
                status == 200,
                "uploading a key: the server answered {status}: {}",
                v.pointer("/error/message").and_then(Value::as_str).unwrap_or("no message")
            );
            offset = v["received"].as_u64().map_or(end, |r| r as usize);
        }
    }
    write_private(&s.record, id.as_bytes())?;
    eprintln!("[key set {id} uploaded in {:.1}s]", t.elapsed().as_secs_f64());
    Ok(id)
}

fn run(o: &Opts) -> Result<()> {
    let prompt = o.prompt.as_deref().context("run needs -p PROMPT")?.as_bytes();
    let s = session(o)?;
    let key = key_set(o, &s)?;
    let t = std::time::Instant::now();
    let inputs = encrypt_prompt(&s.ctx, &s.sk, &s.model, prompt, &mut OsEntropy)?;
    let body = wire::write_container(&inputs.iter().map(|c| wire::write_ciphertext(&s.ctx, c)).collect::<Vec<_>>());
    let t_encrypt = t.elapsed().as_secs_f64();
    let path = format!("/v1/fhe/jobs?model={}&key={key}&parameter_set={}", o.model, s.ctx.params.name);
    let (status, out) = call(&o.server, o.key.as_deref(), "POST", &path, &body)?;
    let job: Value = serde_json::from_slice(&out).unwrap_or_default();
    ensure!(
        status == 202,
        "the server answered {status}: {}",
        job.pointer("/error/message").and_then(Value::as_str).unwrap_or("no message")
    );
    let id = job["id"].as_str().context("the server made no job")?.to_string();
    eprintln!("[job {id}: {:.2} MB sent, encrypted in {t_encrypt:.2}s]", body.len() as f64 / 1e6);
    let job = loop {
        // (The server answers when the job has ended, or after 20 seconds.)
        let j = ask(o, "GET", &format!("/v1/fhe/jobs/{id}?wait=20"), None)?;
        match j["status"].as_str() {
            Some("done") => break j,
            Some("failed") => bail!("the job failed: {}", j["error"].as_str().unwrap_or("?")),
            _ => {}
        }
    };
    let (status, out) = call(&o.server, o.key.as_deref(), "GET", &format!("/v1/fhe/jobs/{id}/output"), &[])?;
    ensure!(status == 200, "fetching the output: the server answered {status}");
    let _ = ask(o, "DELETE", &format!("/v1/fhe/jobs/{id}"), None);
    let t = std::time::Instant::now();
    let parts = wire::read_container(&out)?;
    ensure!(parts.len() == 1, "the output has {} ciphertexts", parts.len());
    let ct = wire::read_ciphertext(&s.ctx, parts[0])?;
    let scores = decrypt_output(&s.ctx, &s.sk, &s.model, &ct)?;
    let t_decrypt = t.elapsed().as_secs_f64();
    let best = argmax(&scores);
    let mut report = json!({
        "model": o.model,
        "parameter_set": s.ctx.params.name,
        "argmax": best,
        "scores": scores,
        "seconds": { "encrypt": t_encrypt, "server": job["seconds"], "decrypt": t_decrypt },
        "bytes": { "request": body.len(), "response": out.len() },
        "stages": job["stages"],
    });
    if o.check {
        let (poly, exact) = (s.model.polynomial(prompt), s.model.exact(prompt));
        let err = |r: &[f64]| scores.iter().zip(r).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        report["check"] = json!({
            "max_error_vs_polynomial_model": err(&poly),
            "max_error_vs_exact_model": err(&exact),
            "argmax_exact_model": argmax(&exact),
            "argmax_agrees": argmax(&exact) == best,
        });
    }
    if o.json {
        println!("{report}");
        return Ok(());
    }
    eprintln!(
        "[server {:.2}s, {:.2} MB received, decrypted in {t_decrypt:.3}s]",
        job["seconds"].as_f64().unwrap_or(0.0),
        out.len() as f64 / 1e6
    );
    let mut top: Vec<usize> = (0..scores.len()).collect();
    top.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let name = |i: usize| -> String {
        match (o.model.as_str(), u8::try_from(i)) {
            ("tiny-attn-v0", Ok(b)) if b.is_ascii_graphic() => format!("byte {i} ({:?})", b as char),
            ("tiny-attn-v0", _) => format!("byte {i}"),
            _ => format!("class {i}"),
        }
    };
    println!("best: {}", name(best));
    for &i in top.iter().take(5) {
        println!("  {:>16}  {:+.4}", name(i), scores[i]);
    }
    if let Some(c) = report.get("check") {
        println!(
            "check: max error {:.2e} against the polynomial model, {:.2e} against the exact model; best score {} the exact model's",
            c["max_error_vs_polynomial_model"].as_f64().unwrap_or(f64::NAN),
            c["max_error_vs_exact_model"].as_f64().unwrap_or(f64::NAN),
            if c["argmax_agrees"] == true { "is" } else { "is NOT" }
        );
    }
    Ok(())
}

fn info(o: &Opts) -> Result<()> {
    let v = ask(o, "GET", "/v1/fhe", None)?;
    if o.json {
        println!("{v}");
        return Ok(());
    }
    println!(
        "{} ({})",
        v["protocol"].as_str().unwrap_or("?"),
        v["experimental"].as_str().unwrap_or("")
    );
    for p in v["parameter_sets"].as_array().into_iter().flatten() {
        println!(
            "parameter set {}: N = {}, {} levels, log2(QP) = {}, security: {}",
            p["id"].as_str().unwrap_or("?"),
            p["n"],
            p["max_level"],
            p["log2_qp"],
            p["security"].as_str().unwrap_or("?")
        );
    }
    for m in v["models"].as_array().into_iter().flatten() {
        println!(
            "model {} with {}: depth {}, {} input ciphertexts of {:.2} MB, output {:.2} MB, evaluation keys {:.1} MB ({} rotations)",
            m["id"].as_str().unwrap_or("?"),
            m["parameter_set"].as_str().unwrap_or("?"),
            m["circuit"]["depth"],
            m["circuit"]["input"]["ciphertexts"],
            m["circuit"]["input"]["bytes_each"].as_f64().unwrap_or(0.0) / 1e6,
            m["circuit"]["output"]["bytes"].as_f64().unwrap_or(0.0) / 1e6,
            m["evaluation_keys"]["bytes"].as_f64().unwrap_or(0.0) / 1e6,
            m["evaluation_keys"]["rotations"].as_array().map_or(0, Vec::len)
        );
    }
    Ok(())
}

pub fn run_cli(args: &[String]) -> Result<()> {
    let mut o = Opts {
        server: "127.0.0.1:8080".into(),
        key: std::env::var("OXINFER_API_KEY").ok().filter(|k| !k.is_empty()),
        model: "tiny-attn-v0".into(),
        params: None,
        key_dir: default_key_dir(),
        prompt: None,
        check: false,
        json: false,
    };
    let mut words: Vec<&str> = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "-h" | "--help" => {
                eprintln!("{USAGE}");
                std::process::exit(2);
            }
            "--server" => o.server = val()?,
            "--api-key" => o.key = Some(val()?),
            "--model" | "-m" => o.model = val()?,
            "--params" => o.params = Some(val()?),
            "--key-dir" => o.key_dir = PathBuf::from(val()?),
            "-p" | "--prompt" => o.prompt = Some(val()?),
            "--check" => o.check = true,
            "--json" => o.json = true,
            w if !w.starts_with('-') => words.push(w),
            _ => bail!("unknown option {a} (oxinfer fhe --help)"),
        }
    }
    match words.as_slice() {
        ["info"] | [] => info(&o),
        ["run"] => run(&o),
        ["keygen"] => {
            let s = session(&o)?;
            let id = key_set(&o, &s)?;
            println!("{id}");
            Ok(())
        }
        ["keys"] => {
            let v = ask(&o, "GET", "/v1/fhe/keys", None)?;
            if o.json {
                println!("{v}");
                return Ok(());
            }
            for k in v["data"].as_array().into_iter().flatten() {
                println!(
                    "{}  {}  {:.1} MB  {} objects  {}",
                    k["id"].as_str().unwrap_or("?"),
                    k["parameter_set"].as_str().unwrap_or("?"),
                    k["bytes"].as_f64().unwrap_or(0.0) / 1e6,
                    k["objects"].as_array().map_or(0, Vec::len),
                    if k["complete"] == true { "complete" } else { "incomplete" }
                );
            }
            Ok(())
        }
        ["delete-keys", id] => {
            ask(&o, "DELETE", &format!("/v1/fhe/keys/{id}"), None)?;
            eprintln!("key set {id} deleted");
            Ok(())
        }
        _ => bail!("unknown command (oxinfer fhe --help)"),
    }
}
