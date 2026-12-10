//! Checks of Qwen3.5 LoRA training (`oxinfer::lora_train::qwen35`, the Qwen3.5 side of
//! `oxinfer lora-train`) on a real checkpoint, on the CPU or on CUDA (`oxinfer::cuda::train`):
//!
//! ```text
//! qwen35_train episodes MODEL PROFILE_DIR DATA.jsonl
//! qwen35_train agree MODEL ADAPTER_DIR [--len N]
//! qwen35_train fd MODEL [--layers A-B] [--targets LIST] [--len N] [--rel F] [--fixed-routing]
//! qwen35_train bench MODEL [--len N] [--targets LIST] [--reps N]
//! qwen35_train generate MODEL DATA.jsonl [--lora DIR] [--max N] [--only-holdout] [--first N] [--multiline]
//! qwen35_train dump MODEL OUT_DIR [--adapter DIR] [--layers A-B] [--targets LIST] [--len N]
//! qwen35_train compare MODEL [--layers A-B] [--targets LIST] [--len N]
//! qwen35_train optim MODEL [--steps N] [--targets LIST] [--len N]
//! ```
//!
//! Every mode but `episodes` takes `--quant bf16|q8|q4`, the precision the weights are loaded with
//! (default bf16), as `oxinfer lora-train --quant`, and `--device cpu|cuda`, where the trainer's
//! passes run (default cpu; `compare` and `optim` always use CUDA).
//!
//! `episodes` writes `episodes.jsonl` and `outcomes.jsonl` for `oxinfer lora-train --profile
//! PROFILE_DIR` from lines `{"id", "prompt", "completion", "reward"}` (reward 1 when absent), the
//! prompt and the completion tokenized apart, as plain text (no chat template).
//! `agree` runs the training forward with a saved adapter and the inference forward with the
//! same adapter attached as `--lora` attaches it, and prints the largest logit difference.
//! `fd` compares the gradient of one episode's loss along each adapted matrix's gradient
//! (a random adapter with `B` nonzero) with a central difference of the loss (`--rel F`: a step
//! moving the loss by about F of itself, default 1e-3; `--fixed-routing`: on a MoE model the
//! shifted passes choose the experts of the unshifted one, as the gradient assumes; without it
//! each line counts the expert choices the two shifted passes changed).
//! `bench` times the forward and backward of one episode of N tokens (half prompt, half
//! completion) and prints tokens per second.
//! `generate` decodes each line's prompt greedily (up to `--max` tokens, stopping at a newline
//! or the end of text) and counts the replies equal to the line's completion; `--only-holdout`
//! keeps the lines `lora-train` holds out (`oxinfer::lora_train::split` at 0.2), `--first N` the
//! first N lines, and `--multiline` replies up to the end of text rather than their first line.
//! `dump` writes what `tools/lora_peft_check.py` compares with PyTorch and peft, for one episode
//! of N tokens (half prompt, half completion): `adapter/` (the folder `--adapter` names, else a
//! random rank-4 adapter with `B` nonzero, as `fd`'s), `grads/` (a PEFT folder of the same keys
//! holding the gradients of the episode's loss with respect to `lora_A` and `lora_B`),
//! `episode.json` (the tokens and the loss), and the logits `[N, vocab]` as little-endian f32:
//! `logits.f32` (the trainer's, with the adapter), `logits_attached.f32` (the inference forward
//! with the folder attached as `--lora` attaches it), `logits_base.f32` (without the adapter).
//! `compare` runs one episode of N tokens (half prompt, half completion; a random rank-4 adapter
//! with `B` nonzero, as `fd`'s) through the CUDA passes and the CPU's, and prints the relative L2
//! error of each gradient tensor, the losses, the logits' largest difference, and whether a second
//! CUDA run gives the same bits. `optim` takes N steps on one episode with the CUDA passes, the
//! optimizer on the device and on the host, and prints the adapters' largest difference.

use anyhow::{Context, Result, bail};
use oxinfer::config::QwenConfig;
use oxinfer::lora_train::qwen35::{Hybrid, Routing};
use oxinfer::lora_train::{Adapter, Episode, Objective, Passes};
use oxinfer::qwen::QwenModel;
use oxinfer::safetensors::ModelFiles;

struct Line {
    id: String,
    prompt: String,
    completion: String,
    reward: f32,
}

fn read_lines(path: &str) -> Result<Vec<Line>> {
    let text = std::fs::read_to_string(path).with_context(|| path.to_string())?;
    let mut out = Vec::new();
    for (i, l) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(l).with_context(|| format!("{path}:{}", i + 1))?;
        let s = |k: &str| v.get(k).and_then(|x| x.as_str()).map(str::to_string);
        out.push(Line {
            id: s("id").unwrap_or_else(|| format!("l{i}")),
            prompt: s("prompt").context("prompt")?,
            completion: s("completion").context("completion")?,
            reward: v.get("reward").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
        });
    }
    Ok(out)
}

/// A deterministic pseudo-random generator (xorshift64).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn parse_layers(s: &str) -> Result<Vec<usize>> {
    if let Some((a, b)) = s.split_once('-') {
        return Ok((a.parse()?..=b.parse()?).collect());
    }
    s.split(',').map(|p| Ok(p.parse()?)).collect()
}

/// A rank-4 adapter (alpha 8) on `targets` of `layers` with `B` uniform in `+-0.01` (a new
/// adapter's `B` is zero, which leaves `A` without gradient).
fn random_adapter(m: &QwenModel, targets: &[String], layers: Option<&[usize]>) -> Result<Adapter> {
    let mut ad = Adapter::new(m, 4, 8.0, targets, layers, 3)?;
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mods: Vec<(usize, String, Vec<f32>, Vec<f32>)> = ad
        .modules()
        .map(|(l, n, a, b)| (l, n.to_string(), a.to_vec(), b.to_vec()))
        .collect();
    for (l, n, a, b) in &mods {
        let b: Vec<f32> = b.iter().map(|_| (rng.unit() - 0.5) * 0.02).collect();
        ad.set_module(*l, n, a, &b)?;
    }
    Ok(ad)
}

/// The CUDA trainer, in builds with the CUDA backend.
#[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
type Gpu<'m, 'a> = oxinfer::cuda::train::CudaHybrid<'m, 'a>;

/// The passes on the CPU or on CUDA (one, made once).
#[allow(clippy::large_enum_variant)]
enum Tr<'m, 'a> {
    Cpu(Hybrid<'m, 'a>),
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    Gpu(Gpu<'m, 'a>),
}

impl<'m, 'a> Tr<'m, 'a> {
    fn new(m: &'m QwenModel<'a>, first: usize, gpu: bool) -> Result<Self> {
        if !gpu {
            return Ok(Tr::Cpu(Hybrid::new(m, first)?));
        }
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
        return Ok(Tr::Gpu(Gpu::new(m)?));
        #[allow(unreachable_code)]
        {
            bail!("--device cuda: this build has no CUDA backend")
        }
    }
    /// MoE routing held for finite differences (CPU only: CUDA refuses MoE models).
    fn routing(&self, mode: Routing) {
        #[allow(irrefutable_let_patterns)]
        if let Tr::Cpu(t) = self {
            t.routing(mode);
        }
    }
    /// The choices that differed from the recorded ones since `Routing::Compare` (CPU only).
    fn routes_changed(&self) -> usize {
        #[allow(irrefutable_let_patterns)]
        if let Tr::Cpu(t) = self { t.routes_changed() } else { 0 }
    }
    fn passes(&self) -> &dyn Passes {
        match self {
            Tr::Cpu(t) => t,
            #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
            Tr::Gpu(t) => t,
        }
    }
    fn logits(&self, ad: Option<&Adapter>, tokens: &[u32]) -> Result<Vec<f32>> {
        match self {
            Tr::Cpu(t) => Ok(t.logits(ad, tokens)),
            #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
            Tr::Gpu(t) => match ad {
                Some(a) => t.logits(Some(&t.upload(a)?), tokens),
                None => t.logits(None, tokens),
            },
        }
    }
}

/// `|a - b| / |b|` over two tensors.
#[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let d: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let n: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (d / n.max(1e-300)).sqrt()
}

/// `compare` and `optim` (CUDA builds).
#[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
fn cuda_modes(mode: &str, m: &QwenModel, ad: Adapter, ep: &Episode, tokens: &[u32], steps: usize) -> Result<()> {
    let obj = Objective::new(4.0);
    let g = Gpu::new(m)?;
    if mode == "optim" {
        let (mut host, mut dev_ad) = (ad.clone(), ad.clone());
        let mut opt = oxinfer::lora_train::AdamW::new(&host, 1e-3, 0.01);
        let mut dev = g.upload(&ad)?;
        for s in 0..steps {
            let mut gr = host.zero_grads();
            let lh = g.episode(Some(&host), ep, obj, Some((&mut gr, 1.0)))?;
            let nh = oxinfer::lora_train::clip_grads(&mut gr, 1.0);
            opt.step(&mut host, &gr);
            let ld = g.accumulate(&dev, ep, obj, 1.0)?;
            let nd = dev.step(1e-3, 0.01, 1.0)?;
            println!("step {s}: loss host {lh:.6} device {ld:.6}, gradient norm host {nh:.5} device {nd:.5}");
        }
        dev.download(&mut dev_ad)?;
        let worst = host
            .modules()
            .zip(dev_ad.modules())
            .flat_map(|((_, _, a, b), (_, _, a2, b2))| a.iter().zip(a2).chain(b.iter().zip(b2)).map(|(x, y)| (x - y).abs()))
            .fold(0f32, f32::max);
        println!("{steps} steps: adapters within {worst:.3e} (host AdamW against the device's)");
        return Ok(());
    }
    let t0 = std::time::Instant::now();
    let mut gg = ad.zero_grads();
    let lg = g.episode(Some(&ad), ep, obj, Some((&mut gg, 1.0)))?;
    eprintln!("CUDA forward and backward {:.2} s", t0.elapsed().as_secs_f64());
    let mut gg2 = ad.zero_grads();
    let lg2 = g.episode(Some(&ad), ep, obj, Some((&mut gg2, 1.0)))?;
    let same = lg == lg2
        && gg.iter().zip(&gg2).all(|(a, b)| {
            a.0.iter()
                .zip(&b.0)
                .chain(a.1.iter().zip(&b.1))
                .all(|(x, y)| x.to_bits() == y.to_bits())
        });
    let logits_g = g.logits(Some(&g.upload(&ad)?), tokens)?;
    drop(g);
    // The CPU trainer of the model's class: Qwen3.5's, or the dense Qwen3 / Llama one.
    let hybrid = oxinfer::lora_train::Family::target_names(m).len() > oxinfer::lora_train::TARGETS.len();
    let (lc, gc, logits_c) = oxinfer::gpu::on_cpu(|| -> Result<_> {
        let t0 = std::time::Instant::now();
        let mut gc = ad.zero_grads();
        let (lc, logits) = if hybrid {
            let c = Hybrid::new(m, ad.first_layer())?;
            (c.episode(Some(&ad), ep, obj, Some((&mut gc, 1.0)))?, c.logits(Some(&ad), tokens))
        } else {
            let c = oxinfer::lora_train::Trainer::new(m, ad.first_layer())?;
            (c.episode(Some(&ad), ep, obj, Some((&mut gc, 1.0)))?, c.logits(Some(&ad), tokens))
        };
        eprintln!("CPU forward and backward (and logits) {:.2} s", t0.elapsed().as_secs_f64());
        Ok((lc, gc, logits))
    })?;
    let mut errs = Vec::new();
    for ((l, name, _, _), (g, c)) in ad.modules().zip(gg.iter().zip(&gc)) {
        for (part, a, b) in [("A", &g.0, &c.0), ("B", &g.1, &c.1)] {
            let e = rel_l2(a, b);
            println!("layer {l} {name} {part}: relative L2 error {e:.3e}");
            errs.push(e);
        }
    }
    errs.sort_by(f64::total_cmp);
    let all_g: Vec<f32> = gg.iter().flat_map(|(a, b)| a.iter().chain(b)).copied().collect();
    let all_c: Vec<f32> = gc.iter().flat_map(|(a, b)| a.iter().chain(b)).copied().collect();
    let md = logits_g.iter().zip(&logits_c).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    println!(
        "{} tensors: relative L2 error median {:.3e}, worst {:.3e}, all together {:.3e}; loss CUDA {lg:.6} CPU {lc:.6}; logits within {md:.3e}; a second CUDA run {}",
        errs.len(),
        errs[errs.len() / 2],
        errs[errs.len() - 1],
        rel_l2(&all_g, &all_c),
        if same { "gives the same bits" } else { "differs" }
    );
    Ok(())
}

#[cfg(not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))))]
fn cuda_modes(_: &str, _: &QwenModel, _: Adapter, _: &Episode, _: &[u32], _: usize) -> Result<()> {
    bail!("compare and optim need a build with the CUDA backend")
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args
        .next()
        .context("usage: qwen35_train episodes|agree|fd|bench|generate|dump|compare|optim MODEL ...")?;
    let model = args.next().context("MODEL")?;
    let rest: Vec<String> = args.collect();
    let opt = |name: &str| rest.iter().position(|a| a == name).and_then(|i| rest.get(i + 1)).cloned();
    let flag = |name: &str| rest.iter().any(|a| a == name);
    let dir = oxinfer::engine::resolve_model(&model, None)?;
    // (A checkpoint without a tokenizer, as tiny test models are, takes pseudo-random token ids.)
    let tok = oxinfer::engine::load_tokenizer(&dir).ok();
    let enc = |s: &str| -> Result<Vec<u32>> {
        let tok = tok.as_ref().context("the checkpoint has no tokenizer")?;
        Ok(tok.encode(s, false).map_err(|e| anyhow::anyhow!("encode: {e}"))?.get_ids().to_vec())
    };
    if mode == "episodes" {
        let out = std::path::PathBuf::from(rest.first().context("PROFILE_DIR")?);
        let lines = read_lines(rest.get(1).context("DATA.jsonl")?)?;
        std::fs::create_dir_all(&out)?;
        let (mut eps, mut outs) = (String::new(), String::new());
        let mut tokens = 0;
        for l in &lines {
            let (p, c) = (enc(&l.prompt)?, enc(&l.completion)?);
            tokens += p.len() + c.len();
            eps += &format!("{}\n", serde_json::json!({"id": l.id, "prompt_tokens": p, "completion_tokens": c}));
            outs += &format!("{}\n", serde_json::json!({"id": l.id, "reward": l.reward, "kind": "dataset"}));
        }
        std::fs::write(out.join("episodes.jsonl"), &eps)?;
        std::fs::write(out.join("outcomes.jsonl"), &outs)?;
        println!("{} episodes ({tokens} tokens) written to {}", lines.len(), out.display());
        return Ok(());
    }
    oxinfer::pool::init(oxinfer::pool::default_threads());
    let gpu = match opt("--device").as_deref() {
        None | Some("cpu") => matches!(mode.as_str(), "compare" | "optim"),
        Some("cuda") => true,
        Some(d) => bail!("--device {d}: expected cpu or cuda"),
    };
    if gpu {
        oxinfer::gpu::ensure(oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda))?;
    }
    let t0 = std::time::Instant::now();
    let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true)?));
    let quant = match opt("--quant") {
        Some(q) => oxinfer::model::Quant::parse(&q).with_context(|| format!("--quant {q}: expected bf16, q8 or q4"))?,
        None => oxinfer::model::Quant::Bf16,
    };
    let load = || QwenModel::load(QwenConfig::load(&dir)?, files, quant);
    let m = load()?;
    eprintln!("loaded in {:.1} s", t0.elapsed().as_secs_f64());
    let len: usize = opt("--len").map(|v| v.parse()).transpose()?.unwrap_or(64);
    let text_tokens = |n: usize| -> Result<Vec<u32>> {
        let text = "The quick brown fox jumps over the lazy dog. Gated DeltaNet layers keep a recurrent state \
                    per head, updated by the delta rule, while every fourth layer attends to all tokens. ";
        let mut t = Vec::new();
        if tok.is_none() {
            let mut rng = Rng(0x2545_F491_4F6C_DD1D);
            return Ok((0..n).map(|_| (rng.next() % m.cfg.vocab_size as u64) as u32).collect());
        }
        while t.len() < n {
            t.extend(enc(text)?);
        }
        t.truncate(n);
        Ok(t)
    };
    let targets: Vec<String> = opt("--targets")
        .unwrap_or_else(|| "q_proj,v_proj,in_proj_qkv,out_proj".into())
        .split(',')
        .map(str::to_string)
        .collect();
    match mode.as_str() {
        "agree" => {
            let ad_dir = std::path::PathBuf::from(rest.first().context("ADAPTER_DIR")?);
            let ad = Adapter::load(&m, &ad_dir)?;
            let tr = Tr::new(&m, 0, gpu)?;
            let t = text_tokens(len)?;
            let ours = tr.logits(Some(&ad), &t)?;
            let base = tr.logits(None, &t)?;
            let mut with = load()?;
            let spec = oxinfer::lora::LoraSpec::parse(ad_dir.to_str().context("path")?)?;
            oxinfer::lora::attach_specs(&mut with, &[spec], &dir, false)?;
            let mut s = with.new_session();
            let hs = with.forward_hidden_mm(&mut s, &t, &[]);
            let theirs = with.logits(&hs, t.len());
            let md = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let scale = theirs.iter().fold(0f32, |a, v| a.max(v.abs()));
            println!(
                "{} tokens: trainer against the model with the adapter attached: max |diff| {:.3e}; the adapter moves the logits by up to {:.3}; logits up to {scale:.2}",
                t.len(),
                md(&ours, &theirs),
                md(&base, &theirs)
            );
        }
        "dump" => {
            let out = std::path::PathBuf::from(rest.first().context("OUT_DIR")?);
            let ad = match opt("--adapter") {
                Some(d) => Adapter::load(&m, std::path::Path::new(&d))?,
                None => {
                    let layers = opt("--layers").map(|s| parse_layers(&s)).transpose()?;
                    random_adapter(&m, &targets, layers.as_deref())?
                }
            };
            let tr = Tr::new(&m, ad.first_layer(), gpu)?;
            let t = text_tokens(len)?;
            let ep = Episode::new("dump", t[..len / 2].to_vec(), t[len / 2..].to_vec(), 1.0);
            let mut g = ad.zero_grads();
            let loss = tr.passes().episode(Some(&ad), &ep, Objective::new(4.0), Some((&mut g, 1.0)))?;
            let base_loss = tr.passes().episode(None, &ep, Objective::new(4.0), None)?;
            ad.save(&m, &out.join("adapter"), &model)?;
            // The gradients in the adapter's own layout: `lora_A` gets dA, `lora_B` dB.
            let mut ga = ad.clone();
            let names: Vec<(usize, &str)> = ad.modules().map(|(l, n, _, _)| (l, n)).collect();
            for ((l, n), (da, dbt)) in names.into_iter().zip(&g) {
                ga.set_module(l, n, da, dbt)?;
            }
            ga.save(&m, &out.join("grads"), &model)?;
            let write = |name: &str, v: &[f32]| -> Result<()> {
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                Ok(std::fs::write(out.join(name), bytes)?)
            };
            write("logits.f32", &tr.logits(Some(&ad), &t)?)?;
            write("logits_base.f32", &tr.logits(None, &t)?)?;
            drop(tr);
            let mut with = load()?;
            let spec = oxinfer::lora::LoraSpec::parse(out.join("adapter").to_str().context("path")?)?;
            oxinfer::lora::attach_specs(&mut with, &[spec], &dir, false)?;
            let mut s = with.new_session();
            let hs = with.forward_hidden_mm(&mut s, &t, &[]);
            write("logits_attached.f32", &with.logits(&hs, t.len()))?;
            let info = serde_json::json!({
                "model": model, "tokens": t, "prompt_len": len / 2, "loss": loss, "base_loss": base_loss,
                "vocab": m.cfg.vocab_size, "rank": ad.rank, "alpha": ad.alpha, "modules": g.len(),
            });
            std::fs::write(out.join("episode.json"), serde_json::to_vec_pretty(&info)?)?;
            println!(
                "{} modules, {len} tokens: loss {loss:.6} (base {base_loss:.6}), written to {}",
                g.len(),
                out.display()
            );
        }
        "fd" => {
            let layers = opt("--layers").map(|s| parse_layers(&s)).transpose()?;
            let ad = random_adapter(&m, &targets, layers.as_deref())?;
            let mods: Vec<(usize, String, Vec<f32>, Vec<f32>)> = ad
                .modules()
                .map(|(l, n, a, b)| (l, n.to_string(), a.to_vec(), b.to_vec()))
                .collect();
            let trn = Tr::new(&m, ad.first_layer(), gpu)?;
            let tr = trn.passes();
            let t = text_tokens(len)?;
            let ep = Episode::new("fd", t[..len / 2].to_vec(), t[len / 2..].to_vec(), 1.0);
            let obj = Objective::new(4.0);
            let mut g = ad.zero_grads();
            let t1 = std::time::Instant::now();
            let loss = tr.episode(Some(&ad), &ep, obj, Some((&mut g, 1.0)))?;
            eprintln!("loss {loss:.6}, forward and backward {:.2} s", t1.elapsed().as_secs_f64());
            // MoE: the shifted passes choose the experts of the unshifted one (`--fixed-routing`),
            // or choose freely and count the choices that differ from it.
            let fixed = flag("--fixed-routing");
            let moe = m.cfg.num_experts.is_some();
            if moe {
                trn.routing(Routing::Record);
                tr.episode(Some(&ad), &ep, obj, None)?;
            }
            let (mut worst, mut sum, mut n) = (0f64, 0f64, 0);
            let rel: f64 = opt("--rel").map(|v| v.parse()).transpose()?.unwrap_or(1e-3);
            for (i, (l, name, a, b)) in mods.iter().enumerate() {
                for part in 0..2 {
                    let base = if part == 0 { a } else { b };
                    let gi = if part == 0 { &g[i].0 } else { &g[i].1 };
                    // Along the matrix's gradient (the largest signal: random directions give
                    // derivatives the f32 loss cannot resolve), a step that moves the loss by
                    // about `--rel` of itself (default 1e-3).
                    let norm = gi.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
                    if norm == 0.0 {
                        continue;
                    }
                    let d: Vec<f32> = gi.iter().map(|x| (*x as f64 / norm) as f32).collect();
                    let analytic = norm;
                    let h = (rel * loss.max(1e-3) / norm) as f32;
                    let shifted = |k: f32| -> Result<(f64, usize)> {
                        let p: Vec<f32> = base.iter().zip(&d).map(|(v, dv)| v + k * h * dv).collect();
                        let mut a2 = ad.clone();
                        if part == 0 {
                            a2.set_module(*l, name, &p, b)?;
                        } else {
                            a2.set_module(*l, name, a, &p)?;
                        }
                        if moe {
                            trn.routing(if fixed { Routing::Replay } else { Routing::Compare });
                        }
                        let l = tr.episode(Some(&a2), &ep, obj, None)?;
                        Ok((l, trn.routes_changed()))
                    };
                    let ((lp, cp), (lm, cm)) = (shifted(1.0)?, shifted(-1.0)?);
                    let fd = (lp - lm) / (2.0 * h as f64);
                    let err = (fd - analytic).abs() / fd.abs().max(analytic.abs()).max(1e-12);
                    worst = worst.max(err);
                    sum += err;
                    n += 1;
                    let flips = if moe && !fixed {
                        format!(" (expert choices changed: {cp} / {cm})")
                    } else {
                        String::new()
                    };
                    println!(
                        "layer {l} {name} {}: analytic {analytic:+.6e} finite difference {fd:+.6e} relative error {err:.2e}{flips}",
                        if part == 0 { "A" } else { "B" }
                    );
                }
            }
            println!(
                "{n} directional derivatives: relative error mean {:.2e}, worst {worst:.2e}",
                sum / n as f64
            );
        }
        "bench" => {
            let reps: usize = opt("--reps").map(|v| v.parse()).transpose()?.unwrap_or(3);
            let ad = Adapter::new(&m, 8, 16.0, &targets, None, 3)?;
            let t1 = std::time::Instant::now();
            let tr = Tr::new(&m, ad.first_layer(), gpu)?;
            let tr = tr.passes();
            eprintln!("{} in {:.1} s", tr.describe(), t1.elapsed().as_secs_f64());
            let t = text_tokens(len + 1)?;
            let ep = Episode::new("b", t[..len / 2].to_vec(), t[len / 2..].to_vec(), 1.0);
            let obj = Objective::new(4.0);
            for r in 0..reps {
                let t1 = std::time::Instant::now();
                let _ = tr.episode(Some(&ad), &ep, obj, None)?;
                let fwd = t1.elapsed().as_secs_f64();
                let mut g = ad.zero_grads();
                let t1 = std::time::Instant::now();
                let _ = tr.episode(Some(&ad), &ep, obj, Some((&mut g, 1.0)))?;
                let both = t1.elapsed().as_secs_f64();
                println!(
                    "rep {r}: {len} tokens, loss only {fwd:.2} s ({:.0} tok/s), with the backward {both:.2} s ({:.0} tok/s)",
                    len as f64 / fwd,
                    len as f64 / both
                );
            }
            // Linux: the process's peak resident set (`VmHWM`).
            let hwm = std::fs::read_to_string("/proc/self/status").ok().and_then(|s| {
                let l = s.lines().find(|l| l.starts_with("VmHWM:"))?.to_string();
                l.split_whitespace().nth(1)?.parse::<f64>().ok()
            });
            if let Some(kb) = hwm {
                println!("peak resident memory {:.2} GB", kb / 1e6);
            }
        }
        "compare" | "optim" => {
            let layers = opt("--layers").map(|s| parse_layers(&s)).transpose()?;
            let ad = random_adapter(&m, &targets, layers.as_deref())?;
            let t = text_tokens(len)?;
            let ep = Episode::new("cmp", t[..len / 2].to_vec(), t[len / 2..].to_vec(), 1.0);
            let steps: usize = opt("--steps").map(|v| v.parse()).transpose()?.unwrap_or(5);
            cuda_modes(&mode, &m, ad, &ep, &t, steps)?;
        }
        "generate" => {
            let mut lines = read_lines(rest.first().context("DATA.jsonl")?)?;
            if flag("--only-holdout") {
                let eps: Vec<Episode> = lines.iter().map(|l| Episode::new(l.id.clone(), vec![0], vec![0], 1.0)).collect();
                let (_, hold) = oxinfer::lora_train::split(eps, 0.2);
                lines.retain(|l| hold.iter().any(|e| e.id == l.id));
            }
            let mut m = m;
            if let Some(ad) = opt("--lora") {
                let spec = oxinfer::lora::LoraSpec::parse(&ad)?;
                oxinfer::lora::attach_specs(&mut m, &[spec], &dir, false)?;
            }
            if let Some(n) = opt("--first") {
                lines.truncate(n.parse()?);
            }
            let max: usize = opt("--max").map(|v| v.parse()).transpose()?.unwrap_or(48);
            let multi = flag("--multiline");
            let stop = |s: &str| (!multi && s.contains('\n')) || s.contains("<|endoftext|>");
            // The reply: up to the end of text, or its first line.
            let cut = |s: &str| -> String {
                let s = s.split("<|endoftext|>").next().unwrap_or("");
                if multi {
                    s.to_string()
                } else {
                    s.split('\n').next().unwrap_or("").to_string()
                }
            };
            let mut exact = 0;
            for l in &lines {
                let mut s = m.new_session();
                let p = enc(&l.prompt)?;
                let mut logits = m.forward(&mut s, &p);
                let mut out = Vec::new();
                let mut text = String::new();
                while out.len() < max {
                    let next = oxinfer::sampler::argmax(&logits);
                    out.push(next);
                    text = tok
                        .as_ref()
                        .context("the checkpoint has no tokenizer")?
                        .decode(&out, false)
                        .map_err(|e| anyhow::anyhow!("decode: {e}"))?;
                    if stop(&text) {
                        break;
                    }
                    logits = m.forward(&mut s, &[next]);
                }
                let (reply, want) = (cut(&text), cut(&l.completion));
                let ok = reply.trim() == want.trim();
                exact += ok as usize;
                println!("{} [{}] {:?} -> {:?}", l.id, if ok { "=" } else { " " }, l.prompt, reply);
            }
            println!("{exact} of {} replies equal to the expected completion", lines.len());
        }
        _ => bail!("unknown mode {mode}"),
    }
    Ok(())
}
