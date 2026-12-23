//! Checks a DSpark draft against a reference (`tools/ref_dspark.py` for Mistral Large 4,
//! `tools/ref_dspark_ds4.py` for DeepSeek V4, `tools/ref_dspark_ds41.py` for DeepSeek V4.1,
//! `tools/ref_dspark_hf.py` for Qwen / Gemma 4,
//! `tools/ref_dspine.py` for DSpine drafts) and
//! measures its acceptance:
//!
//! ```text
//! dspark_check MODEL DRAFT PROMPT OUT_DIR [--k N] [--cpu] [--raw] [--gen N] [--draft-device cpu|gpu] [--bench N]
//!     [--quant Q] [--think] [--fast] [--drift]
//! dspark_check MODEL DRAFT --load [--dump]
//! ```
//!
//! `--load` only opens the draft for the target `MODEL` (both mapped, the target's header
//! alone read), to try the loader on a real file, even one whose tensor data was not downloaded,
//! and prints where each GGUF header ends, the draft's shape and the tensors the loader did not
//! read (any family with DSpark drafts); `--dump` first prints the draft's GGUF metadata and
//! tensor table.
//!
//! Runs the chat-formatted `PROMPT` (as is with `--raw`; `--think` turns thinking on for Qwen
//! and Gemma 4) through the target, takes its greedy next token as the anchor, and writes to
//! `OUT_DIR` the target features of the prompt positions (`feats.f32`), the draft's logits for
//! `k` slots chained greedily (`logits.f32`) and `meta.json`. With `--gen N` it then decodes N
//! tokens greedily with and without DSpark and checks that both give the same tokens (the
//! environment's `DSPARK_P_MIN`, `DSPARK_CONF_MIN` and `DSPARK_FIXED=1` set the DSpark options).
//! `--draft-device` says where the draft's matmuls run (default: the GPU when there is one).
//! `--bench N` times N draft passes and injections of 3 positions on the CPU and on the GPU,
//! alternating. `--fast` runs the DSpark decoding of `--gen` with fast verification
//! (`DsparkOptions::fast_verify`); `--drift` (with `--gen`) then also feeds the plain greedy
//! output through 8-token verification passes, exact and fast (each in its own session, so the
//! fast one keeps its own keys and values as fast decoding would), and reports how the fast
//! logits differ from the exact ones (largest difference, KL divergence, top-1 changes).

use anyhow::{Context, Result, bail};
use oxinfer::chat::ChatFormat;
use oxinfer::dspark::{Backbone, Dspark, DsparkDecoder, DsparkOptions, Target};
use oxinfer::generate::{self, Flow};
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;
use oxinfer::sampler::{Sampler, argmax};
use oxinfer::tokenizer::Tokenizer;
use std::path::{Path, PathBuf};

fn write_f32(path: &Path, v: &[f32]) -> Result<()> {
    std::fs::write(path, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    Ok(())
}

fn env_f32(k: &str) -> f32 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(0.0)
}

struct Opts {
    out: PathBuf,
    k: Option<usize>,
    gen_n: usize,
    device: Option<bool>,
    bench: usize,
    stop: Vec<u32>,
    fast: bool,
    drift: bool,
}

/// KL divergence of softmax(b) from softmax(a) (a the reference) and the largest |a - b|.
fn kl_maxdiff(a: &[f32], b: &[f32]) -> (f64, f32) {
    let lse = |v: &[f32]| {
        let m = v.iter().fold(f32::NEG_INFINITY, |a, &x| a.max(x)) as f64;
        m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
    };
    let (la, lb) = (lse(a), lse(b));
    let mut kl = 0f64;
    let mut dmax = 0f32;
    for (&x, &y) in a.iter().zip(b) {
        let pa = (x as f64 - la).exp();
        kl += pa * ((x as f64 - la) - (y as f64 - lb));
        dmax = dmax.max((x - y).abs());
    }
    (kl.max(0.0), dmax)
}

fn check<M: Target<Sess: Clone>>(m: &M, d: &Dspark, tok: &Tokenizer, ids: &[u32], o: &Opts) -> Result<()> {
    // Default: the whole block for Qwen / Gemma 4 drafts, 3 for the others.
    let gqa = matches!(d.cfg.backbone, Backbone::Gqa(_));
    let k = o.k.unwrap_or(if gqa { usize::MAX } else { 3 }).min(d.cfg.max_draft());
    let mut dec = DsparkDecoder::new(m, d, {
        let mut v = DsparkOptions::default();
        v.draft_tokens = k;
        v.device = o.device;
        // The check compares against one-token forwards bit for bit.
        v.fast_verify = false;
        v.fast_draft = false;
        v
    });
    let t0 = std::time::Instant::now();
    let logits = dec.prefill(ids, 256);
    let anchor = argmax(&logits);
    eprintln!(
        "[prefill {:.2}s, anchor {anchor} {:?}]",
        t0.elapsed().as_secs_f64(),
        tok.decode(&[anchor], false)
    );
    let (dl, drafts, conf) = d.draft_logits_conf(m, dec.draft_session_mut(), anchor, k);
    eprintln!("[drafts {drafts:?} = {:?}, confidence {conf:?}]", tok.decode(&drafts, false));
    // The features of the prompt positions, recomputed (same kernels, so the same values).
    let mut s = m.new_session();
    let mut feats = Vec::new();
    let mut all = Vec::new();
    for c in ids.chunks(256) {
        m.forward_feats(&mut s, c, &[], &d.cfg.target_layers, &mut feats);
        all.extend_from_slice(&feats);
    }
    std::fs::create_dir_all(&o.out)?;
    write_f32(&o.out.join("feats.f32"), &all)?;
    write_f32(&o.out.join("logits.f32"), &dl)?;
    // DSpine drafts: what `tools/ref_dspine.py` needs of the target, the embeddings of the anchor
    // and of the mask token and the LM head rows of every slot's candidates (the entries of the
    // slot's row the refinement kept), in slot order.
    if let (Some(b), oxinfer::dspark::MaskEmbed::Token(mask)) = (&d.cfg.bridge, d.cfg.mask) {
        let (h, v) = (m.hidden_size(), m.vocab_size());
        let mut emb = vec![0f32; 2 * h];
        m.embed_row(anchor, &mut emb[..h]);
        m.embed_row(mask, &mut emb[h..]);
        write_f32(&o.out.join("embed_rows.f32"), &emb)?;
        let cand: Vec<u32> = dl
            .chunks(v)
            .flat_map(|row| (0..v as u32).filter(|&t| row[t as usize].is_finite()))
            .collect();
        if cand.len() != drafts.len() * b.top_k {
            bail!("{} candidates for {} slots of {}", cand.len(), drafts.len(), b.top_k);
        }
        let mut rows = vec![0f32; cand.len() * h];
        if !m.head_rows(&cand, &mut rows) {
            bail!("the target cannot read LM head rows");
        }
        write_f32(&o.out.join("head_rows.f32"), &rows)?;
    }
    let meta = serde_json::json!({"n": ids.len(), "anchor": anchor, "k": drafts.len(), "drafts": drafts, "ids": ids, "conf": conf});
    std::fs::write(o.out.join("meta.json"), meta.to_string())?;

    if o.bench > 0 {
        // Draft passes and injections of the last 3 positions' features, CPU and GPU in turn.
        let nf = all.len() / ids.len();
        let rows = &all[all.len() - 3 * nf..];
        let mut times = [[Vec::new(), Vec::new()], [Vec::new(), Vec::new()]];
        for i in 0..2 * o.bench {
            let gpu = i % 2 == 1;
            d.set_device(gpu);
            let mut ds = dec.draft_session().clone();
            let t = std::time::Instant::now();
            let (l, _) = d.draft_logits(m, &mut ds, anchor, k);
            times[gpu as usize][0].push(t.elapsed().as_secs_f64() * 1e3);
            std::hint::black_box(l);
            let t = std::time::Instant::now();
            d.inject(&mut ds, rows, 3);
            times[gpu as usize][1].push(t.elapsed().as_secs_f64() * 1e3);
        }
        for (dev, t) in ["cpu", "gpu"].iter().zip(&mut times) {
            for v in t.iter_mut() {
                v.sort_by(f64::total_cmp);
            }
            println!(
                "bench {dev}: draft pass median {:.1} ms (min {:.1}), inject 3 median {:.1} ms (min {:.1})",
                t[0][t[0].len() / 2],
                t[0][0],
                t[1][t[1].len() / 2],
                t[1][0]
            );
        }
        d.set_device(
            o.device
                .unwrap_or(oxinfer::dspark::DEVICE_BY_DEFAULT && oxinfer::gpu::active().is_some()),
        );
    }

    if o.gen_n > 0 {
        let mut plain_s = m.new_session();
        let lg = generate::prefill(m, &mut plain_s, ids, 256, &[]);
        let lg = m.logits(&lg[lg.len() - m.hidden_size()..], 1);
        let mut sp = Sampler::new(0.0, 0, 1.0, 1);
        let t1 = std::time::Instant::now();
        let plain = generate::decode(m, &mut plain_s, lg, &mut sp, &o.stop, o.gen_n, &mut |_| Flow::Continue);
        let plain_secs = t1.elapsed().as_secs_f64();
        let mut dec = DsparkDecoder::new(m, d, {
            let mut v = DsparkOptions::default();
            v.draft_tokens = k;
            v.stop = o.stop.clone();
            v.device = o.device;
            v.p_min = env_f32("DSPARK_P_MIN");
            v.conf_min = env_f32("DSPARK_CONF_MIN");
            v.cost_aware = gqa && std::env::var_os("DSPARK_FIXED").is_none();
            v.fast_verify = o.fast;
            v.fast_draft = true;
            v
        });
        let lg = dec.prefill(ids, 256);
        let t2 = std::time::Instant::now();
        let spec = generate::decode_rounds(&mut dec, &lg, &mut sp, &o.stop, o.gen_n, &mut |_| Flow::Continue);
        let spec_secs = t2.elapsed().as_secs_f64();
        let st = &dec.stats;
        println!(
            "plain {} tok {:.2} tok/s | dspark {} tok {:.2} tok/s, {} rounds, {:.2} tok/round, accepted {}/{} per-round {:?}, draft {:.2}s verify {:.2}s | same tokens: {}",
            plain.tokens.len(),
            plain.tokens.len() as f64 / plain_secs,
            spec.tokens.len(),
            spec.tokens.len() as f64 / spec_secs,
            st.rounds,
            st.tokens_per_round(),
            st.accepted,
            st.drafted,
            st.per_round,
            st.draft_secs,
            st.verify_secs,
            plain.tokens == spec.tokens
        );
        if plain.tokens != spec.tokens {
            let i = plain.tokens.iter().zip(&spec.tokens).position(|(a, b)| a != b);
            println!("first difference at {i:?}");
            println!("plain: {:?}", tok.decode(&plain.tokens, false));
        }
        println!("{:?}", tok.decode(&spec.tokens, false));
        if o.drift {
            let layers = d.cfg.target_layers.clone();
            let (mut se, mut sf) = (m.new_session(), m.new_session());
            generate::prefill(m, &mut se, ids, 256, &[]);
            generate::prefill(m, &mut sf, ids, 256, &[]);
            let v = m.vocab_size();
            let mut feats = Vec::new();
            let (mut n, mut flips, mut ties) = (0usize, 0usize, 0usize);
            let (mut kl_sum, mut kl_max, mut d_sum, mut d_max) = (0f64, 0f64, 0f64, 0f32);
            for chunk in plain.tokens.chunks(8).filter(|c| c.len() > 1) {
                let le = m.forward_verify(&mut se, chunk, &layers, &mut feats, false);
                let lf = m.forward_verify(&mut sf, chunk, &layers, &mut feats, true);
                for j in 0..chunk.len() {
                    let (a, b) = (&le[j * v..(j + 1) * v], &lf[j * v..(j + 1) * v]);
                    let (kl, dm) = kl_maxdiff(a, b);
                    n += 1;
                    kl_sum += kl;
                    kl_max = kl_max.max(kl);
                    d_sum += dm as f64;
                    d_max = d_max.max(dm);
                    let (ta, tb) = (argmax(a) as usize, argmax(b) as usize);
                    flips += (ta != tb) as usize;
                    // A near-tie: the exact top-2 margin is within the largest difference.
                    let top = a[ta];
                    let second = a
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| i != ta)
                        .fold(f32::NEG_INFINITY, |m, (_, &x)| m.max(x));
                    ties += (top - second <= dm) as usize;
                }
            }
            println!(
                "drift over {n} positions (8-token passes, fast vs exact): max |logit diff| mean {:.2e} max {:.2e}, KL mean {:.2e} max {:.2e}, top-1 changed at {flips}, exact top-2 margin within the difference at {ties}",
                d_sum / n.max(1) as f64,
                d_max,
                kl_sum / n.max(1) as f64,
                kl_max
            );
        }
    }
    Ok(())
}

/// Where the header of GGUF file `p` ends (the first byte of tensor data) and its size: a copy
/// of a file's first bytes holds the whole header and tensor table when it reaches this far.
fn header_end(p: &Path) -> Result<(usize, u64)> {
    let h = oxinfer::gguf::read_header(p)?;
    let end = h.tensors.iter().map(|t| t.start).min().unwrap_or(0);
    Ok((end, std::fs::metadata(p)?.len()))
}

/// `--load`: opens the draft at `draft_spec` for the target `model` (its config alone: DeepSeek
/// V4 / V4.1, Mistral Large 4, Inkling-2, GLM-5.3 / GLM-5.4, Qwen or Gemma 4), and says what the
/// loader read.
fn load_only(model: &str, draft_spec: &str, dump: bool) -> Result<()> {
    let dir = oxinfer::engine::resolve_model(model, None)?;
    let draft_path = oxinfer::engine::resolve_model(draft_spec, None)?;
    if dump && oxinfer::gguf::is_gguf(&draft_path) {
        let h = oxinfer::gguf::read_header(&draft_path)?;
        for (k, v) in &h.meta {
            match v {
                oxinfer::gguf::Value::Array(a) if a.len() > 16 => println!("meta: {k} = [{} values]", a.len()),
                v => println!("meta: {k} = {}", format!("{v:?}").chars().take(200).collect::<String>()),
            }
        }
        for t in &h.tensors {
            println!("tensor: {} {:?} type {}", t.name, t.ne, t.ggml_type);
        }
    }
    let mut ggufs = Vec::new();
    if oxinfer::gguf::is_gguf(&dir) {
        ggufs.extend(oxinfer::gguf::split_files(&dir)?);
    }
    if oxinfer::gguf::is_gguf(&draft_path) {
        ggufs.push(draft_path.clone());
    }
    for p in &ggufs {
        let (end, len) = header_end(p)?;
        println!(
            "header: {} ends at byte {end} of {len}",
            p.file_name().map(|n| n.to_string_lossy()).unwrap_or_default()
        );
    }
    // What the downloader reads to tell a draft its model uses by default when no name says
    // so (`hf::gguf_draft`): the metadata in the file's first megabyte.
    if oxinfer::gguf::is_gguf(&draft_path) {
        use std::io::Read;
        let mut head = Vec::new();
        std::fs::File::open(&draft_path)?.take(1 << 20).read_to_end(&mut head)?;
        let (h, whole) = oxinfer::gguf::parse_meta_prefix(&head)?;
        println!(
            "first MiB: {} metadata pairs ({}), a draft used by default by its header: {}",
            h.meta.len(),
            if whole { "all" } else { "the first ones" },
            oxinfer::dspark::default_by_header(&h)
        );
    }
    let mt = oxinfer::config::model_type(&dir)?;
    // (hidden size, vocabulary, layers whose streams a draft may read)
    let (hidden, vocab, layers) = if mt == "deepseek_v4" || mt == "deepseek_v41" {
        let c = oxinfer::config::DeepSeek4Config::load(&dir)?;
        (c.hidden_size, c.vocab_size, c.num_hidden_layers)
    } else if mt.starts_with("mistral_large4") {
        let c = oxinfer::config::Mistral4Config::load(&dir)?;
        (c.hidden_size, c.vocab_size, c.num_hidden_layers)
    } else if oxinfer::inkling::is_model_type(&mt) {
        let c = oxinfer::inkling::Inkling2Config::load(&dir)?;
        (c.hidden_size, c.vocab_size, c.steps().len() + 1)
    } else if oxinfer::glm5::is_model_type(&mt) {
        // (GLM-5.4: the slots, its looped layers once per cycle.)
        let c = oxinfer::glm5::Glm5Config::load(&dir)?;
        (c.hidden_size, c.vocab_size, c.slots())
    } else if mt.starts_with("gemma") {
        let c = oxinfer::config::TextConfig::load(&dir)?;
        (c.hidden_size, c.vocab_size, c.num_hidden_layers)
    } else {
        let c = oxinfer::config::QwenConfig::load(&dir)?;
        (c.hidden_size, c.vocab_size, c.num_hidden_layers)
    };
    println!("target: {mt}, hidden {hidden}, vocabulary {vocab}, {layers} layers");
    let dfiles = ModelFiles::open(&draft_path, false)?;
    let d = Dspark::load(&draft_path, &dfiles, hidden, vocab, Quant::Bf16)?;
    d.check_layers(layers)?;
    let c = &d.cfg;
    let stages = match &c.backbone {
        Backbone::Ds4(ds) => format!(
            "{} experts (top {}), one-pass hyper-connections: {}, norm epsilon {:e}",
            ds.n_routed_experts, ds.num_experts_per_tok, ds.v41, ds.rms_norm_eps
        ),
        Backbone::Mla { lat, dn, dr, vd } => format!("MLA attention (latent {lat}, key {dn}+{dr}, value {vd})"),
        Backbone::Gqa(g) => format!("grouped-query attention ({} key heads of {})", g.n_kv, g.head_dim),
        _ => "another backbone".to_string(),
    };
    let unread = dfiles.unread();
    println!(
        "loaded: {} stages of {}, {stages}, window {:?}, block {} ({} drafts), target layers {:?} of {layers}, mask {:?}, {:.2} GB read per draft pass, {} tensors of {} read, {:.1} GB",
        c.n_layers,
        c.hidden,
        c.windows.first(),
        c.block_size,
        c.max_draft(),
        c.target_layers,
        c.mask,
        d.pass_bytes() as f64 / 1e9,
        dfiles.names().count() - unread.len(),
        dfiles.names().count(),
        dfiles.total_bytes() as f64 / 1e9
    );
    if !unread.is_empty() {
        println!("not read: {unread:?}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let usage = "usage: dspark_check MODEL DRAFT PROMPT OUT_DIR [--k N] [--cpu] [--raw] [--gen N] [--draft-device cpu|gpu] [--bench N] \
                 [--quant Q] [--think] [--fast] [--drift]";
    let mut args = std::env::args().skip(1);
    let model = args.next().context(usage)?;
    let draft_spec = args.next().context(usage)?;
    let prompt = args.next().context(usage)?;
    if prompt == "--load" {
        return load_only(&model, &draft_spec, args.next().as_deref() == Some("--dump"));
    }
    let out = PathBuf::from(args.next().context(usage)?);
    let (mut k, mut cpu, mut raw, mut gen_n, mut device, mut bench) = (None, false, false, 0usize, None, 0usize);
    let (mut quant, mut think, mut fast, mut drift) = (Quant::Bf16, false, false, false);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--k" => k = Some(args.next().context("--k N")?.parse()?),
            "--cpu" => cpu = true,
            "--raw" => raw = true,
            "--think" => think = true,
            "--fast" => fast = true,
            "--drift" => drift = true,
            "--gen" => gen_n = args.next().context("--gen N")?.parse()?,
            "--draft-device" => device = Some(args.next().context("--draft-device cpu|gpu")? == "gpu"),
            "--bench" => bench = args.next().context("--bench N")?.parse()?,
            "--quant" => quant = Quant::parse(&args.next().context("--quant Q")?).context("bad --quant")?,
            other => bail!("unknown argument {other}"),
        }
    }
    let dev = if cpu {
        oxinfer::platform::DevicePref::Cpu
    } else {
        oxinfer::platform::DevicePref::Auto
    };
    oxinfer::gpu::init(&oxinfer::platform::detect(), dev)?;
    let dir = oxinfer::engine::resolve_model(&model, None)?;
    let draft_path = oxinfer::engine::resolve_model(&draft_spec, None)?;
    let big = oxinfer::mistral4::too_big(oxinfer::safetensors::checkpoint_bytes(&dir));
    let files = ModelFiles::open(&dir, !big)?;
    // (Mapped beside a streamed target, as the CLI opens it: a pass reads few of its experts.)
    let dfiles = ModelFiles::open(&draft_path, !big)?;
    let tok = oxinfer::engine::load_tokenizer(&dir)?;
    let eos = oxinfer::config::load_eos_ids(&dir);
    let encode = |text: String| -> Result<Vec<u32>> { Ok(tok.encode(text, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec()) };
    let mt = oxinfer::config::model_type(&dir)?;
    let fmt: &dyn ChatFormat = if mt == "deepseek_v4" {
        &oxinfer::chat::DeepSeekChat
    } else if mt == "deepseek_v41" {
        &oxinfer::chat::DeepSeek41Chat
    } else if mt.starts_with("mistral_large4") {
        &oxinfer::chat::MistralChat
    } else if mt.starts_with("gemma") {
        oxinfer::chat::GemmaChat::for_model(&dir)
    } else {
        oxinfer::chat::QwenChat::for_model(&dir)
    };
    let ids = encode(if raw {
        prompt.clone()
    } else {
        fmt.first_turn(None, think, &[], &prompt)
    })?;
    let o = Opts {
        out,
        k,
        gen_n,
        device,
        bench,
        stop: oxinfer::chat::with_turn_end(fmt, &tok, eos),
        fast,
        drift,
    };
    if mt == "deepseek_v4" || mt == "deepseek_v41" {
        let cfg = oxinfer::config::DeepSeek4Config::load(&dir)?;
        let mut m = oxinfer::deepseek4::DeepSeek4Model::load(cfg, &files, quant)?;
        let streamer = if big {
            Some(oxinfer::stream::attach_deepseek4(
                &mut m,
                &files,
                oxinfer::deepseek4::default_stream(),
            )?)
        } else {
            None
        };
        let d = Dspark::load(&draft_path, &dfiles, m.cfg.hidden_size, m.cfg.vocab_size, quant)?;
        eprintln!("[prompt: {} tokens; draft {:?}]", ids.len(), d.cfg.target_layers);
        let r = check(&m, &d, &tok, &ids, &o);
        m.set_stream(None);
        drop(streamer);
        return r;
    }
    if mt.starts_with("mistral_large4") {
        let cfg = oxinfer::config::Mistral4Config::load(&dir)?;
        let mut m = oxinfer::mistral4::Mistral4Model::load(cfg, &files, quant)?;
        let streamer = if big {
            Some(oxinfer::stream::attach_mistral4(
                &mut m,
                &files,
                oxinfer::mistral4::default_stream(),
            )?)
        } else {
            None
        };
        let d = Dspark::load(&draft_path, &dfiles, m.cfg.hidden_size, m.cfg.vocab_size, quant)?;
        eprintln!("[prompt: {} tokens; draft {:?}]", ids.len(), d.cfg);
        let r = check(&m, &d, &tok, &ids, &o);
        m.set_stream(None);
        drop(streamer);
        return r;
    }
    if mt.starts_with("gemma") {
        let m = oxinfer::model::Model::load(oxinfer::config::TextConfig::load(&dir)?, &files, quant)?;
        let d = Dspark::load(&draft_path, &dfiles, m.cfg.hidden_size, m.cfg.vocab_size, quant)?;
        eprintln!("[prompt: {} tokens; draft {:?}]", ids.len(), d.cfg);
        return check(&m, &d, &tok, &ids, &o);
    }
    let m = oxinfer::qwen::QwenModel::load(oxinfer::config::QwenConfig::load(&dir)?, &files, quant)?;
    let d = Dspark::load(&draft_path, &dfiles, m.cfg.hidden_size, m.cfg.vocab_size, quant)?;
    eprintln!("[prompt: {} tokens; draft {:?}]", ids.len(), d.cfg);
    check(&m, &d, &tok, &ids, &o)
}
