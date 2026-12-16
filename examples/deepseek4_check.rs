//! Compares a DeepSeek V4, V4.1 or ERNIE 5.5 checkpoint run by oxinfer with reference outputs (as
//! written by `tools/ref_deepseek4.py` / `tools/ref_deepseek41.py` / `tools/ref_ernie55.py`: `ids`
//! (I64), `logits` `[n, vocab]` at
//! every prompt position, and optionally `gen` (I64, greedy tokens) with `decode_logits`
//! `[len(gen), vocab]`, the logits after feeding each of them one at a time; for V4.1 also
//! `image_at` / `image_embeds`, an image span of the prompt as the reference embeds it (with
//! `image_rgb`, the picture's pixels, oxinfer preprocesses and embeds it with its own tower, and
//! the reference's embeddings are only compared with); for ERNIE
//! 5.5 also `mtp_logits` `[n - 1, vocab]`, the MTP layer over the prompt, and `draft` /
//! `draft_logits`, a chain of its drafts after the prompt):
//!
//! ```text
//! deepseek4_check MODEL REF.safetensors [--chunk N] [--cpu] [--mmap]
//! deepseek4_check MODEL --load [TEXT...]
//! deepseek4_check MODEL --greedy TEXT|@IDS_FILE N_GEN OUT.bin [--cpu] [--no-stream] [--ids-out FILE] [--all]
//! ```
//!
//! `--greedy` is the counterpart of `tools/llama_logits_dump.cpp` on a real checkpoint (same
//! output, compared by `qwen_greedy_dump --compare`): the prompt (raw text, tokenized without a
//! template, or `@file` of whitespace-separated ids) prefilled as the CLI does, then `N_GEN`
//! greedy tokens one at a time, writing the f32 logits after the prompt and after each of them.
//! A checkpoint larger than most of RAM is streamed as the CLI streams it. `--all` writes a row
//! for every position of the prompt's last prefill chunk (the whole prompt of a streamed model up
//! to 2048 tokens), not only the last: with `qwen_greedy_dump --kl`, a run's steps against a
//! float pass (`--cpu`, `OXINFER_PREFILL_GEMM=f32`) over its prompt and its own tokens.
//!
//! `--ppl TEXT_FILE N_CTX N_CHUNKS` (GGUF) is `llama-perplexity -c N_CTX --chunks N_CHUNKS` on the
//! same text: the text tokenized (after a BOS if the header adds one), cut into chunks of `N_CTX`
//! tokens, each run from an empty context (its first token replaced by that BOS), the second half
//! of each chunk scored; `--ids-out` writes the token ids. A chunk runs in passes of `--chunk`
//! tokens (default 256; the whole chunk when the model is streamed), with the prefill kernels of
//! a prompt (`OXINFER_PREFILL_GEMM` picks others). `--bos` puts the BOS in whatever the header
//! says (llama-perplexity: `--override-kv tokenizer.ggml.add_bos_token=bool:true`), `--skip N`
//! starts at chunk N + 1. Each line: the chunk, the perplexity so far, the chunk's own.
//!
//! `--layers TEXT|@IDS_FILE OUT.bin` prefills the prompt in one pass and writes the mean of the
//! residual copies entering every layer and leaving the last one (f32, `[tokens, layers + 1,
//! hidden]`), then the logits after the prompt: to find where two kernels (`--cpu`,
//! `OXINFER_PREFILL_GEMM`) part.
//!
//! `--split K` (with `--greedy` or `--layers`) runs the first K tokens of the prompt as the
//! prefill and the rest one token at a time, as decoding would have run them: the same prefix
//! through passes and steps, to compare the two paths.
//!
//! Prints, for the prefill (in chunks of N tokens, default the whole prompt) and for the
//! token-by-token decode, the largest logit difference, the mean KL divergence and the agreement
//! of the top token. With an MTP layer (ERNIE 5.5), `--mtp N` then decodes N tokens greedily with
//! its drafts (`--drafts K` per round, default 3) and compares them with plain greedy decoding.

use anyhow::{Context, Result};
use oxinfer::deepseek4::DeepSeek4Model;
use oxinfer::safetensors::{ModelFiles, SafeTensors};
use std::path::Path;

/// The CLI's allocator (large buffers on transparent huge pages, Linux), so the tool measures
/// what the CLI runs.
#[cfg(target_os = "linux")]
#[global_allocator]
static ALLOC: oxinfer::huge_alloc::HugeAlloc = oxinfer::huge_alloc::HugeAlloc;

fn i64s(st: &SafeTensors, name: &str) -> Result<Vec<u32>> {
    Ok(st
        .bytes(name)?
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c) as u32)
        .collect())
}

fn f32s(st: &SafeTensors, name: &str) -> Result<Vec<f32>> {
    Ok(st.bytes(name)?.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

/// Max |a - b|, KL(softmax(b) || softmax(a)), whether the argmaxes agree.
fn compare(a: &[f32], b: &[f32]) -> (f32, f64, bool) {
    let max = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let lse = |v: &[f32]| {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
    };
    let (la, lb) = (lse(a), lse(b));
    let kl = b
        .iter()
        .zip(a)
        .map(|(&y, &x)| {
            let pb = (y as f64 - lb).exp();
            pb * ((y as f64 - lb) - (x as f64 - la))
        })
        .sum::<f64>();
    let am = |v: &[f32]| v.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
    (max, kl, am(a) == am(b))
}

fn report(what: &str, ours: &[f32], refs: &[f32], vocab: usize) {
    let n = refs.len() / vocab;
    let (mut max, mut kl, mut same, mut worst) = (0f32, 0f64, 0, 0);
    for i in 0..n {
        let (m, k, s) = compare(&ours[i * vocab..(i + 1) * vocab], &refs[i * vocab..(i + 1) * vocab]);
        if m > max {
            (max, worst) = (m, i);
        }
        if m > 0.05 && std::env::var_os("OXINFER_CHECK_VERBOSE").is_some() {
            eprintln!("{what} {i}: max logit diff {m:.3e}");
        }
        kl += k;
        same += s as usize;
    }
    println!(
        "{what}: {n} positions, max logit diff {max:.3e} (at {worst}), mean KL {:.3e}, same top-1 {same}/{n}",
        kl / n as f64
    );
}

/// `--ppl`: see the module documentation.
/// `--ppl`'s numbers: the chunk size, the chunks, the tokens a pass, `--bos`, `--skip`.
struct Ppl {
    n_ctx: usize,
    n_chunks: usize,
    piece: usize,
    force_bos: bool,
    skip: usize,
}

fn perplexity(m: &DeepSeek4Model, dir: &Path, text: &str, o: Ppl, ids_out: Option<&str>) -> Result<()> {
    let Ppl {
        n_ctx,
        n_chunks,
        piece,
        force_bos,
        skip,
    } = o;
    let hd = oxinfer::gguf::header(dir)?;
    let bos = hd
        .get("tokenizer.ggml.bos_token_id")
        .and_then(oxinfer::gguf::Value::as_u64)
        .context("no BOS token id in the GGUF header")? as u32;
    // As llama-perplexity: a BOS only where the header says one is added.
    let add_bos = force_bos || !matches!(hd.get("tokenizer.ggml.add_bos_token"), Some(oxinfer::gguf::Value::Bool(false)));
    let tok = hd.tokenizer()?;
    let enc = tok
        .encode(std::fs::read_to_string(text)?.as_str(), false)
        .map_err(|e| anyhow::anyhow!("encode: {e}"))?;
    let mut ids = if add_bos { vec![bos] } else { Vec::new() };
    ids.extend_from_slice(enc.get_ids());
    if let Some(f) = ids_out {
        std::fs::write(f, ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "))?;
    }
    let n_chunks = n_chunks.min(ids.len() / n_ctx);
    let (h, vocab) = (m.cfg.hidden_size, m.cfg.vocab_size);
    let first = n_ctx / 2;
    let (mut nll, mut count) = (0f64, 0usize);
    let t0 = std::time::Instant::now();
    for ci in skip.min(n_chunks)..n_chunks {
        let (nll0, count0) = (nll, count);
        let mut chunk = ids[ci * n_ctx..(ci + 1) * n_ctx].to_vec();
        if add_bos {
            chunk[0] = bos;
        }
        let mut sess = m.new_session();
        let mut hs = Vec::with_capacity(n_ctx * h);
        // The kernels of a prompt's prefill, as the engine runs it.
        oxinfer::kernels::lm_prefill(|| {
            for piece in chunk.chunks(piece) {
                hs.extend(m.forward_hidden(&mut sess, piece));
            }
        });
        let logits = m.logits(&hs[first * h..], n_ctx - first);
        for j in first..n_ctx - 1 {
            let row = &logits[(j - first) * vocab..(j - first + 1) * vocab];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = mx + row.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
            nll += lse - row[chunk[j + 1] as usize] as f64;
            count += 1;
        }
        println!(
            "[{}] {:.4}  chunk {:.4}  ({:.1}s)",
            ci + 1,
            (nll / count as f64).exp(),
            ((nll - nll0) / (count - count0) as f64).exp(),
            t0.elapsed().as_secs_f64()
        );
    }
    println!(
        "perplexity over {} chunks of {n_ctx} ({} of {} tokens): {:.4} (mean NLL {:.4})",
        n_chunks - skip.min(n_chunks),
        (n_chunks - skip.min(n_chunks)) * n_ctx,
        ids.len(),
        (nll / count as f64).exp(),
        nll / count as f64
    );
    Ok(())
}

/// `--layers`: see the module documentation.
fn layers_dump(m: &DeepSeek4Model, dir: &Path, prompt: &str, out: &str, split: Option<usize>) -> Result<()> {
    let ids: Vec<u32> = match prompt.strip_prefix('@') {
        Some(f) => std::fs::read_to_string(f)?
            .split_whitespace()
            .map(|v| v.parse::<u32>())
            .collect::<Result<_, _>>()?,
        None => {
            let tok = oxinfer::gguf::header(dir)?.tokenizer()?;
            let enc = tok.encode(prompt, false).map_err(|e| anyhow::anyhow!("encode: {e}"))?;
            enc.get_ids().to_vec()
        }
    };
    let layers: Vec<usize> = (0..=m.cfg.num_hidden_layers).collect();
    let mut feats = Vec::new();
    let mut sess = m.new_session();
    // (As a prompt is prefilled: the default prefill GEMM is the language models' one.)
    let k = split.unwrap_or(ids.len()).clamp(1, ids.len());
    let mut hs = oxinfer::kernels::lm_prefill(|| m.forward_capture(&mut sess, &ids[..k], &layers, &mut feats));
    // (`--split`: the rest one token at a time, as decoding runs them.)
    for &id in &ids[k..] {
        let mut f = Vec::new();
        hs = m.forward_capture(&mut sess, &[id], &layers, &mut f);
        feats.extend(f);
    }
    let h = m.cfg.hidden_size;
    feats.extend(m.logits(&hs[hs.len() - h..], 1));
    std::fs::write(out, feats.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    println!("{}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
    Ok(())
}

/// `--greedy`: see the module documentation.
#[allow(clippy::too_many_arguments)]
fn greedy_dump(
    m: &DeepSeek4Model,
    dir: &Path,
    prompt: &str,
    n_gen: usize,
    out: &str,
    ids_out: Option<&str>,
    split: Option<usize>,
    all: bool,
) -> Result<()> {
    let ids: Vec<u32> = match prompt.strip_prefix('@') {
        Some(f) => std::fs::read_to_string(f)?
            .split_whitespace()
            .map(|v| v.parse::<u32>())
            .collect::<Result<_, _>>()?,
        None => {
            let tok = oxinfer::gguf::header(dir)?.tokenizer()?;
            let enc = tok.encode(prompt, false).map_err(|e| anyhow::anyhow!("encode: {e}"))?;
            enc.get_ids().to_vec()
        }
    };
    if let Some(f) = ids_out {
        std::fs::write(f, ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "))?;
    }
    let h = m.cfg.hidden_size;
    let mut sess = m.new_session();
    let t0 = std::time::Instant::now();
    let k = split.unwrap_or(ids.len()).clamp(1, ids.len());
    let mut hs = oxinfer::generate::prefill(m, &mut sess, &ids[..k], 256, &[]);
    // (`--split`: the rest of the prompt one token at a time, as decoding runs them.)
    for &id in &ids[k..] {
        hs = m.forward_hidden(&mut sess, &[id]);
    }
    let mut logits = m.logits(&hs[hs.len() - h..], 1);
    eprintln!("[prefill {} tokens: {:.2}s]", ids.len(), t0.elapsed().as_secs_f64());
    let mut bytes = Vec::new();
    if all && hs.len() > h {
        // (The positions before the last, whose row the loop below writes.)
        let rows = hs.len() / h - 1;
        bytes.extend(m.logits(&hs[..rows * h], rows).iter().flat_map(|v| v.to_le_bytes()));
    }
    let mut chosen = Vec::new();
    let t1 = std::time::Instant::now();
    for step in 0..=n_gen {
        bytes.extend(logits.iter().flat_map(|v| v.to_le_bytes()));
        let best = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        chosen.push(best);
        if step < n_gen {
            logits = m.forward(&mut sess, &[best]);
        }
    }
    eprintln!("[decode {n_gen} tokens: {:.2}s]", t1.elapsed().as_secs_f64());
    std::fs::write(out, bytes)?;
    println!("{}", chosen.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: deepseek4_check MODEL REF.safetensors [--chunk N] [--cpu] [--mmap]";
    let model = args.next().context(usage)?;
    let refp = args.next().context(usage)?;
    let (mut chunk, mut cpu, mut mmap) = (None, false, false);
    let (mut mtp_n, mut drafts) = (0usize, 3usize);
    let mut texts = Vec::new();
    let ppl = if refp == "--ppl" {
        let g = "--ppl TEXT_FILE N_CTX N_CHUNKS";
        Some((
            args.next().context(g)?,
            args.next().context(g)?.parse::<usize>()?,
            args.next().context(g)?.parse::<usize>()?,
        ))
    } else {
        None
    };
    let greedy = if refp == "--greedy" {
        let g = "--greedy TEXT|@IDS_FILE N_GEN OUT.bin";
        Some((
            args.next().context(g)?,
            args.next().context(g)?.parse::<usize>()?,
            args.next().context(g)?,
        ))
    } else {
        None
    };
    let layers = if refp == "--layers" {
        let g = "--layers TEXT|@IDS_FILE OUT.bin";
        Some((args.next().context(g)?, args.next().context(g)?))
    } else {
        None
    };
    let (mut no_stream, mut ids_out) = (false, None);
    let (mut force_bos, mut skip) = (false, 0usize);
    let mut split = None;
    let mut all = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--all" => all = true,
            "--no-stream" => no_stream = true,
            "--bos" => force_bos = true,
            "--split" => split = Some(args.next().context("--split K")?.parse::<usize>()?),
            "--skip" => skip = args.next().context("--skip N")?.parse()?,
            "--ids-out" => ids_out = Some(args.next().context("--ids-out FILE")?),
            "--chunk" => chunk = Some(args.next().context("--chunk N")?.parse::<usize>()?),
            "--cpu" => cpu = true,
            "--mtp" => mtp_n = args.next().context("--mtp N")?.parse()?,
            "--drafts" => drafts = args.next().context("--drafts K")?.parse()?,
            "--mmap" => mmap = true,
            other if refp == "--load" => texts.push(other.to_string()),
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    mmap |= refp == "--load" || greedy.is_some() || ppl.is_some() || layers.is_some();
    let dev = if cpu {
        oxinfer::platform::DevicePref::Cpu
    } else {
        oxinfer::platform::DevicePref::Auto
    };
    oxinfer::gpu::init(&oxinfer::platform::detect(), dev)?;
    let dir = oxinfer::engine::resolve_model(&model, None)?;
    let cfg = oxinfer::config::DeepSeek4Config::load(&dir)?;
    let files = ModelFiles::open(&dir, !mmap)?;
    let mut m = DeepSeek4Model::load(cfg, &files, oxinfer::model::Quant::Bf16)?;
    if greedy.is_some() || ppl.is_some() || layers.is_some() {
        let size = oxinfer::safetensors::checkpoint_bytes(&dir);
        let streamer = if oxinfer::deepseek4::too_big(size) && !no_stream {
            let s = oxinfer::stream::attach_deepseek4(&mut m, &files, oxinfer::deepseek4::default_stream().with_env())?;
            let p = s.plan();
            eprintln!(
                "[stream: {:.2} GB resident, {:.2} GB streamed per pass]",
                p.resident_bytes as f64 / 1e9,
                p.streamed_bytes as f64 / 1e9
            );
            Some(s)
        } else {
            None
        };
        let r = match (greedy, ppl, layers) {
            (Some((prompt, n_gen, out)), _, _) => greedy_dump(&m, &dir, &prompt, n_gen, &out, ids_out.as_deref(), split, all),
            (_, Some((text, n_ctx, n_chunks)), _) => {
                // A streamed model reads most of its experts in every pass of a few hundred
                // tokens: one pass per chunk then, as the engine prefills it.
                let piece = chunk.unwrap_or(if streamer.is_some() { n_ctx } else { 256 }).max(1);
                let o = Ppl {
                    n_ctx,
                    n_chunks,
                    piece,
                    force_bos,
                    skip,
                };
                perplexity(&m, &dir, &text, o, ids_out.as_deref())
            }
            (_, _, Some((prompt, out))) => layers_dump(&m, &dir, &prompt, &out, split),
            _ => unreachable!(),
        };
        m.set_stream(None);
        drop(streamer);
        return r;
    }
    // `--load` in place of the reference: only open the checkpoint (mapped), to try the loader
    // on the layout of a real file (even one whose tensor data was not downloaded), and print
    // the ids its tokenizer gives the texts that follow.
    if refp == "--load" {
        let c = &m.cfg;
        println!(
            "loaded: {} layers of {}, {} experts (top {}), engram layers {:?}, key sources {:?}, index sources {:?}, {:.2} GB read per token, {} tensors, {:.1} GB",
            c.num_hidden_layers,
            c.hidden_size,
            c.n_routed_experts,
            c.num_experts_per_tok,
            c.engram_layer_ids,
            c.kv_source_layer_ids,
            c.index_source_layer_ids,
            m.streamed_bytes() as f64 / 1e9,
            files.names().count(),
            files.total_bytes() as f64 / 1e9
        );
        if c.ernie.is_some() {
            println!("ERNIE 5.5: MTP layer {}", if m.has_mtp() { "loaded" } else { "absent" });
        }
        if dir.join("tokenizer.json").exists() {
            let tok =
                oxinfer::tokenizer::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
            for text in &texts {
                let enc = tok.encode(text.as_str(), true).map_err(|e| anyhow::anyhow!("encode: {e}"))?;
                println!("{:?}", enc.get_ids());
            }
        }
        if oxinfer::gguf::is_gguf(&dir) {
            let tok = oxinfer::gguf::header(&dir)?.tokenizer()?;
            for text in texts {
                let enc = tok.encode(text.as_str(), false).map_err(|e| anyhow::anyhow!("encode: {e}"))?;
                println!("{:?}", enc.get_ids());
            }
        }
        return Ok(());
    }
    let st = SafeTensors::open(Path::new(&refp), true)?;
    let ids = i64s(&st, "ids")?;
    let refs = f32s(&st, "logits")?;
    let vocab = m.cfg.vocab_size;
    let chunk = chunk.unwrap_or(ids.len()).max(1);

    // DeepSeek V4.1: an image span of the prompt, as the reference's embeddings of its positions.
    let h = m.cfg.hidden_size;
    let (img_at, mut img) = if st.info("image_embeds").is_some() {
        (i64s(&st, "image_at")?[0] as usize, f32s(&st, "image_embeds")?)
    } else {
        (0, Vec::new())
    };
    if let Some(info) = st.info("image_rgb") {
        // The picture itself: oxinfer's preprocessing and tower, on the pixels the reference read.
        use oxinfer::deepseek41_vision as dv;
        // (A GGUF model's tower: the mmproj file beside it.)
        let (vc, token, side) = dv::load_with(&dir, &oxinfer::pixtral::Mmproj::Auto)?
            .context("the reference has an image, the checkpoint no vision tower (for a GGUF model: no mmproj file beside it)")?;
        let side = side.map(|p| dv::open_mmproj(&p)).transpose()?;
        let tower = dv::DeepSeek41Vision::load(vc, side.as_ref().unwrap_or(&files), h)?;
        let px = tower.preprocess(st.bytes("image_rgb")?, info.shape[1], info.shape[0], 0)?;
        let ours = tower.encode(&px);
        let at = i64s(&st, "image_at")?;
        anyhow::ensure!(
            [px.plan.tokens(), px.plan.n_llm_h, px.plan.n_llm_w] == [at[1] as usize, at[2] as usize, at[3] as usize],
            "image span: {} positions ({}x{}), the reference's {} ({}x{})",
            px.plan.tokens(),
            px.plan.n_llm_h,
            px.plan.n_llm_w,
            at[1],
            at[2],
            at[3]
        );
        anyhow::ensure!(
            ids[img_at..img_at + px.plan.tokens()].iter().all(|&t| t == token),
            "the span's positions do not all carry the image token {token}"
        );
        let max = ours.iter().zip(&img).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let top = img.iter().map(|x| x.abs()).fold(0f32, f32::max);
        println!(
            "image: {}x{} pixels -> a span of {} positions at {img_at} ({}x{} cells), as the reference's; tower max abs diff {max:.2e} (largest value {top:.2})",
            info.shape[1],
            info.shape[0],
            px.plan.tokens(),
            px.plan.n_llm_h,
            px.plan.n_llm_w
        );
        img = ours;
    }
    let mut sess = m.new_session();
    let mut ours = Vec::with_capacity(refs.len());
    // ERNIE 5.5: the residual before the head at every position, for the MTP layer.
    let mtp = m.has_mtp() && st.info("mtp_logits").is_some();
    let mut resid = Vec::new();
    let t0 = std::time::Instant::now();
    for (ci, c) in ids.chunks(chunk).enumerate() {
        if mtp {
            let mut r = Vec::new();
            let hs = m.forward_residual(&mut sess, c, &mut r);
            resid.extend(r);
            ours.extend(m.logits(&hs, c.len()));
            continue;
        }
        let start = ci * chunk;
        let mm: Vec<(usize, &[f32])> = img
            .chunks(h)
            .enumerate()
            .map(|(i, row)| (img_at + i, row))
            .filter(|(p, _)| (start..start + c.len()).contains(p))
            .map(|(p, row)| (p - start, row))
            .collect();
        let hs = m.forward_capture_mm(&mut sess, c, &mm, &[], &mut Vec::new());
        ours.extend(m.logits(&hs, c.len()));
    }
    eprintln!(
        "[prefill {} tokens in chunks of {chunk}: {:.2}s]",
        ids.len(),
        t0.elapsed().as_secs_f64()
    );
    report("prefill", &ours, &refs, vocab);

    if mtp {
        // The MTP layer over the prompt (in the same chunks), then a round of drafts after it.
        let n = ids.len();
        let w = resid.len() / n;
        let mut ms = m.mtp_session().unwrap();
        let (mut got, mut last) = (Vec::new(), Vec::new());
        for c in (0..n - 1).collect::<Vec<_>>().chunks(chunk) {
            let (a, b) = (c[0], c[c.len() - 1] + 1);
            let hs = m.mtp_forward(&mut ms, &resid[a * w..b * w], &ids[a + 1..b + 1], &mut last);
            got.extend(m.logits(&hs, b - a));
        }
        report("mtp (prompt)", &got, &f32s(&st, "mtp_logits")?, vocab);
        let dref = f32s(&st, "draft_logits")?;
        let am = |v: &[f32]| v.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0 as u32;
        let mut tok = am(&ours[(n - 1) * vocab..]);
        let mut r = resid[(n - 1) * w..].to_vec();
        let mut got = Vec::new();
        for _ in 0..dref.len() / vocab {
            let hs = m.mtp_forward(&mut ms, &r, &[tok], &mut last);
            let lg = m.logits(&hs, 1);
            tok = am(&lg);
            got.extend(lg);
            r = std::mem::take(&mut last);
        }
        report("mtp (drafts)", &got, &dref, vocab);
    }

    if st.info("gen").is_some() {
        let gen_ids = i64s(&st, "gen")?;
        let dref = f32s(&st, "decode_logits")?;
        let mut got = Vec::with_capacity(dref.len());
        for &tk in &gen_ids {
            got.extend(m.forward(&mut sess, &[tk]));
        }
        report("decode", &got, &dref, vocab);
    }
    if mtp_n > 0 {
        // Greedy decoding after the prompt, plain and with MTP drafts.
        let am = |v: &[f32]| v.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0 as u32;
        let mut sess = m.new_session();
        let t0 = std::time::Instant::now();
        let mut plain = vec![am(&m.forward(&mut sess, &ids))];
        while plain.len() < mtp_n {
            let lg = m.forward(&mut sess, &plain[plain.len() - 1..]);
            plain.push(am(&lg));
        }
        let tp = t0.elapsed().as_secs_f64();
        let mut dec = oxinfer::deepseek4::ErnieMtpDecoder::new(&m, drafts)?;
        let t0 = std::time::Instant::now();
        let mut spec = vec![dec.prefill(&ids)];
        while spec.len() < mtp_n {
            spec.extend(dec.step());
        }
        spec.truncate(mtp_n);
        let same = plain.iter().zip(&spec).take_while(|(a, b)| a == b).count();
        let (rounds, drafted, kept) = dec.stats;
        println!(
            "mtp decode: {mtp_n} tokens, {same} match plain greedy decoding; {rounds} rounds, {kept}/{drafted} drafts kept; plain {tp:.2}s, with drafts {:.2}s",
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}
