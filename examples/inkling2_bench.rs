//! Prompt processing and generation speed of an Inkling-2 model, as `llama-bench` measures them:
//! `pp N` runs a prompt of N tokens (random ids) into a fresh session, `tg N` generates N tokens
//! after a 1-token prompt (greedy), each after a warm-up pass of the same size, the median of `-r`
//! runs.
//!
//! The prompt passes run as the library runs them outside a generation: on the CPU with the f32
//! GEMM. `OXINFER_PREFILL_GEMM=fast` gives the rounding a prompt has from the command line and
//! the engine (`prefill_gemm`'s default there: int8 activations).
//!
//! ```text
//! inkling2_bench MODEL [-p 512,2048] [-n 128] [-r 3] [--kv f32|f16|q8] [--cpu] [--threads N] [--chunk N] [-v 2,4,8] [-b 2,4,8] [--chain] [--exact 2,4,8] [--exact-layers 1,2,48] [--part FILE,..]
//! ```
//!
//! `--chain`: `tg N` as greedy decoding with the passes chained on the device
//! (`Inkling2Model::decode_greedy`, as the CLI decodes greedily) rather than a host loop of
//! `forward` and argmax. `--exact N,..`: after prompts of 64 and of 200 random tokens, N tokens as
//! one verification pass against the same N one at a time: the largest logit difference, how
//! many logits differ (speculative decoding gives the plain greedy text when there are none), the
//! mean KL divergence and how many tokens keep their top token (a pass longer than the exact ones
//! takes the prompt kernels, whose rounding is another).
//! `--exact-layers L,..` (at most 8): also the streams entering those layer applications (from 0),
//! to find the application where the two part.
//! `--part FILE,..`: each file's text as a prompt (tokenized as it is), then `-n` greedy tokens on
//! the device and on the CPU (a second load of the model), each on its own tokens: where the two
//! texts part, and both candidates' logits on either side at that step (a near tie, or a gap);
//! then the same position as one prompt pass of each (float32 kernels on both sides, where the
//! CPU's steps round activations to int8): which path's steps left its own prompt pass.
//! `-b N,..`: batched decode steps (the server's concurrent requests: `forward_rows`) of N
//! sessions after prompts of 64 random tokens each, ms per step (with `--cpu`: the rows of CPU
//! passes, `forward_each_or_rows`).

use anyhow::{Context, Result};
use oxinfer::inkling::{Inkling2Config, Inkling2Model, KvCache};
use oxinfer::safetensors::ModelFiles;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: inkling2_bench MODEL [-p 512,2048] [-n 128] [-r 3] [--kv f32|f16|q8] [--cpu] [--threads N] [--chunk N] [-v 2,4,8] [-b 2,4,8] [--chain] [--exact 2,4,8] [--exact-layers 1,2,48] [--part FILE,..]";
    let model = args.next().context(usage)?;
    let mut verify: Vec<usize> = Vec::new();
    let mut rows: Vec<usize> = Vec::new();
    let mut exact: Vec<usize> = Vec::new();
    let mut exact_layers: Vec<usize> = Vec::new();
    let mut part: Vec<String> = Vec::new();
    let mut chain = false;
    let (mut pp, mut tg, mut reps, mut kv, mut cpu, mut chunk) = (vec![512usize], 128usize, 3usize, KvCache::F32, false, 2048usize);
    while let Some(a) = args.next() {
        match a.as_str() {
            "-p" => {
                pp = args
                    .next()
                    .context("-p N,..")?
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse())
                    .collect::<Result<_, _>>()?
            }
            "-n" => tg = args.next().context("-n N")?.parse()?,
            "-r" => reps = args.next().context("-r N")?.parse::<usize>()?.max(1),
            "--kv" => kv = KvCache::parse(&args.next().context("--kv MODE")?)?,
            "--chunk" => chunk = args.next().context("--chunk N")?.parse::<usize>()?.max(1),
            "--cpu" => cpu = true,
            "--chain" => chain = true,
            "--threads" => oxinfer::pool::configure(args.next().context("--threads N")?.parse::<usize>()?.max(1)),
            "--exact" => {
                exact = args
                    .next()
                    .context("--exact N,..")?
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse())
                    .collect::<Result<_, _>>()?
            }
            "--exact-layers" => {
                exact_layers = args
                    .next()
                    .context("--exact-layers L,..")?
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse())
                    .collect::<Result<_, _>>()?
            }
            "--part" => part = args.next().context("--part FILE,..")?.split(',').map(str::to_string).collect(),
            "-b" => {
                rows = args
                    .next()
                    .context("-b N,..")?
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse())
                    .collect::<Result<_, _>>()?
            }
            "-v" => {
                verify = args
                    .next()
                    .context("-v N,..")?
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse())
                    .collect::<Result<_, _>>()?
            }
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    let dev = if cpu {
        oxinfer::platform::DevicePref::Cpu
    } else {
        oxinfer::platform::DevicePref::Auto
    };
    oxinfer::gpu::init(&oxinfer::platform::detect(), dev)?;
    let dir = oxinfer::engine::resolve_model(&model, None)?;
    let files = ModelFiles::open(&dir, true)?;
    let mut m = Inkling2Model::load(Inkling2Config::load(&dir)?, &files, oxinfer::model::Quant::Bf16)?;
    m.kv = kv;
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 199_000) as u32 + 100
    };
    // (`INKLING2_BENCH_PROF`: the per-category time of the timed runs, as `--profile` prints it.)
    let prof = std::env::var_os("INKLING2_BENCH_PROF").is_some();
    for &n in &pp {
        let mut times = Vec::new();
        for rep in 0..=reps {
            let ids: Vec<u32> = (0..n).map(|_| rnd()).collect();
            let mut sess = m.new_session();
            if rep == 1 {
                oxinfer::prof::reset();
            }
            let t0 = std::time::Instant::now();
            for c in ids.chunks(chunk) {
                m.forward_hidden(&mut sess, c);
            }
            if rep > 0 {
                times.push(t0.elapsed().as_secs_f64());
            }
        }
        if prof {
            oxinfer::prof::report(times.iter().sum(), n * reps);
        }
        let t = median(times);
        println!("pp{n}: {:.1} tok/s ({:.3} s)", n as f64 / t, t);
    }
    let am = |v: &[f32]| v.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0 as u32;
    if tg > 0 {
        let mut times = Vec::new();
        // (`INKLING2_BENCH_SUM`: the greedy tokens of the last run and a digest of its logits'
        // bits, to see whether two builds or settings compute the same steps.)
        let mut digest = 0u64;
        let mut toks = Vec::new();
        for rep in 0..=reps {
            let mut sess = m.new_session();
            let mut tok = am(&m.forward(&mut sess, &[rnd()]));
            (digest, toks) = (0, Vec::new());
            if rep == 1 {
                oxinfer::prof::reset();
            }
            let t0 = std::time::Instant::now();
            let n = if rep == 0 { 8 } else { tg };
            if chain {
                m.decode_greedy(&mut sess, tok, n, &mut |t| {
                    toks.push(t);
                    oxinfer::generate::Chain::Go
                })
                .context("--chain: the device does not chain greedy passes")?;
            } else {
                for _ in 0..n {
                    let l = m.forward(&mut sess, &[tok]);
                    tok = am(&l);
                    toks.push(tok);
                    digest = l.iter().fold(digest, |d, v| d.rotate_left(7) ^ u64::from(v.to_bits()));
                }
            }
            if rep > 0 {
                times.push(t0.elapsed().as_secs_f64());
            }
        }
        if prof {
            oxinfer::prof::report(times.iter().sum(), tg * reps);
        }
        let t = median(times);
        println!("tg{tg}: {:.1} tok/s ({:.2} ms/token)", tg as f64 / t, t * 1e3 / tg as f64);
        if std::env::var_os("INKLING2_BENCH_SUM").is_some() {
            println!("tokens {toks:?} logits digest {digest:016x}");
        }
    }
    // Verification passes (speculative decoding): N tokens at once after a short prompt, rolled
    // back after each.
    for &n in &verify {
        let mut sess = m.new_session();
        let ids: Vec<u32> = (0..64).map(|_| rnd()).collect();
        m.forward(&mut sess, &ids);
        let base = sess.pos;
        let mut times = Vec::new();
        for rep in 0..=reps.max(5) {
            let toks: Vec<u32> = (0..n).map(|_| rnd()).collect();
            let t0 = std::time::Instant::now();
            oxinfer::dspark::Target::forward_verify(&m, &mut sess, &toks, &[], &mut Vec::new(), false);
            if rep > 0 {
                times.push(t0.elapsed().as_secs_f64());
            }
            sess.truncate(base)?;
        }
        let t = median(times);
        println!("verify{n}: {:.2} ms per pass", t * 1e3);
    }
    // Batched decode steps of n sessions.
    for &n in &rows {
        let mut sess: Vec<_> = (0..n)
            .map(|_| {
                let mut s = m.new_session();
                let ids: Vec<u32> = (0..64).map(|_| rnd()).collect();
                m.forward(&mut s, &ids);
                s
            })
            .collect();
        let mut times = Vec::new();
        // (`INKLING2_BENCH_CHECK`: each row against a one-token step of a copy of its session.)
        let check = std::env::var_os("INKLING2_BENCH_CHECK").is_some();
        let (mut differ, mut rows_checked) = (0usize, 0usize);
        for rep in 0..=reps.max(5) * 4 {
            let toks: Vec<u32> = (0..n).map(|_| rnd()).collect();
            let alone: Vec<Vec<f32>> = if check {
                sess.iter().zip(&toks).map(|(s, &t)| m.forward(&mut s.clone(), &[t])).collect()
            } else {
                Vec::new()
            };
            let mut refs: Vec<&mut _> = sess.iter_mut().collect();
            let t0 = std::time::Instant::now();
            // (`--cpu`: the rows of CPU passes, 7 at most a pass.)
            let got = if cpu {
                let before = Inkling2Model::host_row_passes();
                let got = m.forward_each_or_rows(&mut refs, &toks);
                anyhow::ensure!(Inkling2Model::host_row_passes() > before, "-b: no batched passes on the CPU");
                got
            } else {
                m.forward_rows(&mut refs, &toks).context("-b: no batched passes on this device")?
            };
            if rep > 0 {
                times.push(t0.elapsed().as_secs_f64());
            }
            for (a, g) in alone.iter().zip(&got) {
                rows_checked += 1;
                differ += usize::from(a.iter().zip(g).any(|(x, y)| x.to_bits() != y.to_bits()));
            }
        }
        let t = median(times);
        println!("rows{n}: {:.2} ms per step ({:.1} tok/s)", t * 1e3, n as f64 / t);
        if check {
            println!("rows{n}: {differ} of {rows_checked} rows differ from their one-token steps (bits of the logits)");
        }
    }
    // Greedy decoding on the device against the CPU's.
    if !part.is_empty() {
        anyhow::ensure!(!cpu, "--part compares the device with the CPU: not with --cpu");
        let tk = oxinfer::engine::load_tokenizer(&dir)?;
        // (The CPU's model never sees the backend: its device is decided at its first pass.)
        let mc = Inkling2Model::load(Inkling2Config::load(&dir)?, &files, oxinfer::model::Quant::Bf16)?;
        for path in &part {
            let text = std::fs::read_to_string(path).with_context(|| path.clone())?;
            let ids = tk
                .encode(text.as_str(), false)
                .map_err(|e| anyhow::anyhow!("encode: {e}"))?
                .get_ids()
                .to_vec();
            let (mut sd, mut sc) = (m.new_session(), mc.new_session());
            let (mut ld, mut lc) = (Vec::new(), Vec::new());
            for c in ids.chunks(chunk) {
                ld = m.forward(&mut sd, c);
                lc = oxinfer::gpu::on_cpu(|| mc.forward(&mut sc, c));
            }
            anyhow::ensure!(sd.on_device() && !sc.on_device(), "--part: no device engine for this model here");
            let mut same = Vec::new();
            let mut parted = false;
            for step in 0..tg.max(1) {
                let (a, b) = (am(&ld), am(&lc));
                if a != b {
                    let chars = tk.decode(&same, false).map_or(0, |s| s.chars().count());
                    let (a, b) = (a as usize, b as usize);
                    println!(
                        "part {path} ({} prompt tokens): after {step} tokens ({chars} characters); device {a} {:.4} over {b} {:.4} (gap {:.4}), CPU {b} {:.4} over {a} {:.4} (gap {:.4})",
                        ids.len(),
                        ld[a],
                        ld[b],
                        ld[a] - ld[b],
                        lc[b],
                        lc[a],
                        lc[b] - lc[a]
                    );
                    // The same position in one prompt pass of each (the prompt and the tokens
                    // so far, fresh sessions): the device's and the CPU's float32 kernels,
                    // where the CPU's steps above round their activations to int8. Whether a
                    // path's steps left its own prompt pass, and which the other sides with.
                    let seq: Vec<u32> = ids.iter().copied().chain(same.iter().copied()).collect();
                    let (mut pd, mut pc) = (Vec::new(), Vec::new());
                    let (mut fd, mut fc) = (m.new_session(), mc.new_session());
                    for c in seq.chunks(chunk) {
                        pd = m.forward(&mut fd, c);
                        pc = oxinfer::gpu::on_cpu(|| mc.forward(&mut fc, c));
                    }
                    let far = |x: &[f32], y: &[f32]| x.iter().zip(y).fold(0f32, |w, (p, q)| w.max((p - q).abs()));
                    println!(
                        "  as one pass of {} tokens: device {a} {:.4}, {b} {:.4} (top {}), CPU {a} {:.4}, {b} {:.4} (top {}); largest logit difference: device steps / device pass {:.3e}, CPU steps / CPU pass {:.3e}, device pass / CPU pass {:.3e}, device steps / CPU pass {:.3e}",
                        seq.len(),
                        pd[a],
                        pd[b],
                        am(&pd),
                        pc[a],
                        pc[b],
                        am(&pc),
                        far(&ld, &pd),
                        far(&lc, &pc),
                        far(&pd, &pc),
                        far(&ld, &pc)
                    );
                    parted = true;
                    break;
                }
                same.push(a);
                ld = m.forward(&mut sd, &[a]);
                lc = oxinfer::gpu::on_cpu(|| mc.forward(&mut sc, &[a]));
            }
            if !parted {
                let chars = tk.decode(&same, false).map_or(0, |s| s.chars().count());
                println!(
                    "part {path} ({} prompt tokens): the same {} tokens ({chars} characters)",
                    ids.len(),
                    same.len()
                );
            }
        }
    }
    // A verification pass against one-token passes.
    for &n in &exact {
        for plen in [64, 200] {
            let mut sess = m.new_session();
            let ids: Vec<u32> = (0..plen).map(|_| rnd()).collect();
            m.forward(&mut sess, &ids);
            let base = sess.pos;
            let toks: Vec<u32> = (0..n).map(|_| rnd()).collect();
            let (mut one, mut one_feats) = (Vec::new(), Vec::new());
            for &t in &toks {
                if exact_layers.is_empty() {
                    one.extend(m.forward(&mut sess, &[t]));
                } else {
                    let mut f = Vec::new();
                    one.extend(oxinfer::dspark::Target::forward_verify(
                        &m,
                        &mut sess,
                        &[t],
                        &exact_layers,
                        &mut f,
                        false,
                    ));
                    one_feats.extend(f);
                }
            }
            sess.truncate(base)?;
            let mut feats = Vec::new();
            let all = oxinfer::dspark::Target::forward_verify(&m, &mut sess, &toks, &exact_layers, &mut feats, false);
            anyhow::ensure!(all.len() == one.len(), "verification logits: {} against {}", all.len(), one.len());
            anyhow::ensure!(
                feats.len() == one_feats.len(),
                "captured streams: {} against {}",
                feats.len(),
                one_feats.len()
            );
            let h = feats.len() / (n * exact_layers.len().max(1));
            for (k, l) in exact_layers.iter().enumerate() {
                let (mut diff, mut nd) = (0f32, 0usize);
                for ti in 0..n {
                    let r = (ti * exact_layers.len() + k) * h..(ti * exact_layers.len() + k + 1) * h;
                    for (a, b) in feats[r.clone()].iter().zip(&one_feats[r]) {
                        diff = diff.max((a - b).abs());
                        nd += (a.to_bits() != b.to_bits()) as usize;
                    }
                }
                println!(
                    "exact{n} after {plen}, entering application {l}: max diff {diff:.3e}, {nd} of {} values differ",
                    n * h
                );
            }
            let diff = all.iter().zip(&one).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let nd = all.iter().zip(&one).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            // Per token: the one-token pass's distribution against the pass's (a pass past the
            // device's or the CPU's exact tokens takes the prompt kernels, which round
            // otherwise: every logit then differs, by little).
            let u = all.len() / n;
            let (mut kl, mut same, mut worst) = (0f64, 0usize, (0f32, 0usize));
            for (ti, (a, b)) in all.chunks(u).zip(one.chunks(u)).enumerate() {
                let d = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                if d > worst.0 {
                    worst = (d, ti);
                }
                let lse = |v: &[f32]| {
                    let m = v.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
                    f64::from(m) + v.iter().map(|&x| f64::from(x - m).exp()).sum::<f64>().ln()
                };
                let (la, lb) = (lse(a), lse(b));
                kl += a
                    .iter()
                    .zip(b)
                    .map(|(&x, &y)| {
                        let lp = f64::from(y) - lb;
                        lp.exp() * (lp - (f64::from(x) - la))
                    })
                    .sum::<f64>();
                same += (am(a) == am(b)) as usize;
            }
            println!(
                "exact{n} after {plen}: max logit diff {diff:.3e} (token {}), {nd} of {} logits differ, mean KL {:.2e}, same top token {same}/{n}",
                worst.1,
                all.len(),
                kl / n as f64
            );
        }
    }
    Ok(())
}
