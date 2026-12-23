//! Compares a GLM-5.3 / GLM-5.3-Flash checkpoint run by oxinfer with reference outputs (as written by
//! `tools/glm5_tiny.py`: `ids` (I64), `logits` `[n, vocab]` at every prompt position, and
//! optionally `gen` (I64, greedy tokens) with `decode_logits` `[len(gen), vocab]`, the logits after
//! feeding each of them one at a time):
//!
//! ```text
//! glm5_check MODEL REF.safetensors [--chunk N] [--layers] [--dump FILE] [--cpu] [--mmap]
//!     [--draft DRAFT_DIR DRAFT_REF.safetensors]
//! ```
//!
//! `--draft` checks a DFlash-2 draft (`tools/glm_loop_dflash2_tiny.py`): the target features it
//! reads at the prompt's first n positions, and for the anchor at n each mask row's candidates,
//! their selector scores and the greedy chain.
//!
//! With `-` for `REF.safetensors` the model is only loaded (with `--mmap`: a release's layout
//! from sparse files holding its headers, `tools/ergo_headers.py`).
//!
//! Prints, for the prefill (in chunks of N tokens, default the whole prompt) and for the
//! token-by-token decode, the largest logit difference, the mean KL divergence and the agreement
//! of the top token. `--dump` writes the logits compared (prefill rows, then decode rows; f32).

use anyhow::{Context, Result};
use oxinfer::glm5::Glm5Model;
use oxinfer::safetensors::{ModelFiles, SafeTensors};
use std::path::Path;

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
        kl += k;
        same += s as usize;
    }
    println!(
        "{what}: {n} positions, max logit diff {max:.3e} (at {worst}), mean KL {:.3e}, same top-1 {same}/{n}",
        kl / n as f64
    );
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: glm5_check MODEL REF.safetensors [--chunk N] [--layers] [--dump FILE] [--cpu] [--mmap]";
    let model = args.next().context(usage)?;
    let refp = args.next().context(usage)?;
    let (mut chunk, mut cpu, mut mmap, mut layers) = (None, false, false, false);
    let mut dump: Option<String> = None;
    let mut draft: Option<(String, String)> = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--chunk" => chunk = Some(args.next().context("--chunk N")?.parse::<usize>()?),
            "--cpu" => cpu = true,
            "--mmap" => mmap = true,
            "--layers" => layers = true,
            "--dump" => dump = Some(args.next().context("--dump FILE")?),
            "--draft" => draft = Some((args.next().context("--draft DIR REF")?, args.next().context("--draft DIR REF")?)),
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
    let cfg = oxinfer::glm5::Glm5Config::load(&dir)?;
    let files = ModelFiles::open(&dir, !mmap)?;
    let t0 = std::time::Instant::now();
    let mut m = Glm5Model::load(cfg, &files, oxinfer::model::Quant::Bf16)?;
    if Glm5Model::has_mtp_weights(&files, &m.cfg) {
        m.load_mtp(&files)?;
    }
    // `-` for REF: the load alone (a release's layout, from its headers: `tools/ergo_headers.py`).
    if refp == "-" {
        println!(
            "loaded in {:.1}s: {} layers ({} run per token), {:.2} GB of weights read per decoded token",
            t0.elapsed().as_secs_f64(),
            m.cfg.num_hidden_layers,
            m.cfg.slots(),
            m.streamed_bytes() as f64 / 1e9
        );
        return Ok(());
    }
    let st = SafeTensors::open(Path::new(&refp), true)?;
    let ids = i64s(&st, "ids")?;
    let refs = f32s(&st, "logits")?;
    let vocab = m.cfg.vocab_size;
    let chunk = chunk.unwrap_or(ids.len()).max(1);

    let mut sess = m.new_session();
    let mut ours = Vec::with_capacity(refs.len());
    let t0 = std::time::Instant::now();
    for c in ids.chunks(chunk) {
        let hs = m.forward_hidden(&mut sess, c);
        ours.extend(m.logits(&hs, c.len()));
    }
    eprintln!(
        "[prefill {} tokens in chunks of {chunk}: {:.2}s]",
        ids.len(),
        t0.elapsed().as_secs_f64()
    );
    report("prefill", &ours, &refs, vocab);

    // The residual stream after each layer (`hidden` `[layers, n, hidden]`), with `--layers`.
    if layers && st.info("hidden").is_some() {
        let href = f32s(&st, "hidden")?;
        // (Slots: GLM-5.4's looped layers once per cycle. A cycle's last slot is compared after
        // its damp gate, which the reference's output of that layer is not.)
        let (n, h, t) = (m.cfg.slots(), m.cfg.hidden_size, ids.len());
        let want: Vec<usize> = (1..=n).collect();
        let mut feats = Vec::new();
        m.forward_capture(&mut m.new_session(), &ids, &want, &mut feats);
        for l in 0..n {
            let (mut max, mut at, mut big) = (0f32, 0, 0f32);
            for ti in 0..t {
                for k in 0..h {
                    let (a, b) = (feats[(ti * n + l) * h + k], href[(l * t + ti) * h + k]);
                    big = big.max(b.abs());
                    if (a - b).abs() > max {
                        (max, at) = ((a - b).abs(), ti);
                    }
                }
            }
            println!("after layer {l}: max residual diff {max:.3e} (at position {at}; largest value {big:.2})");
        }
    }

    if st.info("gen").is_some() {
        let gen_ids = i64s(&st, "gen")?;
        let dref = f32s(&st, "decode_logits")?;
        let mut got = Vec::with_capacity(dref.len());
        for &tk in &gen_ids {
            got.extend(m.forward(&mut sess, &[tk]));
        }
        report("decode", &got, &dref, vocab);
        ours.extend(got);
    }
    // The MTP layer (`mtp_logits` `[n, vocab]`: row `i` from the hidden state of position `i`
    // and the token after it, the last row's being the first greedy token): a session of
    // positions `0..=i` drafts one token after `ids[i + 1]`.
    if st.info("mtp_logits").is_some() {
        let mref = f32s(&st, "mtp_logits")?;
        let gen_ids = i64s(&st, "gen")?;
        let mut got = Vec::with_capacity(mref.len());
        for i in 0..ids.len() {
            let mut s = m.new_session();
            for c in ids[..=i].chunks(chunk) {
                m.forward_hidden(&mut s, c);
            }
            let next = if i + 1 < ids.len() { ids[i + 1] } else { gen_ids[0] };
            got.extend(m.mtp_draft_logits(&mut s, next, 1));
        }
        report("mtp", &got, &mref, vocab);
    }
    // The vision tower and an image in a prompt (`image_rgb`, `pixel_values`, `image_features`,
    // `mm_ids`, `mm_logits`): GLM-5.4.
    if st.info("image_features").is_some() {
        use oxinfer::glm_loop_vision::{GlmVisionConfig, GlmVisionTower, preprocess_image};
        let vc = GlmVisionConfig::load(&dir)?.context("no vision_config")?;
        let tower = GlmVisionTower::load(vc.clone(), &files)?;
        let info = st.info("image_rgb").context("image_rgb")?;
        let (ih, iw) = (info.shape[0], info.shape[1]);
        let px = preprocess_image(st.bytes("image_rgb")?, iw, ih, &vc, 0)?;
        let pref = f32s(&st, "pixel_values")?;
        let pd = pref.iter().zip(&px.data).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!(
            "pixels: grid {:?}, {} values (reference {}), max diff {pd:.3e}",
            px.grid,
            px.data.len(),
            pref.len()
        );
        let feats = tower.encode(&px);
        let fref = f32s(&st, "image_features")?;
        let fd = fref.iter().zip(&feats).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let rms = (fref.iter().map(|v| v * v).sum::<f32>() / fref.len() as f32).sqrt();
        println!(
            "image features: {} tokens, max diff {fd:.3e} (rms {rms:.3})",
            feats.len() / m.cfg.hidden_size
        );
        let mm_ids = i64s(&st, "mm_ids")?;
        let mref = f32s(&st, "mm_logits")?;
        let h = m.cfg.hidden_size;
        let at = mm_ids.iter().position(|&t| t == vc.image_token_id).context("no image token")?;
        let m2 = vc.spatial_merge_size;
        for chunk in [mm_ids.len(), 7] {
            let mut s = m.new_session();
            s.add_vision_span(at, px.grid.1 / m2, px.grid.2 / m2);
            let mut got = Vec::new();
            for (ci, c) in mm_ids.chunks(chunk).enumerate() {
                let base = ci * chunk;
                let rows: Vec<(usize, &[f32])> = (0..c.len())
                    .filter(|&i| base + i >= at && base + i < at + feats.len() / h)
                    .map(|i| (i, &feats[(base + i - at) * h..(base + i - at + 1) * h]))
                    .collect();
                let hs = m.forward_mm(&mut s, c, &rows, &[], &mut Vec::new());
                got.extend(m.logits(&hs, c.len()));
            }
            report(&format!("image prompt (passes of {chunk})"), &got, &mref, vocab);
        }
    }
    // A video (`video_rgb`, `video_indices`, `video_pixels`, `video_features`, `video_ids`,
    // `video_logits`): GLM-5.4's video processor, tower and prompt.
    if st.info("video_features").is_some() {
        use oxinfer::glm_loop_vision::{GlmVisionConfig, GlmVisionTower, preprocess_video, sample_frames};
        let vc = GlmVisionConfig::load(&dir)?.context("no vision_config")?;
        let tower = GlmVisionTower::load(vc.clone(), &files)?;
        let info = st.info("video_rgb").context("video_rgb")?;
        let (nf, vh, vw) = (info.shape[0], info.shape[1], info.shape[2]);
        let rgb = st.bytes("video_rgb")?;
        let fps = f64::from_le_bytes(st.bytes("video_fps")?[..8].try_into()?);
        let idx = sample_frames(nf, fps, vc.video_fps, vc.video_max_frames);
        let want: Vec<usize> = i64s(&st, "video_indices")?.iter().map(|&i| i as usize).collect();
        println!("video frames: {idx:?} (reference {want:?})");
        let frames: Vec<&[u8]> = idx.iter().map(|&i| &rgb[i * vh * vw * 3..(i + 1) * vh * vw * 3]).collect();
        let px = preprocess_video(&frames, vw, vh, &vc, 0)?;
        let pref = f32s(&st, "video_pixels")?;
        let pd = pref.iter().zip(&px.data).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!(
            "video pixels: grid {:?}, {} values (reference {}), max diff {pd:.3e}",
            px.grid,
            px.data.len(),
            pref.len()
        );
        let feats = tower.encode(&px);
        let fref = f32s(&st, "video_features")?;
        let fd = fref.iter().zip(&feats).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("video features: {} tokens, max diff {fd:.3e}", feats.len() / m.cfg.hidden_size);
        let vids = i64s(&st, "video_ids")?;
        let vref = f32s(&st, "video_logits")?;
        let h = m.cfg.hidden_size;
        let m2 = vc.spatial_merge_size;
        let (gh, gw) = (px.grid.1 / m2, px.grid.2 / m2);
        let mut s = m.new_session();
        let mut k = 0;
        let mut rows: Vec<(usize, &[f32])> = Vec::new();
        let mut i = 0;
        while i < vids.len() {
            if vids[i] == vc.image_token_id {
                s.add_vision_span(i, gh, gw);
                for j in 0..gh * gw {
                    rows.push((i + j, &feats[(k + j) * h..(k + j + 1) * h]));
                }
                k += gh * gw;
                i += gh * gw;
            } else {
                i += 1;
            }
        }
        let hs = m.forward_mm(&mut s, &vids, &rows, &[], &mut Vec::new());
        report("video prompt", &m.logits(&hs, vids.len()), &vref, vocab);
    }
    if let Some((ddir, dref)) = draft {
        check_draft(&m, Path::new(&ddir), Path::new(&dref), &ids)?;
    }
    if let Some(path) = dump {
        let bytes: Vec<u8> = ours.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&path, bytes).with_context(|| format!("write {path}"))?;
    }
    Ok(())
}

/// A DFlash-2 draft against `tools/glm_loop_dflash2_tiny.py`'s reference (see the header).
fn check_draft(m: &Glm5Model, ddir: &Path, dref: &Path, ids: &[u32]) -> Result<()> {
    use oxinfer::dspark::Dspark;
    let st = SafeTensors::open(dref, true)?;
    let n = i64s(&st, "draft_n")?[0] as usize;
    let anchor = i64s(&st, "draft_anchor")?[0];
    let fref = f32s(&st, "draft_feats")?;
    let cref = i64s(&st, "draft_cand")?;
    let sref = f32s(&st, "draft_scores")?;
    let tref = i64s(&st, "draft_tokens")?;
    let dfiles = ModelFiles::open(ddir, true)?;
    let d = Dspark::load(ddir, &dfiles, m.cfg.hidden_size, m.cfg.vocab_size, oxinfer::model::Quant::Bf16)?;
    d.check_layers(m.cfg.slots())?;
    println!(
        "draft: target layers {:?} of {} slots, block {}, windows {:?}, causal {:?}, {:?}",
        d.cfg.target_layers,
        m.cfg.slots(),
        d.cfg.block_size,
        d.cfg.windows,
        d.cfg.causal,
        d.cfg.dflash2
    );
    let mut sess = m.new_session();
    let mut feats = Vec::new();
    m.forward_capture(&mut sess, &ids[..n], &d.cfg.target_layers, &mut feats);
    let fd = feats.iter().zip(&fref).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let big = fref.iter().fold(0f32, |a, b| a.max(b.abs()));
    println!("draft features: {} values, max diff {fd:.3e} (largest value {big:.2})", fref.len());
    let mut ds = d.new_session();
    d.inject(&mut ds, &feats, n);
    let k = d.cfg.max_draft();
    let (logits, toks) = d.draft_logits(m, &mut ds, anchor, k);
    let vocab = m.cfg.vocab_size;
    let kk = cref.len() / k;
    let (mut same_cands, mut max_score) = (0, 0f32);
    for r in 0..k {
        let row = &logits[r * vocab..(r + 1) * vocab];
        let mut ours: Vec<u32> = (0..vocab as u32).filter(|&c| row[c as usize].is_finite()).collect();
        let mut want = cref[r * kk..(r + 1) * kk].to_vec();
        ours.sort();
        want.sort();
        same_cands += usize::from(ours == want);
        for (j, &c) in cref[r * kk..(r + 1) * kk].iter().enumerate() {
            max_score = max_score.max((row[c as usize] - sref[r * kk + j]).abs());
        }
    }
    println!(
        "draft: same candidates {same_cands}/{k}, max score diff {max_score:.3e}, tokens {toks:?} (reference {tref:?}): {}",
        if toks == tref { "same" } else { "DIFFERENT" }
    );
    Ok(())
}
