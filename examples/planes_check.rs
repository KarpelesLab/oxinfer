//! What the int8 planes of the CPU decode kernels' activations (`oxinfer::quant::ActPlanes`)
//! buy and cost on a model, against the model's own float pass:
//!
//! ```text
//! planes_check MODEL PROMPT.txt.. [--family inkling|qwen|glm|mistral|deepseek|raon|ripple|text] [--quant q8|q4|bf16]
//!     [-n 200] [--planes 1,2,3] [--rounds 2] [--threads N] [--random LEN,SEEDS] [--sevens] [--prof] [--after G] [--gemm fast,int8x2,int8x3,int8,f32]
//!     [--device auto|exact --dump DIR [--name NAME] [--split K]] [--check DIR [--at STEP] [--list KL]]
//! ```
//!
//! `MODEL` may be `tiny:KIND`: a tiny random checkpoint written by the library (`inkling`,
//! `qwen-moe`, `qwen-dense`, `qwen4`, `deepseek4`, `deepseek41`, `minicpm`), run with `--random`.
//!
//! For each prompt (a file's text as the tokenizer gives it; `--random LEN,SEEDS`: SEEDS prompts
//! of LEN random tokens, for a tiny checkpoint without a tokenizer), on the CPU:
//!
//! * the prompt in one pass on the exact prompt kernels (float activations): the reference;
//! * for each number of planes, `-n` greedy tokens one step at a time after that pass (tok/s:
//!   the rounds run the settings in turn), then the prompt and those tokens in one float pass:
//!   the KL divergence of each step's distribution from the float pass's at the same position,
//!   the largest logit difference over the logits' scale, how many steps keep the float pass's
//!   top token, and the first step whose token is not the float pass's choice (where this
//!   greedy text parts from the float one; `-` when it is the float pass's greedy text);
//! * `--sevens`: the prompt in passes of 7 (the decode kernels) against the reference
//!   (`--prof`: with the profile of each, and of the steps);
//! * `--after G`: the steps start from a prompt pass on the prompt GEMM `G` instead of the
//!   reference's (what a rounded prompt leaves in the caches, against the float text);
//! * `--gemm G,..`: the prompt in one pass on each prompt GEMM (`OXINFER_PREFILL_GEMM`'s
//!   values) against the reference, and its tok/s.
//!
//! `--device G --dump DIR` instead runs each prompt as the engine does on the accelerator, with
//! the prompt GEMM `G` (`auto`: the default prompt; `exact`: the precise one; one a process: a
//! plan is built once): the prompt in the engine's chunks, then `-n` greedy steps, the tokens
//! and their logits written to `DIR` as run `NAME` (`--name`, default `G`; `--split K`: the
//! prompt's first K tokens as the prompt and the others as steps, to find the position where
//! the prompt's kernels and the steps' part). `--check DIR`, in
//! a process of its own (on the CPU), runs each prompt the same way on the CPU and then, for
//! the CPU's run and every run in `DIR`, the prompt and the run's own text in one float pass as
//! its reference: the steps' KL from that pass, where the text parts from the float text and
//! from the CPU's, and that step's candidates (`--at STEP`: another step's too; `--list KL`: the steps further
//! than `KL` from the float pass), which says
//! whether the CPU or the device is nearer the float pass where they part.

use anyhow::{Context, Result, bail};
use oxinfer::kernels::{PrefillGemm, set_prefill_gemm};
use oxinfer::model::Quant;
use oxinfer::quant::ActPlanes;
use oxinfer::safetensors::ModelFiles;
use std::time::Instant;

/// The CLI's allocator (large buffers on transparent huge pages, Linux), so the tool measures
/// what the CLI runs.
#[cfg(target_os = "linux")]
#[global_allocator]
static ALLOC: oxinfer::huge_alloc::HugeAlloc = oxinfer::huge_alloc::HugeAlloc;

/// A language model as this tool runs it.
trait Lm {
    type Sess: Clone;
    fn session(&self) -> Self::Sess;
    /// `ids` appended in passes of `chunk`: the logits of every position, `[t, vocab]`.
    fn pass(&self, s: &mut Self::Sess, ids: &[u32], chunk: usize) -> Vec<f32>;
    /// One token: the next token's logits.
    fn step(&self, s: &mut Self::Sess, id: u32) -> Vec<f32>;
    fn vocab(&self) -> usize;
    /// `n` planes for the decode products (the output head two at most).
    fn planes(&mut self, n: usize);
    /// A prompt as the engine reads it (its chunks, the prompt's kernels and plans): the
    /// logits after its last token.
    fn prompt(&self, s: &mut Self::Sess, ids: &[u32], chunk: usize) -> Vec<f32> {
        let rows = oxinfer::kernels::lm_prefill(|| self.pass(s, ids, chunk));
        rows[rows.len() - self.vocab()..].to_vec()
    }
}

/// [`Lm::prompt`] of the engine's own prefill.
fn engine_prompt<M: oxinfer::generate::TextLm>(m: &M, s: &mut M::Sess, ids: &[u32], chunk: usize) -> Vec<f32> {
    let hs = oxinfer::generate::prefill(m, s, ids, chunk, &[]);
    let h = m.hidden_size();
    m.logits(&hs[hs.len() - h..], 1)
}

/// The model types whose planes are the process's (`oxinfer::quant::set_act_planes`).
macro_rules! lm_global {
    ($ty:ty, $sess:ty, $hidden:ident, $vocab:expr) => {
        impl Lm for $ty {
            type Sess = $sess;
            fn session(&self) -> $sess {
                self.new_session()
            }
            fn pass(&self, s: &mut $sess, ids: &[u32], chunk: usize) -> Vec<f32> {
                let mut out = Vec::new();
                for c in ids.chunks(chunk) {
                    let hs = self.$hidden(s, c);
                    out.extend(self.logits(&hs, c.len()));
                }
                out
            }
            fn step(&self, s: &mut $sess, id: u32) -> Vec<f32> {
                self.forward(s, &[id])
            }
            fn vocab(&self) -> usize {
                #[allow(clippy::redundant_closure_call)]
                ($vocab)(self)
            }
            fn planes(&mut self, n: usize) {
                oxinfer::quant::set_act_planes(Some(ActPlanes::all(n)));
            }
        }
    };
}

lm_global!(
    oxinfer::glm5::Glm5Model<'_>,
    oxinfer::glm5::Glm5Session,
    forward_hidden,
    |m: &oxinfer::glm5::Glm5Model| m.cfg.vocab_size
);
/// The families whose only pass is `forward_hidden_mm`, their planes the process's.
macro_rules! lm_global_mm {
    ($ty:ty, $sess:ty) => {
        impl Lm for $ty {
            type Sess = $sess;
            fn session(&self) -> $sess {
                self.new_session()
            }
            fn pass(&self, s: &mut $sess, ids: &[u32], chunk: usize) -> Vec<f32> {
                let mut out = Vec::new();
                for c in ids.chunks(chunk) {
                    let hs = self.forward_hidden_mm(s, c, &[]);
                    out.extend(self.logits(&hs, c.len()));
                }
                out
            }
            fn step(&self, s: &mut $sess, id: u32) -> Vec<f32> {
                let hs = self.forward_hidden_mm(s, &[id], &[]);
                self.logits(&hs, 1)
            }
            fn vocab(&self) -> usize {
                self.cfg.vocab_size
            }
            fn planes(&mut self, n: usize) {
                oxinfer::quant::set_act_planes(Some(ActPlanes::all(n)));
            }
        }
    };
}
lm_global_mm!(oxinfer::raon::RaonModel<'_>, oxinfer::raon::RaonSession);
lm_global_mm!(oxinfer::ripple::RippleModel<'_>, oxinfer::ripple::RippleSession);

impl Lm for oxinfer::deepseek4::DeepSeek4Model<'_> {
    type Sess = oxinfer::deepseek4::DeepSeek4Session;
    fn session(&self) -> Self::Sess {
        self.new_session()
    }
    fn pass(&self, s: &mut Self::Sess, ids: &[u32], chunk: usize) -> Vec<f32> {
        let mut out = Vec::new();
        for c in ids.chunks(chunk) {
            let hs = self.forward_hidden(s, c);
            out.extend(self.logits(&hs, c.len()));
        }
        out
    }
    fn step(&self, s: &mut Self::Sess, id: u32) -> Vec<f32> {
        self.forward(s, &[id])
    }
    fn vocab(&self) -> usize {
        self.cfg.vocab_size
    }
    fn planes(&mut self, n: usize) {
        self.act_planes = (ActPlanes::all(n), n.min(oxinfer::deepseek4::HEAD_PLANES));
    }
}
impl Lm for oxinfer::model::Model<'_> {
    type Sess = oxinfer::model::Session;
    fn session(&self) -> Self::Sess {
        self.new_session()
    }
    fn pass(&self, s: &mut Self::Sess, ids: &[u32], chunk: usize) -> Vec<f32> {
        let mut out = Vec::new();
        for c in ids.chunks(chunk) {
            let hs = self.forward_hidden(s, c);
            out.extend(self.logits(&hs, c.len()));
        }
        out
    }
    fn step(&self, s: &mut Self::Sess, id: u32) -> Vec<f32> {
        self.forward(s, &[id])
    }
    fn vocab(&self) -> usize {
        self.cfg.vocab_size
    }
    fn planes(&mut self, n: usize) {
        self.act_planes = Some((ActPlanes::all(n), n.min(oxinfer::model::HEAD_PLANES)));
    }
    fn prompt(&self, s: &mut Self::Sess, ids: &[u32], chunk: usize) -> Vec<f32> {
        engine_prompt(self, s, ids, chunk)
    }
}

impl Lm for oxinfer::mistral4::Mistral4Model<'_> {
    type Sess = oxinfer::mistral4::Mistral4Session;
    fn session(&self) -> Self::Sess {
        self.new_session()
    }
    fn pass(&self, s: &mut Self::Sess, ids: &[u32], chunk: usize) -> Vec<f32> {
        let mut out = Vec::new();
        for c in ids.chunks(chunk) {
            let hs = self.forward_hidden_mm(s, c, &[]);
            out.extend(self.logits(&hs, c.len()));
        }
        out
    }
    fn step(&self, s: &mut Self::Sess, id: u32) -> Vec<f32> {
        self.forward(s, &[id])
    }
    fn vocab(&self) -> usize {
        self.cfg.vocab_size
    }
    fn planes(&mut self, n: usize) {
        oxinfer::quant::set_act_planes(Some(ActPlanes::all(n)));
    }
}

impl Lm for oxinfer::qwen::QwenModel<'_> {
    type Sess = oxinfer::qwen::QwenSession;
    fn session(&self) -> Self::Sess {
        self.new_session()
    }
    fn pass(&self, s: &mut Self::Sess, ids: &[u32], chunk: usize) -> Vec<f32> {
        let mut out = Vec::new();
        for c in ids.chunks(chunk) {
            let hs = self.forward_hidden_mm(s, c, &[]);
            out.extend(self.logits(&hs, c.len()));
        }
        out
    }
    fn step(&self, s: &mut Self::Sess, id: u32) -> Vec<f32> {
        self.forward(s, &[id])
    }
    fn vocab(&self) -> usize {
        self.cfg.vocab_size
    }
    fn planes(&mut self, n: usize) {
        self.act_planes = Some((ActPlanes::all(n), n.min(oxinfer::qwen::HEAD_PLANES)));
    }
    fn prompt(&self, s: &mut Self::Sess, ids: &[u32], chunk: usize) -> Vec<f32> {
        engine_prompt(self, s, ids, chunk)
    }
}

impl Lm for oxinfer::inkling::Inkling2Model<'_> {
    type Sess = oxinfer::inkling::Inkling2Session;
    fn session(&self) -> Self::Sess {
        self.new_session()
    }
    fn pass(&self, s: &mut Self::Sess, ids: &[u32], chunk: usize) -> Vec<f32> {
        let mut out = Vec::new();
        for c in ids.chunks(chunk) {
            let hs = self.forward_capture(s, c, &[], &[], &mut Vec::new());
            out.extend(self.logits(&hs, c.len()));
        }
        out
    }
    fn step(&self, s: &mut Self::Sess, id: u32) -> Vec<f32> {
        self.forward(s, &[id])
    }
    fn vocab(&self) -> usize {
        self.cfg.unpadded_vocab_size
    }
    fn planes(&mut self, n: usize) {
        self.act_planes = (ActPlanes::all(n), n.min(oxinfer::inkling::HEAD_PLANES));
    }
}

struct Opts {
    n: usize,
    planes: Vec<usize>,
    rounds: usize,
    sevens: bool,
    prof: bool,
    gemm: Vec<(String, PrefillGemm)>,
    after: Option<(String, PrefillGemm)>,
    /// `--device` / `--name`: the name of the accelerator's run in `--dump`'s folder.
    device: Option<String>,
    dump: Option<String>,
    /// `--check`: the folder of the runs to compare with the CPU's float pass.
    check: Option<String>,
    /// `--split K` (with `--dump`): the prompt's first K tokens as the prompt, the others as steps.
    split: Option<usize>,
    /// `--list KL`: the steps of each run further than this from the float pass.
    list: Option<f64>,
    /// `--at`: the step whose candidates the device mode prints.
    at: Option<usize>,
}

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32
}

fn kl(p: &[f32], q: &[f32]) -> f64 {
    let lse = |v: &[f32]| {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + v.iter().filter(|t| t.is_finite()).map(|&t| (t as f64 - m).exp()).sum::<f64>().ln()
    };
    let (lp, lq) = (lse(p), lse(q));
    p.iter()
        .zip(q)
        .filter(|(a, b)| a.is_finite() && b.is_finite())
        .map(|(&a, &b)| {
            let pa = a as f64 - lp;
            pa.exp() * (pa - (b as f64 - lq))
        })
        .sum()
}

/// `got` against the float rows `want` (`[n, vocab]` each): mean / median / max KL, the largest
/// logit difference over the row's largest logit, rows with the same top token.
fn compare(want: &[f32], got: &[f32], vocab: usize) -> String {
    let mut k = Vec::new();
    let (mut far, mut same) = (0f32, 0);
    for (w, g) in want.chunks(vocab).zip(got.chunks(vocab)) {
        k.push(kl(w, g));
        let scale = w.iter().filter(|v| v.is_finite()).fold(0f32, |m, v| m.max(v.abs()));
        let d = w
            .iter()
            .zip(g)
            .filter(|(a, b)| a.is_finite() && b.is_finite())
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        far = far.max(d / scale);
        same += (argmax(w) == argmax(g)) as usize;
    }
    let n = k.len();
    let mean = k.iter().sum::<f64>() / n as f64;
    let moved = k.iter().filter(|v| **v > 1e-4).count();
    k.sort_by(f64::total_cmp);
    format!(
        "KL mean {mean:.2e} median {:.2e} max {:.2e} (over 1e-4: {moved}), logits {far:.1e} of scale, same top {same}/{n}",
        k[n / 2],
        k[n - 1]
    )
}

fn load_avg() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .map(|s| s.split(' ').take(3).collect::<Vec<_>>().join(" "))
        .unwrap_or_default()
}

/// The two best tokens of a row: `id logprob, id logprob`.
fn top_two(row: &[f32]) -> String {
    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = m + row
        .iter()
        .filter(|t| t.is_finite())
        .map(|&t| (t as f64 - m).exp())
        .sum::<f64>()
        .ln();
    let a = argmax(row) as usize;
    let b = (0..row.len())
        .filter(|&i| i != a)
        .max_by(|&i, &j| row[i].total_cmp(&row[j]))
        .unwrap();
    format!("{a} {:.3}, {b} {:.3}", row[a] as f64 - lse, row[b] as f64 - lse)
}

/// One run of `--device`: the prompt as the engine reads it, then `n` greedy steps. The tokens
/// (the prompt's next token first), the rows (`[n + 1, vocab]`) and the prompt's and the
/// steps' tok/s.
fn engine_run<M: Lm>(m: &M, ids: &[u32], n: usize, chunk: usize, split: Option<usize>) -> (Vec<u32>, Vec<f32>, f64, f64) {
    let mut s = m.session();
    let t0 = Instant::now();
    // (`--split K`: the prompt's tokens after the first K as steps.)
    let k = split.map_or(ids.len(), |k| k.clamp(1, ids.len()));
    let mut first = m.prompt(&mut s, &ids[..k], chunk);
    for &id in &ids[k..] {
        first = m.step(&mut s, id);
    }
    let pp = ids.len() as f64 / t0.elapsed().as_secs_f64();
    let (mut toks, mut rows) = (vec![argmax(&first)], first);
    let t0 = Instant::now();
    for i in 0..n {
        let l = m.step(&mut s, toks[i]);
        toks.push(argmax(&l));
        rows.extend(l);
    }
    (toks, rows, pp, n as f64 / t0.elapsed().as_secs_f64())
}

fn le_bytes<T: Copy, const N: usize>(v: &[T], f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    v.iter().flat_map(|&x| f(x)).collect()
}

/// `--device G --dump DIR`: the accelerator's run of each prompt, written to `DIR` for `--check`
/// (a process with an accelerator has no float pass of the CPU to compare with: the pool's
/// threads dispatch to the device whatever the calling thread asks).
fn dump_device<M: Lm>(m: &M, prompts: &[(String, Vec<u32>)], o: &Opts, dir: &str) -> Result<()> {
    anyhow::ensure!(oxinfer::gpu::active().is_some(), "--device: no accelerator");
    std::fs::create_dir_all(dir)?;
    let run = o.device.as_deref().unwrap_or("auto");
    for (name, ids) in prompts {
        let chunk = oxinfer::generate::default_prefill_chunk(false, true, false);
        let (toks, rows, pp, tg) = engine_run(m, ids, o.n, chunk, o.split);
        std::fs::write(format!("{dir}/{name}.{run}.ids"), le_bytes(&toks, u32::to_le_bytes))?;
        std::fs::write(format!("{dir}/{name}.{run}.rows"), le_bytes(&rows, f32::to_le_bytes))?;
        println!(
            "{name}, device, {run}: {} tokens, prompt {pp:.1} tok/s, steps {tg:.2} tok/s (load {})",
            ids.len(),
            load_avg()
        );
    }
    Ok(())
}

/// `--check DIR`: see the module documentation.
fn check_device<M: Lm>(m: &M, prompts: &[(String, Vec<u32>)], o: &Opts, dir: &str) -> Result<()> {
    let vocab = m.vocab();
    for (name, ids) in prompts {
        println!("## {name}: {} tokens (load {})", ids.len(), load_avg());
        set_prefill_gemm(PrefillGemm::Auto);
        let (toks, rows, pp, tg) = engine_run(m, ids, o.n, oxinfer::generate::default_prefill_chunk(false, false, false), None);
        println!("cpu: prompt {pp:.1} tok/s, steps {tg:.2} tok/s");
        let mut runs = vec![("cpu".to_string(), toks, rows)];
        let mut found: Vec<String> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .filter_map(|f| Some(f.strip_prefix(&format!("{name}."))?.strip_suffix(".ids")?.to_string()))
            .collect();
        found.sort();
        for g in found {
            let read = |ext: &str| std::fs::read(format!("{dir}/{name}.{g}.{ext}"));
            let toks: Vec<u32> = read("ids")?.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
            let rows: Vec<f32> = read("rows")?.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
            anyhow::ensure!(
                toks.len() == o.n + 1 && rows.len() == (o.n + 1) * vocab,
                "{name}.{g}: not a run of {} steps",
                o.n
            );
            runs.push((format!("device, {g}"), toks, rows));
        }
        set_prefill_gemm(PrefillGemm::Exact);
        for (run, toks, rows) in &runs {
            // The prompt and this run's text in one float pass: row `i` of `float` is the
            // distribution `rows`' row `i` rounds (after the prompt, after each token).
            let mut all = ids.clone();
            all.extend(&toks[..o.n]);
            let float = m.pass(&mut m.session(), &all, all.len());
            let float = &float[(ids.len() - 1) * vocab..];
            let part = (0..=o.n).find(|&i| argmax(&float[i * vocab..(i + 1) * vocab]) != toks[i]);
            let from_cpu = (0..=o.n).find(|&i| runs[0].1[i] != toks[i]);
            println!(
                "{run}: {}; parts from the float text at {}, from the CPU's at {}",
                compare(float, rows, vocab),
                part.map_or("-".to_string(), |i| format!("step {i}")),
                from_cpu.map_or("-".to_string(), |i| format!("step {i}")),
            );
            if let Some(over) = o.list {
                let kls: Vec<String> = (0..=o.n)
                    .map(|i| (i, kl(&float[i * vocab..(i + 1) * vocab], &rows[i * vocab..(i + 1) * vocab])))
                    .filter(|&(_, k)| k > over)
                    .map(|(i, k)| format!("{i}: {k:.1e}"))
                    .collect();
                println!("  steps over {over:.0e}: {}", kls.join(", "));
            }
            let mut at: Vec<usize> = o.at.iter().copied().chain(part).chain(from_cpu).filter(|&i| i <= o.n).collect();
            at.sort_unstable();
            at.dedup();
            for at in at {
                let (f, r) = (&float[at * vocab..(at + 1) * vocab], &rows[at * vocab..(at + 1) * vocab]);
                println!(
                    "  step {at}: KL {:.2e}; float pass {}; this run {}",
                    kl(f, r),
                    top_two(f),
                    top_two(r)
                );
            }
        }
    }
    Ok(())
}

fn run<M: Lm>(m: &mut M, prompts: &[(String, Vec<u32>)], o: &Opts) {
    match (&o.dump, &o.check) {
        (Some(d), _) => return dump_device(m, prompts, o, d).expect("--dump"),
        (_, Some(d)) => return check_device(m, prompts, o, d).expect("--check"),
        _ => {}
    }
    let vocab = m.vocab();
    for (name, ids) in prompts {
        println!("## {name}: {} tokens (load {})", ids.len(), load_avg());
        set_prefill_gemm(PrefillGemm::Exact);
        let mut s0 = m.session();
        let reference = m.pass(&mut s0, ids, ids.len());
        let mut first = argmax(&reference[(ids.len() - 1) * vocab..]);
        if let Some((gname, g)) = &o.after {
            // The steps after a prompt on this GEMM (the float passes stay the reference).
            set_prefill_gemm(*g);
            s0 = m.session();
            let l = oxinfer::kernels::lm_prefill(|| m.pass(&mut s0, ids, ids.len()));
            set_prefill_gemm(PrefillGemm::Exact);
            let mine = argmax(&l[(ids.len() - 1) * vocab..]);
            println!(
                "steps after a prompt on {gname}: its first token is {}",
                if mine == first {
                    "the float pass's"
                } else {
                    "another (parts at once)"
                }
            );
            first = mine;
        }
        if o.n > 0 {
            // Greedy steps, the settings in turn each round.
            let mut texts: Vec<(Vec<u32>, Vec<f32>)> = vec![Default::default(); o.planes.len()];
            let mut speeds = vec![Vec::new(); o.planes.len()];
            for round in 0..o.rounds {
                for (pi, &p) in o.planes.iter().enumerate() {
                    m.planes(p);
                    let mut s = s0.clone();
                    let (mut toks, mut rows) = (vec![first], Vec::with_capacity(o.n * vocab));
                    oxinfer::prof::reset();
                    let t0 = Instant::now();
                    for i in 0..o.n {
                        let l = m.step(&mut s, toks[i]);
                        toks.push(argmax(&l));
                        rows.extend(l);
                    }
                    speeds[pi].push(o.n as f64 / t0.elapsed().as_secs_f64());
                    if o.prof && round == 0 {
                        eprintln!("[{p} planes, steps]");
                        oxinfer::prof::report(t0.elapsed().as_secs_f64(), o.n);
                    }
                    if round == 0 {
                        texts[pi] = (toks, rows);
                    } else {
                        assert_eq!(texts[pi].0, toks, "{p} planes: another text in round {round}");
                    }
                }
            }
            for (pi, &p) in o.planes.iter().enumerate() {
                let (toks, rows) = &texts[pi];
                // The prompt and this text in one float pass.
                let mut all = ids.clone();
                all.extend(&toks[..o.n]);
                let float = m.pass(&mut m.session(), &all, all.len());
                let float = &float[ids.len() * vocab..];
                let part = (0..o.n).find(|&i| argmax(&float[i * vocab..(i + 1) * vocab]) != toks[i + 1]);
                let sp: Vec<String> = speeds[pi].iter().map(|v| format!("{v:.2}")).collect();
                println!(
                    "decode {p} planes: {}; parts from the float text at {}; tok/s {}",
                    compare(float, rows, vocab),
                    part.map_or("-".to_string(), |i| format!("step {i}")),
                    sp.join(" ")
                );
            }
        }
        if o.sevens {
            for &p in &o.planes {
                m.planes(p);
                oxinfer::prof::reset();
                let t0 = Instant::now();
                let got = m.pass(&mut m.session(), ids, 7);
                if o.prof {
                    oxinfer::prof::report(t0.elapsed().as_secs_f64(), ids.len());
                }
                println!(
                    "prompt in sevens, {p} planes: {}; {:.1} tok/s",
                    compare(&reference, &got, vocab),
                    ids.len() as f64 / t0.elapsed().as_secs_f64()
                );
            }
        }
        for round in 0..if o.gemm.is_empty() { 0 } else { o.rounds } {
            for (gname, g) in &o.gemm {
                set_prefill_gemm(*g);
                let t0 = Instant::now();
                let got = oxinfer::kernels::lm_prefill(|| m.pass(&mut m.session(), ids, ids.len()));
                let dt = t0.elapsed().as_secs_f64();
                println!(
                    "prompt GEMM {gname} ({:?}), round {round}: {}; {:.1} tok/s",
                    oxinfer::kernels::prefill_kernel(),
                    compare(&reference, &got, vocab),
                    ids.len() as f64 / dt
                );
            }
        }
        set_prefill_gemm(PrefillGemm::Exact);
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: planes_check MODEL PROMPT.txt.. [--family F] [--quant q8|q4|bf16] [-n 200] [--planes 1,2,3] [--rounds 2] [--threads N] [--random LEN,SEEDS] [--sevens] [--gemm fast,int8x2,int8x3,f32]";
    let model = args.next().context(usage)?;
    let mut o = Opts {
        n: 200,
        planes: vec![1, 2, 3],
        rounds: 2,
        sevens: false,
        prof: false,
        gemm: Vec::new(),
        after: None,
        device: None,
        dump: None,
        check: None,
        list: None,
        split: None,
        at: None,
    };
    let (mut family, mut quant, mut threads, mut random, mut files_in) = (None, Quant::Q8, None, None, Vec::new());
    while let Some(a) = args.next() {
        let mut val = || args.next().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "--family" => family = Some(val()?),
            "--quant" => {
                quant = match val()?.as_str() {
                    "q8" => Quant::Q8,
                    "q4" => Quant::Q4,
                    "bf16" => Quant::Bf16,
                    v => bail!("--quant {v}"),
                }
            }
            "-n" => o.n = val()?.parse()?,
            "--rounds" => o.rounds = val()?.parse()?,
            "--threads" => threads = Some(val()?.parse::<usize>()?),
            "--planes" => o.planes = val()?.split(',').map(str::parse).collect::<Result<_, _>>()?,
            "--random" => {
                let v = val()?;
                let (l, s) = v.split_once(',').context("--random LEN,SEEDS")?;
                random = Some((l.parse::<usize>()?, s.parse::<u64>()?));
            }
            "--sevens" => o.sevens = true,
            "--prof" => o.prof = true,
            "--after" => {
                let g = val()?;
                o.after = Some((g.clone(), g.parse()?));
            }
            "--gemm" => {
                for g in val()?.split(',') {
                    o.gemm.push((g.to_string(), g.parse()?));
                }
            }
            "--device" => {
                // (Before the model loads and its plans are built: both keep the choice.)
                let g = val()?;
                set_prefill_gemm(g.parse()?);
                o.device.get_or_insert(g);
            }
            "--name" => o.device = Some(val()?),
            "--dump" => o.dump = Some(val()?),
            "--check" => o.check = Some(val()?),
            "--list" => o.list = Some(val()?.parse()?),
            "--split" => o.split = Some(val()?.parse()?),
            "--at" => o.at = Some(val()?.parse()?),
            _ => files_in.push(a),
        }
    }
    anyhow::ensure!(o.device.is_some() == o.dump.is_some(), "--device G goes with --dump DIR");
    let pref = if o.dump.is_none() {
        oxinfer::platform::DevicePref::Cpu
    } else {
        oxinfer::platform::DevicePref::Auto
    };
    oxinfer::gpu::init(&oxinfer::platform::detect(), pref)?;
    oxinfer::pool::init(threads.unwrap_or_else(oxinfer::pool::default_threads));
    // `tiny:KIND`: a tiny random checkpoint of the library's own, written to a temporary folder.
    let tiny = model
        .strip_prefix("tiny:")
        .map(|k| (k.to_string(), oxinfer::testdir::path(&format!("planes-{k}"))));
    if let Some((kind, d)) = &tiny {
        match kind.as_str() {
            "inkling" => oxinfer::inkling::tiny::write_tiny_metal_wide(d, 7)?,
            "qwen-moe" => oxinfer::qwen::tiny::write(d, true, false)?,
            "qwen-dense" => oxinfer::qwen::tiny::write(d, false, false)?,
            "qwen4" => oxinfer::qwen::tiny::write_qwen4(d, false)?,
            // (Widths of multiples of 32, so that the matrices are quantized at load.)
            "deepseek4" => drop(oxinfer::deepseek4::tiny::write_v4(
                d,
                serde_json::json!({
                    "hidden_size": 256, "num_attention_heads": 8, "head_dim": 512, "qk_rope_head_dim": 64,
                    "q_lora_rank": 64, "o_lora_rank": 64, "n_routed_experts": 16, "num_experts_per_tok": 4,
                    "moe_intermediate_size": 64, "index_n_heads": 32, "index_head_dim": 128, "sliding_window": 4,
                }),
            )?),
            "deepseek41" => drop(oxinfer::deepseek4::tiny::write_v41(
                d,
                serde_json::json!({
                    "hidden_size": 256, "num_attention_heads": 8, "head_dim": 512, "qk_rope_head_dim": 64,
                    "q_lora_rank": 64, "o_lora_rank": 64, "n_routed_experts": 16, "num_experts_per_tok": 4,
                    "moe_intermediate_size": 64, "index_n_heads": 32, "index_head_dim": 128,
                    "engram_head_dim": 16, "sliding_window": 4,
                }),
            )?),
            "minicpm" => oxinfer::minicpm::tiny::write(d)?,
            k => bail!("tiny:{k}: inkling, qwen-moe, qwen-dense, qwen4, deepseek4, deepseek41 or minicpm"),
        }
        if family.is_none() {
            family = Some(kind.split(['-', '4']).next().unwrap_or("qwen").replace("minicpm", "qwen"));
        }
    }
    let dir = match &tiny {
        Some((_, d)) => d.clone(),
        None => oxinfer::engine::resolve_model(&model, None)?,
    };
    let low = dir.to_string_lossy().to_lowercase();
    let family = family.unwrap_or_else(|| {
        ["inkling", "glm", "mistral", "deepseek", "ernie", "gemma", "llama", "raon", "ripple"]
            .iter()
            .find(|f| low.contains(*f))
            .unwrap_or(&"qwen")
            .to_string()
    });
    let files = ModelFiles::open(&dir, true)?;
    // The prompts: files' texts, or random tokens below `vocab`.
    let prompts = |vocab: usize| -> Result<Vec<(String, Vec<u32>)>> {
        let mut out = Vec::new();
        if let Some((len, seeds)) = random {
            for seed in 0..seeds {
                let mut x = 0x9e3779b97f4a7c15u64.wrapping_mul(seed + 1);
                let ids = (0..len)
                    .map(|_| {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        (x % vocab as u64) as u32
                    })
                    .collect();
                out.push((format!("random {seed}"), ids));
            }
        }
        if !files_in.is_empty() {
            let tok = oxinfer::engine::load_tokenizer(&dir)?;
            for f in &files_in {
                let text = std::fs::read_to_string(f).with_context(|| format!("read {f}"))?;
                let ids = tok
                    .encode(text.trim_end(), true)
                    .map_err(|e| anyhow::anyhow!("encode: {e}"))?
                    .get_ids()
                    .to_vec();
                anyhow::ensure!(ids.len() >= 16, "{f}: {} tokens, a prompt needs 16 for a float pass", ids.len());
                out.push((f.rsplit('/').next().unwrap_or(f).to_string(), ids));
            }
        }
        Ok(out)
    };
    println!("# {} ({family}), {} threads", dir.display(), oxinfer::pool::threads());
    macro_rules! go {
        ($m:expr) => {{
            let mut m = $m;
            let p = prompts(m.vocab())?;
            run(&mut m, &p, &o);
        }};
    }
    match family.as_str() {
        "inkling" => go!(oxinfer::inkling::Inkling2Model::load(
            oxinfer::inkling::Inkling2Config::load(&dir)?,
            &files,
            quant
        )?),
        "glm" => go!(oxinfer::glm5::Glm5Model::load(
            oxinfer::glm5::Glm5Config::load(&dir)?,
            &files,
            quant
        )?),
        "mistral" => go!(oxinfer::mistral4::Mistral4Model::load(
            oxinfer::config::Mistral4Config::load(&dir)?,
            &files,
            quant
        )?),
        "deepseek" | "ernie" => go!(oxinfer::deepseek4::DeepSeek4Model::load(
            oxinfer::config::DeepSeek4Config::load(&dir)?,
            &files,
            quant
        )?),
        "text" | "gemma" | "llama" => go!(oxinfer::model::Model::load(
            oxinfer::config::TextConfig::load(&dir)?,
            &files,
            quant
        )?),
        "raon" => go!(oxinfer::raon::RaonModel::load(
            oxinfer::raon::RaonConfig::load(&dir)?,
            &files,
            quant
        )?),
        "ripple" => go!(oxinfer::ripple::RippleModel::load(
            oxinfer::ripple::RippleConfig::load(&dir)?,
            &files,
            quant
        )?),
        "qwen" => go!(oxinfer::qwen::QwenModel::load(
            oxinfer::config::QwenConfig::load(&dir)?,
            &files,
            quant
        )?),
        f => bail!("--family {f}"),
    }
    if let Some((_, d)) = &tiny {
        std::fs::remove_dir_all(d).ok();
    }
    Ok(())
}
