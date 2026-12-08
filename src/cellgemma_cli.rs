//! `oxinfer --model google/cellgemma-e4b --perturb k562 --knockdown MYC`: CellGemma's
//! perturbation response prediction (the generated `+GENE` / `-GENE` list, then the dataset's
//! expression decoder) through `oxinfer::cellgemma` and `Engine::perturb`.

use crate::Args;
use anyhow::{Context, Result, bail};
use oxinfer::cellgemma::{Control, ControlSpec, Drug, PerturbationRequest};
use oxinfer::engine::{Engine, EngineOptions, Flow};
use std::io::{Read, Write};
use std::path::PathBuf;

/// CellGemma flags.
#[derive(Default, Debug)]
pub struct CellArgs {
    /// `--perturb DECODER`.
    pub decoder: Option<String>,
    /// `--perturb-json FILE`.
    pub json: Option<PathBuf>,
    pub perturbation: Option<String>,
    pub knockdown: Vec<String>,
    pub drug: Option<String>,
    pub smiles: Option<String>,
    pub concentration: Option<String>,
    pub sample: Option<usize>,
    pub sample_set: Option<String>,
    pub control: Option<PathBuf>,
    pub target_text: Option<PathBuf>,
    pub out: Option<PathBuf>,
    pub top: Option<usize>,
}

impl CellArgs {
    /// Takes `flag` (with its value from `val`) if it is a CellGemma flag.
    pub fn parse(&mut self, flag: &str, val: &mut dyn FnMut() -> Result<String>) -> Result<bool> {
        match flag {
            "--perturb" => self.decoder = Some(val()?),
            "--perturb-json" => self.json = Some(PathBuf::from(val()?)),
            "--perturbation" => self.perturbation = Some(val()?),
            "--knockdown" => self.knockdown.push(val()?),
            "--drug" => self.drug = Some(val()?),
            "--smiles" => self.smiles = Some(val()?),
            "--concentration" => self.concentration = Some(val()?),
            "--control-sample" => self.sample = Some(val()?.parse().context("--control-sample: a cell index")?),
            "--control-set" => self.sample_set = Some(val()?),
            "--control" => self.control = Some(PathBuf::from(val()?)),
            "--target-text" => self.target_text = Some(PathBuf::from(val()?)),
            "--perturb-out" => self.out = Some(PathBuf::from(val()?)),
            "--top-genes" => self.top = Some(val()?.parse().context("--top-genes: a number")?),
            _ => return Ok(false),
        }
        Ok(true)
    }
}

pub const USAGE: &str = "\
CellGemma (google/cellgemma-e4b; see docs/cellgemma.md): the expression response of a control\n\
cell to a perturbation, as ranked +GENE / -GENE text and the dataset decoder's vectors:\n\
\x20 --perturb DECODER    the dataset's expression decoder (k562, tahoe, norman, ...)\n\
\x20 --perturbation TEXT  the perturbation as written in training ({kg:GENE} is the gene's\n\
\x20                      knowledge-graph sentence), and / or:\n\
\x20 --knockdown GENE     a `Gene knockdown:` line with the gene's sentence (repeatable)\n\
\x20 --drug NAME          `Drug name:`, with --smiles S and --concentration C (e.g. \"0.5 uM\")\n\
\x20 --control-sample N   sample control cell N of controls_sample.json (default 0), of the\n\
\x20                      decoder's dataset or of --control-set NAME\n\
\x20 --control FILE       the control cell as JSON {\"genes\": [...], \"expression\": [...]}\n\
\x20 --target-text FILE   decode this model output instead of generating one\n\
\x20 --top-genes N        genes listed by |log-fold change| (default 20)\n\
\x20 --perturb-out FILE   write the whole response (vectors included) as JSON\n\
\x20 --perturb-json FILE  /v1/perturbations requests (an object, an array or one per line; - for\n\
\x20                      stdin); one JSON response per line\n\
\x20 sampling: the model card's (--temp 0.7, --top-k 64, --top-p 0.95, --max-tokens 8192)\n\
\x20 unless given; --seed N (default 42)\n";

/// Whether the command line asks for a CellGemma prediction.
pub fn wants(args: &Args) -> bool {
    args.cell.decoder.is_some() || args.cell.json.is_some()
}

fn read(path: &PathBuf) -> Result<String> {
    if path.as_os_str() == "-" {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s)?;
        return Ok(s);
    }
    std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))
}

pub fn run(args: &Args) -> Result<()> {
    let c = &args.cell;
    let mut opts = EngineOptions::default();
    opts.quant = args.quant;
    opts.mmap = args.mmap;
    opts.preload = args.preload;
    opts.device = args.device;
    opts.prefill_chunk = args.prefill_chunk;
    opts.cache_dir = args.cache_dir.clone();
    opts.stream_mode = match (args.stream, args.no_stream) {
        (true, _) => oxinfer::engine::StreamMode::On,
        (_, true) => oxinfer::engine::StreamMode::Off,
        _ => oxinfer::engine::StreamMode::Auto,
    };
    if !oxinfer::cellgemma::is_cellgemma(&args.model) {
        bail!(
            "{}: not a CellGemma checkpoint (no expression decoders in decoders/): --perturb needs google/cellgemma-e4b",
            args.model.display()
        );
    }
    let mut e = Engine::load(&args.model.to_string_lossy(), &opts)?;
    let info = e.info().clone();
    eprintln!(
        "[{} {} ({}, {}) on {}, loaded in {:.1}s | decoders: {}]",
        info.model_type,
        info.path.display(),
        info.format,
        info.quant.as_str(),
        info.device,
        info.load_secs,
        oxinfer::cellgemma::decoder_names(&info.path).join(", ")
    );
    let model = args
        .model
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .replacen("--", "/", 1);
    if let Some(path) = &c.json {
        let text = read(path)?;
        let reqs: Vec<serde_json::Value> = match serde_json::from_str::<serde_json::Value>(&text) {
            Ok(serde_json::Value::Array(a)) => a,
            Ok(v) => vec![v],
            Err(_) => text
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(serde_json::from_str)
                .collect::<Result<_, _>>()
                .context("parse the requests (a JSON object, an array, or one object per line)")?,
        };
        for r in &reqs {
            let mut r = r.clone();
            if r.get("model").is_none() {
                r["model"] = model.clone().into();
            }
            let out = e.perturb_json(&r)?;
            println!("{out}");
            eprintln!(
                "[{} | {} prompt tokens, {} generated, {:.1}s]",
                out["decoder"].as_str().unwrap_or_default(),
                out["usage"]["prompt_tokens"],
                out["usage"]["completion_tokens"],
                out["elapsed_seconds"].as_f64().unwrap_or_default()
            );
        }
        return Ok(());
    }
    let mut req = PerturbationRequest::new(c.decoder.clone().unwrap_or_default(), c.perturbation.clone().unwrap_or_default());
    req.knockdown = c.knockdown.clone();
    if let Some(name) = &c.drug {
        req.drug = Some(Drug {
            name: name.clone(),
            smiles: c.smiles.clone(),
            concentration: c.concentration.clone(),
        });
    } else if c.smiles.is_some() || c.concentration.is_some() {
        bail!("--smiles and --concentration go with --drug NAME");
    }
    if req.perturbation.trim().is_empty() && req.drug.is_none() && req.knockdown.is_empty() {
        bail!("--perturb needs a perturbation: --perturbation TEXT, --knockdown GENE or --drug NAME");
    }
    req.control = match &c.control {
        Some(path) => {
            if c.sample.is_some() || c.sample_set.is_some() {
                bail!("--control and --control-sample / --control-set exclude each other");
            }
            let v: serde_json::Value = serde_json::from_str(&read(path)?).with_context(|| format!("{}: not JSON", path.display()))?;
            let genes = serde_json::from_value(v["genes"].clone()).context("--control: genes, a list of gene symbols")?;
            let expression = serde_json::from_value(v["expression"].clone()).context("--control: expression, a list of numbers")?;
            ControlSpec::Given(Control::new(genes, expression).context("--control")?)
        }
        None => ControlSpec::Sample {
            dataset: c.sample_set.clone(),
            index: c.sample.unwrap_or(0),
        },
    };
    req.temperature = args.temperature_set.unwrap_or(oxinfer::cellgemma::TEMPERATURE);
    req.top_k = args.top_k;
    req.top_p = args.top_p;
    req.seed = Some(args.seed);
    req.max_tokens = args.max_tokens_set.unwrap_or(oxinfer::cellgemma::MAX_TOKENS);
    req.top = c.top.unwrap_or(oxinfer::cellgemma::TOP_GENES);
    if let Some(p) = &c.target_text {
        req.text = Some(read(p)?);
    }
    let mut out = std::io::stdout();
    let p = e.perturb(&req, &mut |d| {
        let _ = out.write_all(d.text.as_bytes());
        let _ = out.flush();
        Flow::Continue
    })?;
    if req.text.is_some() {
        print!("{}", p.text);
    }
    let r = &p.reconstruction;
    println!();
    println!(
        "\n{} up, {} down (of {} genes){}; largest predicted changes (log-fold change, expression, control):",
        r.up.len(),
        r.down.len(),
        p.genes.len(),
        p.control_id.as_deref().map(|i| format!(", control cell {i}")).unwrap_or_default()
    );
    for (g, l, x, c) in p.top(req.top) {
        println!("  {g:<12} {l:+.4}  {x:.4}  {c:.4}");
    }
    if p.completion_tokens > 0 {
        let s = e.stats();
        eprintln!(
            "[{} prompt tokens, prefill {:.2}s ({:.0} tok/s) | {} tokens ({}), decode {:.2}s ({:.1} tok/s)]",
            s.prompt_tokens,
            s.prefill_secs,
            s.prefill_tok_s(),
            s.generated_tokens,
            p.finish,
            s.decode_secs,
            s.decode_tok_s()
        );
    }
    if let Some(path) = &c.out {
        std::fs::write(path, p.to_json(&model, req.top, true).to_string()).with_context(|| format!("write {}", path.display()))?;
        eprintln!("[response written to {}]", path.display());
    }
    Ok(())
}
