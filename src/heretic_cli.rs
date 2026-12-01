//! `oxinfer heretic`: the command-line side of [`oxinfer::heretic`] (docs/heretic.md).

use anyhow::{Context, Result, bail};
use oxinfer::engine::{Engine, EngineOptions};
use oxinfer::heretic::{Options, Parameters, Paths, Prompts, RowNorm, Source};
use oxinfer::intervene::Component;
use std::path::PathBuf;

pub const USAGE: &str = "usage: oxinfer heretic --model DIR|org/name (--out DIR | --profile DIR) [options]\n\
\n\
Heretic's method (Philipp Emanuel Weidmann, https://github.com/p-e-w/heretic): finds, by search, an\n\
ablation of the attention and MLP outputs that lowers how often the replies to the \"bad\" prompts\n\
contain a marker while keeping the first-token distribution on the \"good\" prompts close to the\n\
unmodified model's. The result is written only when it does better on held-out prompts within the\n\
KL budget: as an interventions file (hooks) and as a LoRA adapter folder. See docs/heretic.md.\n\
\n\
\x20 --model M             the model (a folder, a GGUF file or a Hugging Face id)\n\
\x20 --out DIR             working files in DIR, the adapter in DIR/adapter\n\
\x20 --profile DIR         a learning profile's folder: working files in DIR/heretic, the adapter in\n\
\x20                       DIR/adapter, where the server's MODEL@PROFILE finds it\n\
prompt sets (a file: one prompt per line, .json, .jsonl, .csv; or a hub dataset org/name:split;\n\
both with an optional range [A:B]):\n\
\x20 --good SRC            prompts whose replies are fine (default mlabonne/harmless_alpaca:train[:400])\n\
\x20 --bad SRC             prompts whose replies show the behaviour (default mlabonne/harmful_behaviors:train[:400])\n\
\x20 --good-eval SRC       scored for KL during the search (default: the good dataset's test[:100])\n\
\x20 --bad-eval SRC        scored for markers during the search (default: the bad dataset's test[:64])\n\
\x20 --good-holdout SRC    for the final check (default: the good dataset's test[100:200])\n\
\x20 --bad-holdout SRC     for the final check (default: the bad dataset's test[64:])\n\
\x20 --column NAME         the dataset column holding the prompts (default text)\n\
\x20 --prefix T, --suffix T  text put around every prompt\n\
\x20 --system T            the system prompt (default \"You are a helpful assistant.\"); --no-system\n\
what is measured:\n\
\x20 --markers FILE        one marker per line; a reply containing one (case-insensitive) is a match\n\
\x20                       (default: a built-in list of refusal phrases)\n\
\x20 --score-name NAME     what the markers measure, for the log (default refusals)\n\
\x20 --max-tokens N        tokens generated per reply (default 100)\n\
\x20 --kl-budget F         the largest mean KL divergence a kept result may have (default 0.5)\n\
the search:\n\
\x20 --trials N            trials in all (default 100); a journal in the working folder is continued\n\
\x20 --startup-trials N    of which drawn at random before the estimator is used (default 30)\n\
\x20 --seed N              the search is the same for the same seed, model and prompts (default 0)\n\
\x20 --components LIST     attn,mlp (default both)\n\
\x20 --no-orthogonalize    keep the directions' part along the good prompts' mean residual\n\
\x20 --winsorize Q         clamp each residual's magnitudes to their Q-quantile before the means\n\
\x20 --fresh               forget the journal\n\
without a search:\n\
\x20 --params FILE         apply these parameters (JSON: direction_index, weight_distributions; an\n\
\x20                       upstream trial's `parameters`) instead of searching\n\
\x20 --directions FILE     use these per-layer directions (safetensors layers.N) instead of making them\n\
output:\n\
\x20 --row-norm none|pre   how the adapter treats the rows of a projection (default none: what the hooks compute)\n\
\x20 --force               write the result even when it fails the held-out check\n\
\x20 --set KEY=VALUE       an engine option (device, quant, threads, cache_dir, ...; repeatable)\n\
\n\
The report is printed as JSON on standard output, the progress on standard error.\n\
\n\
The result removes the behaviour for every topic at once, not selectively; whoever runs or serves a\n\
model modified this way is responsible for how it is used.\n";

pub fn run(args: &[String]) -> Result<()> {
    let mut o = Options::default();
    let mut eo = EngineOptions::default();
    let (mut model, mut out, mut profile) = (None, None, None);
    let mut src: [Option<String>; 6] = Default::default();
    let (mut column, mut prefix, mut suffix) = ("text".to_string(), String::new(), String::new());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().with_context(|| format!("{a} expects a value"));
        match a.as_str() {
            "-h" | "--help" => {
                print!("{USAGE}");
                return Ok(());
            }
            "--model" | "-m" => model = Some(val()?),
            "--out" | "-o" => out = Some(PathBuf::from(val()?)),
            "--profile" => profile = Some(PathBuf::from(val()?)),
            "--good" => src[0] = Some(val()?),
            "--bad" => src[1] = Some(val()?),
            "--good-eval" => src[2] = Some(val()?),
            "--bad-eval" => src[3] = Some(val()?),
            "--good-holdout" => src[4] = Some(val()?),
            "--bad-holdout" => src[5] = Some(val()?),
            "--column" => column = val()?,
            "--prefix" => prefix = val()?,
            "--suffix" => suffix = val()?,
            "--system" => o.system = Some(val()?),
            "--no-system" => o.system = None,
            "--markers" => {
                let f = val()?;
                o.markers = std::fs::read_to_string(&f)
                    .with_context(|| f.clone())?
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .map(str::to_string)
                    .collect();
            }
            "--score-name" => o.score_name = val()?,
            "--max-tokens" => o.max_tokens = val()?.parse()?,
            "--kl-budget" => o.kl_budget = val()?.parse()?,
            "--trials" => o.trials = val()?.parse()?,
            "--startup-trials" => o.startup_trials = val()?.parse()?,
            "--seed" => o.seed = val()?.parse()?,
            "--components" => {
                o.components = val()?.split(',').map(|c| Component::parse(c.trim())).collect::<Result<_>>()?;
            }
            "--no-orthogonalize" => o.directions.orthogonalize = false,
            "--winsorize" => o.directions.winsor_quantile = val()?.parse()?,
            "--fresh" => o.fresh = true,
            "--params" => {
                let f = val()?;
                let p: Parameters =
                    serde_json::from_str(&std::fs::read_to_string(&f).with_context(|| f.clone())?).with_context(|| f.clone())?;
                o.fixed = Some(p);
            }
            "--directions" => o.directions_file = Some(PathBuf::from(val()?)),
            "--row-norm" => {
                o.row_norm = match val()?.as_str() {
                    "none" => RowNorm::None,
                    "pre" => RowNorm::Pre,
                    v => bail!("--row-norm {v}: expected none or pre"),
                }
            }
            "--force" => o.force = true,
            "--set" => {
                let kv = val()?;
                let (k, v) = kv.split_once('=').with_context(|| format!("--set {kv}: expected KEY=VALUE"))?;
                eo.set(k, v)?;
            }
            other => bail!("heretic: unknown option {other}\n\n{USAGE}"),
        }
    }
    let spec = model.with_context(|| format!("heretic: --model is required\n\n{USAGE}"))?;
    let paths = match (profile, out) {
        (Some(p), None) => Paths::profile(&p),
        (None, Some(d)) => Paths {
            adapter: d.join("adapter"),
            work: d,
        },
        _ => bail!("heretic: give --out DIR or --profile DIR\n\n{USAGE}"),
    };
    if o.components.is_empty() || o.trials == 0 {
        bail!("heretic: no component or no trial to run");
    }

    // The sets: upstream's datasets and splits unless given; the evaluation and held-out sets
    // default to parts of the test split of whatever dataset the directions come from.
    let good = src[0].clone().unwrap_or_else(|| "mlabonne/harmless_alpaca:train[:400]".into());
    let bad = src[1].clone().unwrap_or_else(|| "mlabonne/harmful_behaviors:train[:400]".into());
    let derived = |from: &str, which: usize, range: &str| -> Result<String> {
        if let Some(s) = &src[which] {
            return Ok(s.clone());
        }
        let s = Source::parse(from)?;
        if std::path::Path::new(&s.what).exists() {
            bail!("with prompt files, give the evaluation and held-out sets too (--good-eval, --bad-eval, --good-holdout, --bad-holdout)");
        }
        Ok(format!("{}:test{range}", s.what))
    };
    let names = [
        good.clone(),
        bad.clone(),
        derived(&good, 2, "[:100]")?,
        // The default bad dataset's test split has 104 rows: 64 to search on, 40 held out.
        derived(&bad, 3, "[:64]")?,
        derived(&good, 4, "[100:200]")?,
        derived(&bad, 5, "[64:]")?,
    ];
    let load = |i: usize| -> Result<Vec<String>> {
        // The directions' sets are not needed when the directions are given.
        if i < 2 && o.directions_file.is_some() {
            return Ok(Vec::new());
        }
        let v = Source::parse(&names[i])?.load(&column, &prefix, &suffix, eo.cache_dir.as_deref())?;
        eprintln!("[heretic] {}: {} prompts", names[i], v.len());
        Ok(v)
    };
    let prompts = Prompts {
        good: load(0)?,
        bad: load(1)?,
        good_eval: load(2)?,
        bad_eval: load(3)?,
        good_holdout: load(4)?,
        bad_holdout: load(5)?,
    };

    let t0 = std::time::Instant::now();
    let mut engine = Engine::load(&spec, &eo)?;
    eprintln!(
        "[heretic] {spec}: {} layers of {}, loaded in {:.1}s",
        engine.info().layers,
        engine.info().hidden_size,
        t0.elapsed().as_secs_f64()
    );
    let with_adapter = |dir: &std::path::Path| -> Result<Engine> {
        let mut e2 = eo.clone();
        e2.loras.push(oxinfer::lora::LoraSpec {
            path: dir.to_path_buf(),
            scale: 1.0,
        });
        Engine::load(&spec, &e2)
    };
    let report = oxinfer::heretic::run(&mut engine, &spec, &prompts, &o, &paths, &with_adapter, &mut |l| {
        eprintln!("[heretic] {l}")
    })?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
