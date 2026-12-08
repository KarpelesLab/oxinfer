//! CellGemma (`google/cellgemma-e4b`): perturbation response prediction with a Gemma 4 E4B
//! fine-tune and its dataset-specific expression decoders.
//!
//! The language model is a plain Gemma 4 E4B (`Gemma4ForCausalLM`, its vocabulary extended with
//! one token per human protein-coding gene). Given a perturbation, a control cell's ranked top
//! genes (`Source:`) and the dataset's mean-shift prediction (`Mean Global prediction:`), it
//! writes a ranked list of residual differentially expressed genes (`+GENE` up, `-GENE` down).
//! An [`ExpressionDecoder`] of the dataset (`decoders/<name>/`: a batch norm and a small ReLU
//! MLP over 12 features per listed gene and the gene's baseline expression) turns that list into
//! a continuous post-perturbation expression vector and its log-fold change against the control.
//!
//! This module is the pipeline of the model card's reference code, step for step:
//! [`prompt`] (`build_prompt`), [`parse_genes`], [`ExpressionDecoder::forward`] and
//! [`reconstruct`]; [`Engine::perturb`](crate::engine::Engine::perturb) runs it with the
//! loaded model, [`PerturbationRequest`] / [`Prediction`] are the JSON of `POST
//! /v1/perturbations` (also `--perturb-json` and the C API's `oxi_perturb`).

use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// The preamble of the training prompts, word for word (the model card's `PREAMBLE`).
pub const PREAMBLE: &str = "Examine how the single-cell sample, captured in 'Source:', responds transcriptionally to the perturbation under the stated experimental conditions. You are given the dataset-wide average prediction in 'Mean Global prediction:' and you need to predict the residual from that mean to the true final expression.";
/// The folder of the expression decoders in the model repository (one folder per dataset).
pub const DECODERS_DIR: &str = "decoders";
/// Sample control cells of some datasets (`{dataset: {genes, cells: [{expression, ...}]}}`).
pub const CONTROLS_FILE: &str = "controls_sample.json";
/// Knowledge-graph sentences of genes, which describe genetic and cytokine perturbations.
pub const KG_FILE: &str = "kg_sentences.json";
/// The model card's sampling: temperature 0.7 (with the checkpoint's top-k 64 and top-p 0.95)
/// and up to 8192 new tokens.
pub const TEMPERATURE: f32 = 0.7;
pub const TOP_K: usize = 64;
pub const TOP_P: f32 = 0.95;
pub const MAX_TOKENS: usize = 8192;
/// Genes listed in `Source:` and `Mean Global prediction:`.
pub const PROMPT_GENES: usize = 1000;
/// Genes listed in a [`Prediction`]'s `top` by default (largest |log-fold change| first).
pub const TOP_GENES: usize = 20;

/// Whether `dir` holds a CellGemma checkpoint: at least one expression decoder beside it.
pub fn is_cellgemma(dir: &Path) -> bool {
    !decoder_names(dir).is_empty()
}

/// The expression decoders of the checkpoint in `dir`, sorted (`decoders/<name>/` with a
/// `config.json`, `model.safetensors` and `mean_delta_global.json`).
pub fn decoder_names(dir: &Path) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(dir.join(DECODERS_DIR))
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| {
            let p = e.path();
            ["config.json", "model.safetensors", "mean_delta_global.json"]
                .iter()
                .all(|f| p.join(f).is_file())
        })
        .filter_map(|e| e.file_name().to_str().map(str::to_string))
        .collect();
    out.sort();
    out
}

/// The files of a CellGemma repository fetched beside the transformers checkpoint (from the
/// sorted names of its listing): every decoder's files, the sample controls and the
/// knowledge-graph sentences (about 100 MB in all). Empty for any other repository.
#[cfg(any(feature = "hf", test))]
pub(crate) fn repo_files(names: &[&str]) -> Vec<String> {
    let decoder = |n: &&&str| {
        n.strip_prefix("decoders/")
            .and_then(|r| r.split_once('/'))
            .is_some_and(|(_, f)| matches!(f, "config.json" | "model.safetensors" | "mean_delta_global.json"))
    };
    if !names
        .iter()
        .any(|n| n.starts_with("decoders/") && n.ends_with("/mean_delta_global.json"))
    {
        return Vec::new();
    }
    let mut out: Vec<String> = names.iter().filter(decoder).map(|n| n.to_string()).collect();
    out.extend([CONTROLS_FILE, KG_FILE].iter().filter(|f| names.contains(f)).map(|f| f.to_string()));
    out
}

// ---- the expression decoder -------------------------------------------------------------------

/// Features of a listed gene besides its baseline expression: is-up, rank, number up, number
/// down, and the 8-way task one-hot (the last task, the mean-global residual).
pub const FEATURES: usize = 12;
const TASK_ONE_HOT: [f32; 8] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
/// `nn.BatchNorm1d`'s default epsilon.
const BN_EPS: f32 = 1e-5;
/// The decoder's output epsilon and exponent clamp (the reference's `eps`, `max_exp_arg`).
const OUT_EPS: f32 = 1e-6;
const MAX_EXP_ARG: f32 = 88.0;

#[derive(Deserialize)]
struct DecoderConfig {
    input_dim: usize,
    hidden_dims: Vec<usize>,
}

/// A dataset's ExpressionDecoder (`decoders/<name>/`): `BatchNorm1d(input_dim + 1)` (inference
/// statistics), then `Linear + ReLU` per hidden width and a `Linear(.., 1)`, whose output `x`
/// becomes the change of the gene's expression: `x` when positive, else
/// `c (exp(x / c) - 1)` with `c` the baseline (so baseline + change stays above 0), plus 1e-6.
#[derive(Clone, Debug)]
pub struct ExpressionDecoder {
    pub name: String,
    pub input_dim: usize,
    /// The batch norm folded to `x * scale + shift`.
    scale: Vec<f32>,
    shift: Vec<f32>,
    /// (weight `[out, in]` row-major, bias, in, out) per linear layer.
    layers: Vec<(Vec<f32>, Vec<f32>, usize, usize)>,
    /// `mean_delta_global.json`, by upper-case gene symbol: the dataset's mean shift.
    pub mean_delta: HashMap<String, f32>,
}

impl ExpressionDecoder {
    /// Loads the decoder in `dir` (`config.json`, `model.safetensors`,
    /// `mean_delta_global.json`); its name is the folder's.
    pub fn load(dir: &Path) -> Result<Self> {
        let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_string();
        let cfg: DecoderConfig =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).with_context(|| format!("{}/config.json", dir.display()))?)
                .with_context(|| format!("{}/config.json", dir.display()))?;
        let mean: HashMap<String, f64> = serde_json::from_slice(
            &std::fs::read(dir.join("mean_delta_global.json")).with_context(|| format!("{}/mean_delta_global.json", dir.display()))?,
        )
        .with_context(|| format!("{}/mean_delta_global.json", dir.display()))?;
        let mean_delta = mean.into_iter().map(|(g, v)| (g.to_uppercase(), v as f32)).collect();
        let path = dir.join("model.safetensors");
        let st = crate::safetensors::ModelFiles::open_file(&path, true)?;
        let get = |n: &str, len: usize| -> Result<Vec<f32>> {
            let v = st.f32(n).with_context(|| format!("{}: {n}", path.display()))?;
            if v.len() != len {
                bail!("{}: {n} has {} values, expected {len}", path.display(), v.len());
            }
            Ok(v)
        };
        let d0 = cfg.input_dim + 1;
        // (`bn0` is also the MLP's first module, `mlp.0`: the same tensors twice.)
        let bn = if st.f32("bn0.weight").is_ok() { "bn0" } else { "mlp.0" };
        let (w, b) = (get(&format!("{bn}.weight"), d0)?, get(&format!("{bn}.bias"), d0)?);
        let (m, var) = (get(&format!("{bn}.running_mean"), d0)?, get(&format!("{bn}.running_var"), d0)?);
        let scale: Vec<f32> = (0..d0).map(|i| w[i] / (var[i] + BN_EPS).sqrt()).collect();
        let shift = (0..d0).map(|i| b[i] - m[i] * scale[i]).collect();
        let mut layers = Vec::new();
        let mut d = d0;
        for (k, &h) in cfg.hidden_dims.iter().chain(&[1]).enumerate() {
            let i = 2 * k + 1;
            layers.push((get(&format!("mlp.{i}.weight"), h * d)?, get(&format!("mlp.{i}.bias"), h)?, d, h));
            d = h;
        }
        Ok(Self {
            name,
            input_dim: cfg.input_dim,
            scale,
            shift,
            layers,
            mean_delta,
        })
    }

    /// The expression change of one gene: `features` ([`FEATURES`] values) and the gene's
    /// baseline expression `control`.
    pub fn forward(&self, features: &[f32], control: f32) -> f32 {
        let mut x: Vec<f32> = features.iter().copied().chain([control]).collect();
        for (i, v) in x.iter_mut().enumerate() {
            *v = *v * self.scale[i] + self.shift[i];
        }
        let last = self.layers.len() - 1;
        for (l, (w, b, din, dout)) in self.layers.iter().enumerate() {
            let mut y = b.clone();
            for o in 0..*dout {
                let row = &w[o * din..(o + 1) * din];
                y[o] += row.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>();
                if l < last {
                    y[o] = y[o].max(0.0);
                }
            }
            x = y;
        }
        let x = x[0];
        let ctrl = control - if x >= 0.0 { OUT_EPS } else { -OUT_EPS };
        let exp_term = (x / ctrl).min(MAX_EXP_ARG);
        let neg = ctrl * (exp_term.exp() - 1.0);
        (if x > 0.0 { x } else { neg }) + OUT_EPS
    }

    /// The mean-shift prediction of `control`: `max(0, expression + mean delta)` per gene (a
    /// gene the decoder has no mean delta for keeps its expression).
    pub fn baseline(&self, control: &Control) -> Vec<f32> {
        control
            .genes
            .iter()
            .zip(&control.expression)
            .map(|(g, &e)| (e + self.mean_delta.get(g).copied().unwrap_or(0.0)).max(0.0))
            .collect()
    }
}

// ---- controls, prompt, reconstruction ---------------------------------------------------------

/// A control cell: expression values (log1p of library-size normalized pseudobulk counts) of
/// upper-case gene symbols.
#[derive(Clone, Debug, Default)]
pub struct Control {
    pub genes: Vec<String>,
    pub expression: Vec<f32>,
    /// The cell's identifier (sample controls).
    pub id: Option<String>,
}

impl Control {
    /// Upper-cases the symbols; errors when the lengths differ.
    pub fn new(genes: Vec<String>, expression: Vec<f32>) -> Result<Self> {
        if genes.len() != expression.len() {
            bail!("{} genes but {} expression values", genes.len(), expression.len());
        }
        if genes.is_empty() {
            bail!("the control has no genes");
        }
        if let Some(v) = expression.iter().find(|v| !v.is_finite()) {
            bail!("the control's expression has a non-finite value ({v})");
        }
        Ok(Self {
            genes: genes.into_iter().map(|g| g.to_uppercase()).collect(),
            expression,
            id: None,
        })
    }
}

/// The `k` highest of `values` above 0, highest first, as a space-separated sentence of their
/// genes. Equal values keep the gene list's order (the reference's `np.argsort` leaves them in
/// an order of its own; the model card's sample cells have many ties).
pub fn top_genes(values: &[f32], genes: &[String], k: usize) -> String {
    let mut idx: Vec<usize> = (0..values.len()).filter(|&i| values[i] > 0.0).collect();
    idx.sort_by(|&a, &b| values[b].total_cmp(&values[a]).then(a.cmp(&b)));
    idx.iter().take(k).map(|&i| genes[i].as_str()).collect::<Vec<_>>().join(" ")
}

/// The prompt (the model card's `build_prompt`): preamble, perturbation, the control's top genes
/// and the mean-shift prediction's, then `Target: `.
pub fn prompt(perturbation: &str, control: &Control, baseline: &[f32]) -> String {
    format!(
        "{PREAMBLE}\n\n{perturbation}\n\nSource: {}\n\nMean Global prediction: {}\nTarget: ",
        top_genes(&control.expression, &control.genes, PROMPT_GENES),
        top_genes(baseline, &control.genes, PROMPT_GENES)
    )
}

/// The prompt in Gemma 4's turn format, without the leading `<bos>`
/// ([`Engine::complete`](crate::engine::Engine::complete) adds it).
pub fn turn_text(prompt: &str) -> String {
    format!("<|turn>user\n{prompt}<turn|>\n<|turn>model\n")
}

/// The genes of the model's output: words starting with `+` (up) and `-` (down), in order,
/// upper-cased, kept when `known` has them (duplicates too, as the reference).
pub fn parse_genes(text: &str, known: &dyn Fn(&str) -> bool) -> (Vec<String>, Vec<String>) {
    let (mut up, mut down) = (Vec::new(), Vec::new());
    for w in text.split_whitespace() {
        let (list, g) = match w.as_bytes().first() {
            Some(b'+') => (&mut up, &w[1..]),
            Some(b'-') => (&mut down, &w[1..]),
            _ => continue,
        };
        let g = g.to_uppercase();
        if known(&g) {
            list.push(g);
        }
    }
    (up, down)
}

/// The predicted expression of every gene of the control and its log-fold change against the
/// control (the model card's `reconstruct`), from the model's output `text`.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct Reconstruction {
    pub up: Vec<String>,
    pub down: Vec<String>,
    pub baseline: Vec<f32>,
    pub expression: Vec<f32>,
    pub lfc: Vec<f32>,
}

pub fn reconstruct(text: &str, control: &Control, decoder: &ExpressionDecoder) -> Reconstruction {
    let index: HashMap<&str, usize> = control.genes.iter().enumerate().map(|(i, g)| (g.as_str(), i)).collect();
    let (up, down) = parse_genes(text, &|g| index.contains_key(g));
    let baseline = decoder.baseline(control);
    let mut residual = vec![0.0f32; baseline.len()];
    let (nu, nd) = (up.len() as f32, down.len() as f32);
    for (is_up, list) in [(1.0f32, &up), (0.0, &down)] {
        for (rank, g) in list.iter().enumerate() {
            let i = index[g.as_str()];
            let mut f = [0.0f32; FEATURES];
            f[..4].copy_from_slice(&[is_up, rank as f32, nu, nd]);
            f[4..].copy_from_slice(&TASK_ONE_HOT);
            // (A gene listed twice gets its last listing's change.)
            residual[i] = decoder.forward(&f, baseline[i]);
        }
    }
    let expression: Vec<f32> = baseline.iter().zip(&residual).map(|(b, r)| b + r).collect();
    let lfc = expression.iter().zip(&control.expression).map(|(p, c)| p - c).collect();
    Reconstruction {
        up,
        down,
        baseline,
        expression,
        lfc,
    }
}

// ---- repository assets ------------------------------------------------------------------------

#[derive(Deserialize)]
struct SampleCell {
    #[serde(default)]
    cell_id: Option<String>,
    expression: Vec<f32>,
}

#[derive(Deserialize)]
struct SampleSet {
    #[serde(default)]
    cell_line: Option<String>,
    genes: Vec<String>,
    cells: Vec<SampleCell>,
}

/// The decoders, sample controls and knowledge-graph sentences of one checkpoint, each read on
/// first use and kept (shared by every engine of the checkpoint).
pub struct Assets {
    dir: PathBuf,
    decoders: Mutex<HashMap<String, Arc<ExpressionDecoder>>>,
    controls: OnceLock<std::result::Result<HashMap<String, SampleSet>, String>>,
    kg: OnceLock<std::result::Result<HashMap<String, String>, String>>,
}

/// The assets of the checkpoint in `dir` (kept for the process's life once asked for).
pub fn assets(dir: &Path) -> Result<Arc<Assets>> {
    static ALL: Mutex<Vec<Arc<Assets>>> = Mutex::new(Vec::new());
    if !is_cellgemma(dir) {
        bail!(
            "{}: not a CellGemma checkpoint (no expression decoders in {DECODERS_DIR}/; see docs/cellgemma.md)",
            dir.display()
        );
    }
    let mut all = ALL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(a) = all.iter().find(|a| a.dir == dir) {
        return Ok(a.clone());
    }
    let a = Arc::new(Assets {
        dir: dir.to_path_buf(),
        decoders: Mutex::new(HashMap::new()),
        controls: OnceLock::new(),
        kg: OnceLock::new(),
    });
    all.push(a.clone());
    Ok(a)
}

impl Assets {
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The decoder names ([`decoder_names`]).
    pub fn decoder_names(&self) -> Vec<String> {
        decoder_names(&self.dir)
    }

    /// The decoder `name` (a dataset: `k562`, `tahoe`, ...).
    pub fn decoder(&self, name: &str) -> Result<Arc<ExpressionDecoder>> {
        let names = self.decoder_names();
        if !names.iter().any(|n| n == name) {
            bail!("no expression decoder {name:?} (the checkpoint has {})", names.join(", "));
        }
        let mut d = self.decoders.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(x) = d.get(name) {
            return Ok(x.clone());
        }
        let x = Arc::new(ExpressionDecoder::load(&self.dir.join(DECODERS_DIR).join(name))?);
        if x.input_dim != FEATURES {
            bail!("decoder {name}: input_dim {} (expected {FEATURES})", x.input_dim);
        }
        d.insert(name.to_string(), x.clone());
        Ok(x)
    }

    fn controls(&self) -> Result<&HashMap<String, SampleSet>> {
        self.controls
            .get_or_init(|| {
                let p = self.dir.join(CONTROLS_FILE);
                let b = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
                serde_json::from_slice(&b).map_err(|e| format!("{}: {e}", p.display()))
            })
            .as_ref()
            .map_err(|e| anyhow!("{e}"))
    }

    /// The datasets that have sample controls, with their cell line and number of cells.
    pub fn sample_sets(&self) -> Result<Vec<(String, Option<String>, usize)>> {
        let mut v: Vec<_> = self
            .controls()?
            .iter()
            .map(|(k, s)| (k.clone(), s.cell_line.clone(), s.cells.len()))
            .collect();
        v.sort();
        Ok(v)
    }

    /// Sample control cell `index` of `dataset` (`controls_sample.json`).
    pub fn sample(&self, dataset: &str, index: usize) -> Result<Control> {
        let all = self.controls()?;
        let Some(set) = all.get(dataset) else {
            let mut have: Vec<&str> = all.keys().map(String::as_str).collect();
            have.sort();
            bail!("no sample controls for {dataset:?} ({CONTROLS_FILE} has {})", have.join(", "));
        };
        let cell = set
            .cells
            .get(index)
            .with_context(|| format!("sample control {index} of {dataset}: there are {}", set.cells.len()))?;
        let mut c = Control::new(set.genes.clone(), cell.expression.clone())?;
        c.id = cell.cell_id.clone();
        Ok(c)
    }

    /// The knowledge-graph sentence of `gene` (`kg_sentences.json`), trimmed.
    pub fn kg_sentence(&self, gene: &str) -> Result<String> {
        let kg = self
            .kg
            .get_or_init(|| {
                let p = self.dir.join(KG_FILE);
                let b = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
                serde_json::from_slice(&b).map_err(|e| format!("{}: {e}", p.display()))
            })
            .as_ref()
            .map_err(|e| anyhow!("{e}"))?;
        let g = gene.trim().to_uppercase();
        kg.get(&g)
            .map(|s| s.trim().to_string())
            .with_context(|| format!("{KG_FILE} has no sentence for {g:?}"))
    }

    /// `text` with each `{kg:GENE}` replaced by the gene's knowledge-graph sentence.
    pub fn expand(&self, text: &str) -> Result<String> {
        let mut out = String::new();
        let mut rest = text;
        while let Some(i) = rest.find("{kg:") {
            out.push_str(&rest[..i]);
            let after = &rest[i + 4..];
            let end = after.find('}').context("{kg:GENE} without its closing brace")?;
            out.push_str(&self.kg_sentence(&after[..end])?);
            rest = &after[end + 1..];
        }
        out.push_str(rest);
        Ok(out)
    }
}

// ---- requests ---------------------------------------------------------------------------------

/// Where the control cell comes from.
#[derive(Clone, Debug)]
pub enum ControlSpec {
    /// Sample cell `index` of the samples of `dataset` (by default the decoder's).
    Sample { dataset: Option<String>, index: usize },
    /// A cell given in full.
    Given(Control),
}

/// A drug treatment, written as the training prompts do.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Drug {
    pub name: String,
    pub smiles: Option<String>,
    /// With explicit units, e.g. `0.5 uM`.
    pub concentration: Option<String>,
}

/// A prediction to make (the body of `POST /v1/perturbations`, see [`PerturbationRequest::from_json`]).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PerturbationRequest {
    /// The expression decoder (the dataset: `k562`, `tahoe`, ...).
    pub decoder: String,
    /// The perturbation as free text (`{kg:GENE}` expands to the gene's knowledge-graph
    /// sentence); then `drug`, then one `Gene knockdown:` line per `knockdown` gene.
    pub perturbation: String,
    pub drug: Option<Drug>,
    pub knockdown: Vec<String>,
    pub control: ControlSpec,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// None: a random seed.
    pub seed: Option<u64>,
    pub max_tokens: usize,
    /// The model's output to decode, instead of generating it.
    pub text: Option<String>,
    /// Genes in the response's `top` list.
    pub top: usize,
    /// Whether the response carries the full vectors (`genes`, `control`, `baseline`,
    /// `expression`, `lfc`).
    pub vectors: bool,
}

impl PerturbationRequest {
    /// A request for `decoder`'s sample control 0 with the model card's sampling.
    pub fn new(decoder: impl Into<String>, perturbation: impl Into<String>) -> Self {
        Self {
            decoder: decoder.into(),
            perturbation: perturbation.into(),
            drug: None,
            knockdown: Vec::new(),
            control: ControlSpec::Sample { dataset: None, index: 0 },
            temperature: TEMPERATURE,
            top_k: TOP_K,
            top_p: TOP_P,
            seed: None,
            max_tokens: MAX_TOKENS,
            text: None,
            top: TOP_GENES,
            vectors: true,
        }
    }

    /// From the JSON of `POST /v1/perturbations`:
    /// `{"decoder", "perturbation", "drug": {"name", "smiles", "concentration"}, "knockdown":
    /// [GENE, ...], "control": {"sample": N, "dataset"} | {"genes": [...], "expression": [...]},
    /// "temperature", "top_k", "top_p", "seed", "max_tokens", "text", "top", "vectors"}`
    /// (`model` and other fields are ignored). A perturbation (text, drug or knockdown) is required.
    pub fn from_json(v: &Value) -> Result<Self> {
        if !v.is_object() {
            bail!("the request must be a JSON object");
        }
        let s = |k: &str| -> Result<Option<String>> {
            match v.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::String(s)) => Ok(Some(s.clone())),
                Some(_) => bail!("{k} must be a string"),
            }
        };
        let decoder = s("decoder")?.context("decoder is required (the dataset's expression decoder, e.g. k562 or tahoe)")?;
        let mut r = Self::new(decoder, s("perturbation")?.unwrap_or_default());
        if let Some(d) = v.get("drug").filter(|d| !d.is_null()) {
            let f = |k: &str| d.get(k).and_then(Value::as_str).map(str::to_string);
            r.drug = Some(match d {
                Value::String(name) => Drug {
                    name: name.clone(),
                    ..Drug::default()
                },
                Value::Object(_) => Drug {
                    name: f("name").context("drug.name is required")?,
                    smiles: f("smiles"),
                    concentration: f("concentration"),
                },
                _ => bail!("drug must be an object {{name, smiles, concentration}} or a name"),
            });
        }
        r.knockdown = match v.get("knockdown") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::String(g)) => vec![g.clone()],
            Some(Value::Array(a)) => a
                .iter()
                .map(|g| g.as_str().map(str::to_string).context("knockdown must list gene symbols"))
                .collect::<Result<_>>()?,
            Some(_) => bail!("knockdown must be a gene symbol or a list of them"),
        };
        if r.perturbation.trim().is_empty() && r.drug.is_none() && r.knockdown.is_empty() {
            bail!("a perturbation is required: perturbation (text), drug or knockdown");
        }
        match v.get("control") {
            None | Some(Value::Null) => {}
            Some(Value::Number(n)) => {
                r.control = ControlSpec::Sample {
                    dataset: None,
                    index: n.as_u64().context("control: a sample index")? as usize,
                }
            }
            Some(c @ Value::Object(o)) if o.contains_key("genes") || o.contains_key("expression") => {
                let genes: Vec<String> = serde_json::from_value(c["genes"].clone()).context("control.genes: a list of gene symbols")?;
                let expression: Vec<f32> =
                    serde_json::from_value(c["expression"].clone()).context("control.expression: a list of numbers")?;
                let mut ctl = Control::new(genes, expression).context("control")?;
                ctl.id = c.get("id").and_then(Value::as_str).map(str::to_string);
                r.control = ControlSpec::Given(ctl);
            }
            Some(c @ Value::Object(_)) => {
                r.control = ControlSpec::Sample {
                    dataset: c.get("dataset").and_then(Value::as_str).map(str::to_string),
                    index: match c.get("sample") {
                        None | Some(Value::Null) => 0,
                        Some(n) => n.as_u64().context("control.sample: a sample index")? as usize,
                    },
                }
            }
            Some(_) => bail!("control must be {{\"sample\": N}} or {{\"genes\": [...], \"expression\": [...]}}"),
        }
        let num = |k: &str| -> Result<Option<f64>> {
            match v.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(x) => x.as_f64().map(Some).with_context(|| format!("{k} must be a number")),
            }
        };
        if let Some(t) = num("temperature")? {
            if !(0.0..=10.0).contains(&t) {
                bail!("temperature must be between 0 and 10");
            }
            r.temperature = t as f32;
        }
        if let Some(k) = num("top_k")? {
            r.top_k = k.max(0.0) as usize;
        }
        if let Some(p) = num("top_p")? {
            if !(0.0..=1.0).contains(&p) || p == 0.0 {
                bail!("top_p must be in (0, 1]");
            }
            r.top_p = p as f32;
        }
        r.seed = v.get("seed").and_then(Value::as_u64);
        if let Some(m) = num("max_tokens")?.or(num("max_new_tokens")?) {
            if m < 1.0 {
                bail!("max_tokens must be at least 1");
            }
            r.max_tokens = m as usize;
        }
        r.text = s("text")?;
        if let Some(t) = num("top")? {
            r.top = t.max(0.0) as usize;
        }
        match v.get("vectors") {
            None | Some(Value::Null) => {}
            Some(Value::Bool(b)) => r.vectors = *b,
            Some(_) => bail!("vectors must be true or false"),
        }
        Ok(r)
    }

    /// The perturbation text of the prompt: the free text (`{kg:GENE}` expanded), the drug's
    /// `Drug name:` / `Drug SMILES:` / `Concentration:` lines and one `Gene knockdown: <kg
    /// sentence>` per knockdown gene, one after another.
    pub fn perturbation_text(&self, assets: &Assets) -> Result<String> {
        let mut parts = Vec::new();
        if !self.perturbation.trim().is_empty() {
            parts.push(assets.expand(self.perturbation.trim())?);
        }
        if let Some(d) = &self.drug {
            let mut s = format!("Drug name: {}", d.name);
            if let Some(x) = &d.smiles {
                s += &format!("\nDrug SMILES: {x}");
            }
            if let Some(x) = &d.concentration {
                s += &format!("\nConcentration: {x}");
            }
            parts.push(s);
        }
        for g in &self.knockdown {
            parts.push(format!("Gene knockdown: {}", assets.kg_sentence(g)?));
        }
        if parts.is_empty() {
            bail!("a perturbation is required: perturbation (text), drug or knockdown");
        }
        Ok(parts.join("\n"))
    }

    /// The control cell of the request.
    pub fn control(&self, assets: &Assets) -> Result<Control> {
        match &self.control {
            ControlSpec::Given(c) => Ok(c.clone()),
            ControlSpec::Sample { dataset, index } => assets.sample(dataset.as_deref().unwrap_or(&self.decoder), *index),
        }
    }
}

/// A predicted response: the model's text, its genes, and the decoder's expression vectors.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct Prediction {
    pub decoder: String,
    pub perturbation: String,
    /// The prompt given to the model (without the turn markers).
    pub prompt: String,
    /// The model's output (ranked `+GENE` / `-GENE`).
    pub text: String,
    pub control_id: Option<String>,
    pub genes: Vec<String>,
    pub control: Vec<f32>,
    pub reconstruction: Reconstruction,
    /// `stop`, `length` (`max_tokens` reached), `cancelled`, or `given` (decoded `text`).
    pub finish: &'static str,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub seed: Option<u64>,
    pub seconds: f64,
}

impl Prediction {
    /// The genes with the largest |log-fold change|, largest first: (gene, lfc, predicted
    /// expression, control expression).
    pub fn top(&self, n: usize) -> Vec<(&str, f32, f32, f32)> {
        let r = &self.reconstruction;
        let mut idx: Vec<usize> = (0..self.genes.len()).collect();
        idx.sort_by(|&a, &b| r.lfc[b].abs().total_cmp(&r.lfc[a].abs()).then(a.cmp(&b)));
        idx.into_iter()
            .take(n)
            .map(|i| (self.genes[i].as_str(), r.lfc[i], r.expression[i], self.control[i]))
            .collect()
    }

    /// The `POST /v1/perturbations` response.
    pub fn to_json(&self, model: &str, top: usize, vectors: bool) -> Value {
        let r = &self.reconstruction;
        let mut v = json!({
            "object": "perturbation",
            "model": model,
            "decoder": self.decoder,
            "perturbation": self.perturbation,
            "prompt": self.prompt,
            "control_id": self.control_id,
            "text": self.text,
            "up": r.up,
            "down": r.down,
            "top": self.top(top).iter().map(|(g, l, e, c)| json!({"gene": g, "lfc": l, "expression": e, "control": c})).collect::<Vec<_>>(),
            "finish_reason": self.finish,
            "seed": self.seed,
            "usage": {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens,
            },
            "elapsed_seconds": self.seconds,
        });
        if vectors {
            v["genes"] = json!(self.genes);
            v["control"] = json!(self.control);
            v["baseline"] = json!(r.baseline);
            v["expression"] = json!(r.expression);
            v["lfc"] = json!(r.lfc);
        }
        v
    }
}

/// What the checkpoint in `dir` offers, as JSON: `{"decoders": [...], "samples": [{"dataset",
/// "cell_line", "cells"}]}` (the samples when `controls_sample.json` is there).
pub fn info_json(dir: &Path) -> Result<Value> {
    let a = assets(dir)?;
    let samples: Vec<Value> = match a.sample_sets() {
        Ok(s) => s
            .into_iter()
            .map(|(d, l, n)| json!({"dataset": d, "cell_line": l, "cells": n}))
            .collect(),
        Err(_) => Vec::new(),
    };
    Ok(json!({ "decoders": a.decoder_names(), "samples": samples, "kg_sentences": dir.join(KG_FILE).is_file() }))
}

#[doc(hidden)]
#[path = "cellgemma_tiny.rs"]
pub mod tiny;

#[cfg(test)]
#[path = "cellgemma_tests.rs"]
mod tests;
