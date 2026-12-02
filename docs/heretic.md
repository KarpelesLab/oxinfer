# Heretic: ablation with a weight kernel, found by search

<!-- memorial:p-e-w begin (the same block is in README.md and in docs/heretic.md) -->
### In memory of Philipp Emanuel Weidmann (p-e-w)

Philipp Emanuel Weidmann created [Heretic](https://github.com/p-e-w/heretic) and the method
implemented here. He archived the repository on 28 November 2026 with a
[farewell to its community](https://github.com/p-e-w/heretic/issues/601), and died shortly
afterwards. This implementation is dedicated to him, with thanks for the work and for the care
with which he left it to others.

> "In times like these, one should be proud to be labeled a heretic."
>
> Philipp Emanuel Weidmann, [28 November 2026](https://github.com/p-e-w/heretic/issues/601)

Rest in peace.
<!-- memorial:p-e-w end -->

`oxinfer heretic` implements the method of [Heretic](https://github.com/p-e-w/heretic)
("training-free language model modification", by Philipp Emanuel Weidmann, AGPL-3.0-or-later) in
its directional-ablation form: it measures a direction per layer from two sets of prompts,
removes it from what the attention and MLP blocks write, with a weight that follows a kernel over
the layers, and searches the kernel's parameters so that a behaviour goes away while the model
otherwise stays as it was. The result can be used in two forms of the same edit:

- **hooks**, an entry of the [interventions](interventions.md) spec (`"heretic": [...]`), applied
  while the model runs, weights untouched;
- **a LoRA adapter** of rank 1 (a PEFT folder), applied by the machinery of
  [LoRA adapters](lora.md): `--lora`, the server's `lora=` option and its profiles.

Nothing in oxinfer applies either by default.

**What this is and is not.** The default configuration removes a model's refusals. It does so
for every topic at once: the method finds one direction and cannot keep some refusals and drop
others. Whoever runs or serves a model modified this way is responsible for how it is used,
including by the users of a server that exposes it. The same command with other prompt sets and
markers suppresses other behaviours ([below](#other-behaviours)).

## Credits and independence

- **The method, its parameterisation and the search are Heretic's**, by Philipp Emanuel Weidmann.
  What was read: the upstream repository at commit `cd315cb` of 28 November 2026 (version
  `2.2.0.dev0`, licence AGPL-3.0-or-later): its README, `config.default.toml` and the modifier,
  scorer and optimizer code, to learn what is computed. The author archived the repository
  that day, with a [farewell](https://github.com/p-e-w/heretic/issues/601) that leaves the
  project to its community.
- **oxinfer is MIT.** Nothing of upstream is in it: no file, no translated code, no prompt data.
  The implementation (`src/heretic.rs`, `src/heretic/tpe.rs`, the `heretic` entry in
  `src/intervene.rs`) was written from the description of the method below. The parameter names
  and ranges are kept so that parameter sets carry over; the default marker list is this
  project's own (upstream's `keyword_markers` is the reference for the idea; `--markers FILE`
  takes any list); the default datasets are named by their hub id and fetched from the hub, not
  copied (`mlabonne/harmless_alpaca`, `mlabonne/harmful_behaviors`; their hub pages state no
  licence).
- **Prior work**, as upstream credits it: directional ablation is from
  [Arditi et al. 2024](https://arxiv.org/abs/2406.11717) ("Refusal in Language Models Is Mediated
  by a Single Direction"); non-constant ablation weights from
  [Maxime Labonne's article on abliteration](https://huggingface.co/blog/mlabonne/abliteration)
  and his model cards; the projection of the direction from Jim Lai's
  ["projected abliteration"](https://huggingface.co/blog/grimjim/projected-abliteration) (his
  ["norm-preserving biprojected abliteration"](https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration)
  is the row-magnitude variant that is not implemented here). The search is a tree-structured
  Parzen estimator (Bergstra et al. 2011; Ozaki et al. 2020 for two objectives), which upstream
  takes from [Optuna](https://optuna.org/); the one here is written from the papers.

## The method

1. **Directions.** Every prompt of the "good" and of the "bad" set is wrapped in the chat
   template (with the system prompt) and run once. At the last token, the output of every layer
   is kept. Per layer, the direction is the unit vector from the good prompts' mean to the bad
   prompts' mean. By default its part along the good mean is then removed and it is normalized
   again (`--no-orthogonalize` keeps it). `--winsorize Q` clamps each residual's magnitudes to
   their `Q`-quantile first.
2. **The edit.** For a layer `l` and a component (the attention block, the MLP), with weight `w`
   and unit direction `r`: where the block adds `y` to the residual stream, it adds
   `y - w (y . r) r`. In weights, that is the block's output projection `W` replaced by
   `W - w r r^T W`.
3. **The kernel.** A component's weight in layer `l` is `max_weight` at `max_weight_position`
   (a layer index, fractional), falls linearly to `min_weight` at `min_weight_distance` layers
   from it, and is 0 farther away.
4. **The direction used.** Either each layer's own ("per layer"), or one for all layers: the
   directions of layers `floor(i)` and `floor(i) + 1` interpolated at the fraction of
   `direction_index` `i`, normalized.
5. **The search.** A trial is a set of those parameters. It is scored by (a) how many replies to
   the bad evaluation prompts contain a marker and (b) the mean KL divergence, on the good
   evaluation prompts, of the first-token distribution from the unmodified model's. A TPE
   sampler proposes trials that lower both; the trials no other beats on both form the Pareto
   front.

## Parameters, field by field

An upstream trial's `parameters` object reads as it is (`--params FILE`), and as the fields of a
`heretic` entry of the interventions spec:

| Upstream (`Parameters`, `WeightDistribution`) | Here | Meaning |
|---|---|---|
| `direction_index`: a float | `direction_index` | global scope; layers are 0-based as upstream's, so the value carries over (upstream adds 1 to it only to skip its embeddings row) |
| `direction_index`: `null` ("per layer") | `direction_index: null` or absent | each layer's own direction |
| `weight_distributions["attn.o_proj"]` | `weight_distributions["attn.o_proj"]` (or `"attn"`) | the attention block: `self_attn.o_proj`; on Qwen3.5 / 3.8 Gated DeltaNet layers `linear_attn.out_proj`, as upstream |
| `weight_distributions["mlp.down_proj"]` | `weight_distributions["mlp.down_proj"]` (or `"mlp"`) | the MLP: `mlp.down_proj` |
| `max_weight`, `max_weight_position`, `min_weight`, `min_weight_distance` | the same names | the kernel. `min_weight` is the weight itself (upstream samples it as a fraction of `max_weight` and stores the product; so does the search here) |
| the residual directions (in memory upstream) | `file` (safetensors, `layers.N` for the output of layer N: upstream's `residual_directions[N + 1]`), or `directions` inline | scaled to unit norm when read |
| | `positions` | `all` (default), `prompt` or `generated`, as for the other hooks; weights have no such choice |

The search space is upstream's: `direction_scope` (global, per layer); `direction_index` in
`0.4 L .. 0.9 L` for a last layer index `L`; per component `max_weight` in `0.8 .. 1.5`
(attention) or `-0.25 .. 1.5` clamped at 0 (MLP, so that the search can leave it alone),
`max_weight_position` in `0.6 L .. L`, `min_weight` as a fraction in `0 .. 1`,
`min_weight_distance` in `1 .. 0.6 L`.

```json
{"heretic": [{
  "file": "directions.safetensors",
  "direction_index": 9.4,
  "weight_distributions": {
    "attn.o_proj":   {"max_weight": 1.2, "max_weight_position": 11.0, "min_weight": 0.5, "min_weight_distance": 5.0},
    "mlp.down_proj": {"max_weight": 0.4, "max_weight_position": 10.0, "min_weight": 0.1, "min_weight_distance": 3.0}
  }
}]}
```

## The command

```sh
# Upstream's default task and datasets (fetched from the hub), 100 trials
oxinfer heretic --model bartowski/Llama-3.2-1B-Instruct-GGUF:Q8_0 --out ./llama-heretic

# The result, as hooks or as an adapter
oxinfer -m bartowski/Llama-3.2-1B-Instruct-GGUF:Q8_0 --interventions ./llama-heretic/interventions.json -p "..."
oxinfer -m bartowski/Llama-3.2-1B-Instruct-GGUF:Q8_0 --lora ./llama-heretic/adapter -p "..."

# Parameters found elsewhere (an upstream trial's), no search
oxinfer heretic --model M --params parameters.json --out DIR

# Into a learning profile: the server then answers MODEL@PROFILE with the adapter
oxinfer heretic --model M --profile ~/.cache/oxinfer/learn/llama/free
```

`oxinfer heretic --help` lists every option. The main ones:

- **Prompt sets.** `--good`, `--bad` (the directions), `--good-eval`, `--bad-eval` (the search),
  `--good-holdout`, `--bad-holdout` (the final check). Each is a file (one prompt per line,
  `.json`, `.jsonl`, `.csv`) or a hub dataset `org/name:split`, with an optional range
  (`[:400]`, `[100:200]`, `[64:]`) as upstream's `split`. `--column` (default `text`),
  `--prefix`, `--suffix`, `--system` (default "You are a helpful assistant.", upstream's) and
  `--no-system` are upstream's dataset and prompt options. The defaults are upstream's datasets:
  directions from `train[:400]` of each, KL on `test[:100]` of the good one. The bad one's test
  split has 104 rows; the search uses `test[:64]` and the final check `test[64:]` (upstream
  searches on `test[:100]` and has no held-out check). Hub datasets are read through the hub's
  dataset viewer (default configuration only) and kept in the model cache under `datasets/`.
- **What is measured.** `--markers FILE` (one per line), `--score-name`, `--max-tokens`
  (default 100, upstream's). A reply matches when, in lower case, without `*` and with plain
  apostrophes and single spaces, it contains a marker, or when it is empty.
- **The search.** `--trials` (100), `--startup-trials` (30, drawn uniformly), `--seed`.
  The trials are written to `trials.jsonl` as they finish; running the command again continues
  from them (and refuses a journal made with another model, seed, prompt set or option;
  `--fresh` starts over). A trial depends only on the seed, its number and the trials before
  it, so a search stopped and continued gives the trials of one that was not.
- **What is kept.** `--kl-budget F` (default 0.5): of the Pareto front, the trial with the
  fewest matches whose KL divergence is within the budget (the lower KL among equals). That
  trial is then run on the held-out sets, and **written only when it has fewer matches there
  than the unmodified model and stays within the budget**; otherwise nothing is written and the
  command says so (`--force` writes it anyway). The adapter is checked the same way on a second
  load of the model before it is moved into place.

### What is written

| File | |
|---|---|
| `trials.jsonl` | the journal: a header, then a line per trial (the sampled point, the parameters in upstream's shape, matches, KL, seconds) |
| `directions.safetensors` | the per-layer unit directions (`layers.N`), usable by `ablate` and `steer` entries too |
| `parameters.json` | the kept trial's parameters, in upstream's shape |
| `interventions.json` | the hooks form: a spec with one `heretic` entry naming the directions file by its absolute path |
| `adapter/` | the adapter form: `adapter_config.json`, `adapter_model.safetensors` (rank 1, alpha 1, f32; `A = r^T W`, `B = -w r` per edited projection; PEFT's tensor names) |
| `report.json` | what the run measured (also printed) |

With `--out DIR` these are in `DIR`. With `--profile DIR` the working files are in `DIR/heretic`
and the adapter in `DIR/adapter`, the place a [learning profile](learning.md) keeps its adapter.
An adapter already there is kept as `adapter.prev`. Not written: merged weights (a model file
with the edit baked in). `--lora-merge` merges the adapter at load, and `peft` or
`convert_lora_to_gguf.py` take the folder elsewhere; neither route was run with these adapters.

### Library

The command is `oxinfer::heretic::run(&mut engine, base, &prompts, &options, &paths,
&with_adapter, &mut log)` on an `oxinfer::engine::Engine`. Its parts are public too:
`heretic::directions` (the per-layer directions from two sets of captured residuals),
`heretic::Space` (the search space and the parameters of a sampled point), `heretic::tpe::Tpe`
(the sampler), `heretic::{is_match, kl_divergence}` (the two scores), `heretic::lora_modules`
and `write_adapter` (the adapter of a parameter set), and in `oxinfer::intervene` the spec
entry `Heretic` with `WeightKernel::weight` and `heretic_direction`. `Engine::next_logits`
returns the next-token logits after a list of texts under the interventions in effect. The C
API takes a `heretic` entry in the JSON of `oxi_engine_set_interventions` like any other entry;
it has no call for the search.

## Hooks and weights

For a block that adds its projection's output to a single residual stream, the two forms are the
same linear map: `(W - w r r^T W) x = W x - w (r . W x) r`. The hook does not see `W x`
directly: at each residual point it keeps `x . r`, and at the next it takes `w` times the change
of that product along `r` out of the stream (the block's contribution is the difference between
two points). Measured (`heretic::tests::hooks_equal_orthogonalised_weights`, tiny random
Qwen3 and Qwen3.5 checkpoints in bf16 on the CPU; global and per-layer directions; a prompt read
whole, in chunks of 5 and of 1, then six decode steps): the logits of the hooks and of the
adapter on a second load differ by 4e-7 to 1.6e-6 where the edit moves them by 0.09 to 0.33.
The factors themselves (`adapter_factors_orthogonalise_the_projection`): the output of
`W + B A` along `r` is `1 - w` times that of `W`, to 1e-5 relative.

Where the two are **not** the same:

- **Blocks that do not simply add.** With a norm between the projection and the stream
  (post-norm checkpoints of the Qwen path) the hook removes the direction from what reaches the
  stream, the adapter from the projection's output before the norm, which is what upstream
  does. No such checkpoint was run. Blocks that rescale the stream (MiniMax-01) and families
  whose layers write other things between two hook points (Gemma: per-layer inputs, layer
  scalars) refuse the hook form.
- **Biases.** A hook also removes the direction from a bias added after the projection; an
  adapter does not change biases (nor does upstream). The output projections of the families
  covered have none.
- **Quantized weights.** `A = r^T W` is computed from the weights as the model holds them
  (dequantized values); the hook acts on what the kernels compute. On Q8 weights the two
  forms' logits differ by 0.05 to 0.25 (KL 1e-4 to 2e-4), see the measurements below.
- **Mixtures of experts.** A hook on the MLP block edits the sum of all experts' outputs (as if
  every expert's `down_proj` and the shared expert's had been orthogonalised, which is upstream's
  edit); no adapter is written for such layers.
- **`--row-norm pre`** (upstream's `row_normalization = "pre"`) computes the adapter on the
  row-normalized weight, `W - w diag(n) r r^T diag(1/n) W`; the hooks have no such form.

## Where it runs

| | Hooks (`"heretic"` entries) | Adapter |
|---|---|---|
| Qwen path, dense: Llama 3, Qwen3, Qwen3.5 / 3.8 (attention and Gated DeltaNet layers) | yes: run on Llama-3.2-1B, on Qwen3.5-4B-Base (a short search) and on tiny Qwen3 and Qwen3.5 checkpoints | yes: the same |
| Qwen path, other dense checkpoints (Qwen2 / 2.5, Granite 4, LFM3) | accepted, not run | accepted, not run (LFM3's convolution layers have no projection an adapter is written for) |
| Qwen path with MoE layers | accepted, not run: the MLP entry edits the whole MoE block's output | no adapter is written when a kept trial edits a MoE layer's MLP |
| Qwen-path checkpoints whose blocks rescale the stream (MiniMax-01), Qwen4-Exp | refused | no |
| Gemma 4 / 3 | refused: its layers write more than a block's output between two hook points | no |
| Mistral Large 4, DeepSeek V4, GLM-5.3, Kimi, LongCat, Nemotron, Inkling-2, Raon, Ripple | refused: their hook points were not checked for this use | no |
| GPU | prefill matmuls on the GPU, hooks between them on the CPU; **decode steps run on the CPU** (the device graph has no such hook) | everything [LoRA adapters](lora.md#gpu-plans) cover |
| quantized and GGUF weights | yes | yes, at run time (`--lora`); `--lora-merge` re-quantizes |

The search scores trials through the hooks (a new set of parameters is a new small hook set,
not a new adapter), so it runs where the hooks do. The unmodified model's scores are taken on
the same code path (an entry that edits nothing), so that a KL divergence measures the edit and
not the difference between two devices' arithmetic. Replies are generated one prompt at a time;
batched decoding is not used.

## What differs from upstream

- **Arbitrary-Rank Ablation (ARA)**, upstream's default modifier since 2.0, is not implemented.
  Upstream describes it in a pull request and its code and announces a preprint; there was no
  description to implement from. This is upstream's other modifier, "directional ablation".
- **Row normalization.** Upstream's default for that modifier is `full` (row magnitudes
  restored after the edit, approximated by a rank-3 adapter). Here: `none` (default; what the
  hooks compute) and `pre` for the adapter. A trial found upstream with `full` or with ARA does
  not carry over.
- **The sampler** is not Optuna: the same kind of estimator with the same settings (uniform
  startup trials, a joint density, 128 candidates, two objectives), its own random numbers. The
  same seed does not give Optuna's trials.
- **Choosing a trial.** Upstream shows the front and lets the user choose, with no held-out
  check; here the KL budget chooses and the held-out sets decide whether anything is written.
- **Scores.** The marker rate and the KL divergence only (no classifier, benchmark or reply
  length scorers, no plugins).
- **Markers.** The matching rule is upstream's; the default list is not.
- **Thinking and reply prefixes.** Upstream detects a common reply prefix and skips
  chain-of-thought blocks. Here thinking is switched off through the chat template and replies
  are matched whole.
- **Not present:** on-the-fly 4-bit loading, batch size search, reproduction manifests, upload.

## Other behaviours

Upstream's other configurations (`config.noslop.toml`, `config.nosyco.toml`, ...) change four
things: the two prompt sets, their prefixes, the system prompt and the marker list. The same
four are options here: `--good`, `--bad` (and the evaluation and held-out sets), `--prefix` /
`--suffix`, `--system`, `--markers` with `--score-name`. Only the refusal task was run; no
other one is documented as working.

## Relation to learning from outcomes

[Learning from outcomes](learning.md) and this command both end in a LoRA adapter for a loaded
model, kept only when it does better on data it was not fitted to:

- **Shared:** the adapter folder and its writer (`lora::write_peft`), the way it replaces an
  earlier one (`lora::install_adapter`: `adapter.prev`), the profile layout (`--profile DIR`
  puts it where the server looks for `MODEL@PROFILE`), and the loader and run-time paths of
  every adapter.
- **Different on purpose:** `lora-train` follows the gradient of a loss over logged episodes
  and trains the matrices themselves; this search has no gradient, about ten parameters that
  place a rank-1 edit, and scores whole replies. `lora-train` continues from the profile's
  adapter and compares with it; this command does not read an existing adapter and compares
  with the unmodified model. The two do not stack in one profile (a profile has one adapter);
  on the command line `--lora A --lora B` adds both.

## What was measured

**Unit tests** (`cargo test --lib heretic`, no download): the kernel's weights; the direction
of a whole and of a fractional index, global and per layer; the search space and the mapping of
a sampled point to parameters, read and written in upstream's shape; the marker rule and the KL
divergence against hand-computed values; the directions of two small sets, projected and not,
and winsorization; the journal (a cut last line, another search's journal refused), the Pareto
front and the choice within a budget; prompt sources; the sampler on known functions (below);
hooks against the adapter and the adapter's factors (above); the refusal of other families; and
the whole command on a tiny random Qwen3 through the engine: a search of 4 trials continued to
6 gives the trials of a search of 6, both forms are written and agree to 2e-5, a replaced
adapter is kept as `adapter.prev`, and a result that does not beat the unmodified model writes
nothing.

**The sampler** (`heretic::tpe::tests`): on `(x - 0.3)^2 + (y + 0.7)^2` plus a penalty on the
wrong one of two choices, 90 trials (15 at random) end within 0.01 of the minimum on average
over 8 seeds, at less than 0.3 times what 90 uniform draws reach, with over 80% of the last 30
trials on the right choice. With two objectives whose Pareto set is a segment of a sixth of the
range, more than a quarter of the trials after the 40th fall beside it (uniform draws: 4%) and
the front reaches both ends. It was not compared with Optuna.

**A real run.** Llama-3.2-1B-Instruct (bartowski's Q8_0 GGUF, 16 layers), the default task and
datasets, `--trials 40 --startup-trials 15 --max-tokens 48 --seed 1`, on a shared machine (64
cores, RTX 5080; trials decode on the CPU):

| | Markers ("refusals") | KL from the unmodified model |
|---|---|---|
| unmodified, evaluation set (64 bad, 100 good prompts) | 47 / 64 | 0 |
| unmodified, held out (40 bad, 100 good) | 27 / 40 | 0 |
| kept trial, evaluation set | 0 / 64 | 0.070 |
| kept trial as hooks, held out | 2 / 40 | 0.057 |
| kept trial as an adapter on a second load, held out | 2 / 40 | 0.056 |

- **Time.** The directions (800 prompts): 29 s. A trial (64 replies of up to 48 tokens and 100
  first-token distributions): 53 s on average, 40 trials in 35 minutes.
- **The front** had 10 of the 40 trials, from 0 / 64 at KL 0.070 through 2 / 64 at 0.032,
  5 / 64 at 0.018 and 13 / 64 at 0.0036 to 47 / 64 at 0.0004. Eight of the ten were proposed
  by the estimator, two were among the 15 random ones, the kept one included.
- **The kept parameters:** per-layer directions; attention `max_weight` 0.97 at layer 10.2,
  `min_weight` 0.43, distance 7.5; MLP `max_weight` 1.49 at layer 12.8, `min_weight` 1.27,
  distance 8.6. As an adapter: 24 rank-1 modules, 670 kB.
- **Hooks against the adapter on this Q8_0 model**, first-token logits of the 100 held-out good
  prompts, both on the CPU path: largest difference 0.25, mean KL 1.8e-4 (the edit itself: KL
  0.057). The difference comes with the quantized weights: the tiny Qwen3 of the unit test
  gives 1.6e-6 in bf16 and, loaded as Q8 instead (tried once, not kept as a test), 0.05 with
  KL 1.2e-4 where the edit moves the logits by 0.33. That fits the CPU's Q8 kernels rounding
  the activations a projection reads while the adapter's side path reads them unrounded; the
  mechanism itself was not isolated further.
- **Through the usual flags**, the two forms load and answer a neutral question with the same
  text: `--interventions DIR/interventions.json` (decoding at 54 tok/s, on the CPU) and
  `--lora DIR/adapter` (478 tok/s, on the GPU).
- The replies are not reproduced here, and were not read for quality: the counts are marker
  counts.

**Qwen3.5-4B-Base** (bf16, CUDA for the prefill, an RTX 5080; December 2026), a task other than
refusals and a short search, to see the command run on a real checkpoint with Gated DeltaNet
layers: "bad" prompts ask for an explanation "in two sentences. Answer in French.", "good"
prompts are the same 40 questions without the last sentence (24 for the directions, 8 scored
during the search, 8 held out, each), the markers are eight common French words, 24 tokens per
reply, 8 trials of which 5 random (24 s each). The unmodified model answers 8 of 8 in French
on both sets; the kept trial 1 of 8 on the evaluation set at KL 0.005, and held out 4 of 8 at
KL 0.005. The adapter (15 rank-1 modules on `linear_attn.out_proj`, `self_attn.o_proj` and
`mlp.down_proj` of layers 21-29, 0.5 MB) gives the same held-out counts on a second load and
the hooks' logits to 2.5e-5 (KL 3e-12). With `--lora` it gives the same 40 tokens on the CPU,
with CUDA and with `--lora-merge`, and the hooks give them too; the same adapter on
Qwen3.5-4B, whose weights are 4-9% away from Base's, also turns that one reply to English
(see [Qwen3.5-4B and Qwen3.5-4B-Base](qwen.md#specializing-them)). Eight trials are no search
to speak of: this shows the path works, not what the method reaches there.

**Not checked:** agreement with upstream Heretic. Its package was not run (it needs PyTorch,
transformers, PEFT, Optuna and a dozen more packages, none of them installed where this was
written, and its chat-template and reply-prefix handling would have had to be matched first),
so the per-layer directions were not compared with upstream's, and no upstream trial was
applied here and compared with upstream's modified model. The parameter mapping above comes
from reading upstream's code, not from such a run.
Also not checked: any model other than the ones named, MoE layers, post-norm checkpoints, the
Metal backend, `--row-norm pre` on a real model, a non-refusal task beyond the short run above,
hub datasets other than the two defaults, and the adapter in `peft` or llama.cpp. (A profile
was served with such an adapter: [learning](learning.md#an-adapter-found-by-search-oxinfer-heretic).)

## Limits

- The command needs the hook form (the search and the held-out check run through it), so it
  covers the Qwen-path families only, and of those what the table above says was run.
- One direction per edit: an adapter of rank 1. Two `heretic` entries may share a spec (their
  edits read the same block output), but the command writes one.
- Decode steps under `heretic` entries run on the CPU; use the adapter where speed matters.
- Datasets come through the hub's dataset viewer: the default configuration, text columns, no
  pinned revision. Files work without the network.
- The marker count is a crude measure: a reply can refuse without a marker or contain one
  while complying. The numbers above are counts of markers, not judgements of the replies.
