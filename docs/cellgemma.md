# CellGemma: perturbation response prediction

Google DeepMind's [CellGemma](https://huggingface.co/google/cellgemma-e4b) (`google/cellgemma-e4b`,
Apache 2.0) predicts how a cell's gene expression responds to a perturbation: a drug, a CRISPR
knockdown or activation, a cytokine, a clinical treatment. It works in two stages:

1. **The language model**, a Gemma 4 E4B fine-tune (`Gemma4ForCausalLM`, 8B parameters with the
   per-layer embeddings, 16 GB of bf16) whose vocabulary has one token per human protein-coding
   gene (282,240 tokens). Its prompt holds the perturbation, the control cell as its 1000 most
   expressed genes (`Source:`) and the dataset's mean-shift prediction as a ranked list too
   (`Mean Global prediction:`); it writes a ranked list of the genes whose change differs from
   that mean shift, `+GENE` (up) or `-GENE` (down).
2. **An expression decoder** per dataset (`decoders/<name>/`, 12 KB each): a batch norm and a
   ReLU MLP (13 inputs, 32-32-32, 1 output) run once per listed gene over 12 features (up or
   down, rank, how many up, how many down, a task one-hot) and the gene's baseline expression.
   Its output is the gene's change from the mean-shift baseline; the result is the predicted
   expression of every gene of the control and its log-fold change against the control.

The repository has 13 decoders: `tahoe`, `l1000`, `emeraldbay`, `sciplex` (small molecules),
`hepg2`, `jurkat`, `k562`, `rpe1` (Nadig / Replogle CRISPRi), `vcc`, `norman` (CRISPRa),
`parse`, `dong` (cytokines) and `tisch` (clinical). `controls_sample.json` has 100 control cells
of `tahoe` (A549) and of `k562`; `kg_sentences.json` the knowledge-graph sentences that describe
genetic and cytokine perturbations. A download of the repository takes them all (about 100 MB
beside the weights).

`src/cellgemma.rs` is the model card's pipeline step for step (`build_prompt`, `parse_genes`,
`ExpressionDecoder`, `reconstruct`); the language model is oxinfer's Gemma 4, unchanged.

## Use

```sh
# a K562 CRISPRi knockdown of MYC on sample control cell 0 (the run below: --seed 1) (the gene's knowledge-graph sentence
# comes from kg_sentences.json)
./target/release/oxinfer --model google/cellgemma-e4b --perturb k562 --knockdown MYC
# a drug on a Tahoe (A549) control cell
./target/release/oxinfer --model google/cellgemma-e4b --perturb tahoe --control-sample 3 \
  --drug Panobinostat --smiles 'Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1' --concentration '0.5 uM'
# your own control cell (log1p of library-size normalized pseudobulk counts), free text
./target/release/oxinfer --model google/cellgemma-e4b --perturb parse --control cell.json \
  --perturbation 'IFNG {kg:IFNG}' --perturb-out response.json
# /v1/perturbations requests, one JSON response per line
./target/release/oxinfer --model google/cellgemma-e4b --perturb-json requests.jsonl
```

The generated list is streamed to stdout, then the genes with the largest predicted log-fold
change:

```
+HBZ -VIM +BLVRB -C1QBP +SLC25A37 -PAICS +HBG2 -PPA1 +GYPB -WDR43 +ALAS2 -RRP1B +HBA1 -HSP90AA1 ...

306 up, 312 down (of 18238 genes), control cell GGGACCTGTCATGGCC-1; largest predicted changes (log-fold change, expression, control):
  C1QBP        -0.8459  1.6272  2.4731
  PAICS        -0.7993  1.2753  2.0746
  PPA1         -0.7802  1.5943  2.3745
  HSPD1        -0.7033  2.7058  3.4091
  HSP90AA1     -0.6827  2.7714  3.4541
  ...
  TXNIP        +0.6419  1.0846  0.4427
```

| Flag | |
|---|---|
| `--perturb DECODER` | the dataset's decoder (`k562`, `tahoe`, ...) |
| `--perturbation TEXT` | the perturbation in the training format; `{kg:GENE}` is replaced by the gene's knowledge-graph sentence |
| `--knockdown GENE` | a `Gene knockdown: <sentence>` line (repeatable: a combination is the lines one after another) |
| `--drug NAME`, `--smiles S`, `--concentration C` | `Drug name:` / `Drug SMILES:` / `Concentration:` lines (with units: `0.5 uM`) |
| `--control-sample N`, `--control-set NAME` | sample control cell N (default 0) of `controls_sample.json`, of the decoder's dataset or of `NAME` |
| `--control FILE` | the control as `{"genes": [...], "expression": [...]}` (upper-case HGNC symbols) |
| `--target-text FILE` | decode this output of the model instead of generating one |
| `--top-genes N` | genes listed (default 20) |
| `--perturb-out FILE` | the whole response as JSON, vectors included |
| `--perturb-json FILE` | requests in the `/v1/perturbations` format (an object, an array or one per line; `-` for stdin) |

Sampling is the model card's: temperature 0.7, with the checkpoint's top-k 64 and top-p 0.95,
up to 8192 new tokens; `--temp`, `--top-k`, `--top-p`, `--max-tokens` and `--seed` (default 42)
change it. Ranks carry meaning (earlier genes change more), and the list is sampled: two seeds
give two lists, which is how the model was evaluated.

The perturbation text follows the model card: small molecules as `Drug name:`, `Drug SMILES:`,
`Concentration:`; genetic perturbations as `Gene knockdown:` with the gene's sentence; a cytokine
as its gene name followed by that gene's sentence (`IFNG {kg:IFNG}`); a clinical treatment as
plain text. Pick the decoder that matches the assay and normalization of your control (decoders
do not transfer between bulk and single-cell data).

The ranked lists of the prompt are the values' order, highest first, above 0. Equal values (the
sample cells have many: log1p of small counts) are kept in the gene list's order; the model
card's `np.argsort` orders them in a way of its own, so the two prompts can differ in the order
of tied genes, and at the 1000th gene in which of them is listed. A gene of the control that has
no mean delta in the decoder keeps its expression in the baseline (the card's code would fail).

### Plain generation

The language model runs as any Gemma 4 too. It takes no system prompt (oxinfer gives CellGemma
none by default) and no thinking; the prompt must be the card's, which ends in `Target: ` with
a space the chat path trims, so the exact text goes in with `--raw`:

```sh
printf '<|turn>user\n%s<turn|>\n<|turn>model\n' "$(cat prompt.txt)" |
  ./target/release/oxinfer --model google/cellgemma-e4b --raw --temp 0.7 --max-tokens 8192
```

(`--perturb` builds that prompt itself; `--perturb-out` writes it in the response's `prompt`.)

## Server, library, C API

`POST /v1/perturbations` on a server that lists the model (as a chat model):

```sh
curl -s localhost:8080/v1/perturbations -d '{"model": "google/cellgemma-e4b", "decoder": "k562",
  "knockdown": ["MYC"], "control": {"sample": 0}, "seed": 1, "vectors": false}'
```

Request fields: `decoder` (required); a perturbation as `perturbation` (text, `{kg:GENE}`
expanded), `drug` (`{"name", "smiles", "concentration"}` or a name) and / or `knockdown` (a gene or
a list), combined in that order; `control` (`{"sample": N, "dataset": NAME}`, a number, or `{"genes":
[...], "expression": [...]}`; default sample 0 of the decoder's dataset); `temperature`, `top_k`,
`top_p`, `seed` (a random one, reported back, when absent), `max_tokens`; `text` (decode it
instead of generating); `top` (default 20); `vectors` (default true). The response:

```json
{"object": "perturbation", "model": "google/cellgemma-e4b", "decoder": "k562",
 "perturbation": "Gene knockdown: MYC\nMYC functional EP300\n...", "prompt": "...",
 "control_id": "GGGACCTGTCATGGCC-1", "text": "+HBZ -VIM ...", "up": [...], "down": [...],
 "top": [{"gene": "C1QBP", "lfc": -0.8459, "expression": 1.6272, "control": 2.4731}, ...],
 "finish_reason": "stop", "seed": 1, "usage": {...}, "elapsed_seconds": 27.1,
 "genes": [...], "control": [...], "baseline": [...], "expression": [...], "lfc": [...]}
```

`genes` is the control's gene list (upper case), and `control`, `baseline` (the mean-shift
prediction, `max(0, control + mean delta)`), `expression` (predicted) and `lfc` (`expression -
control`) are in its order. `finish_reason` is `length` when `max_tokens` cut the list short, and
`given` for a decoded `text`.

As a library, `Engine::perturb` (streaming the list to a callback) and `Engine::perturb_json`
(the JSON above); the steps on their own are in `oxinfer::cellgemma` (`ExpressionDecoder`,
`prompt`, `parse_genes`, `reconstruct`, `assets` for the decoders, samples and sentences of a
checkpoint):

```rust
use oxinfer::cellgemma::PerturbationRequest;
use oxinfer::engine::{Engine, EngineOptions, Flow};
let mut engine = Engine::load("google/cellgemma-e4b", &EngineOptions::default())?;
let mut req = PerturbationRequest::new("k562", "");
req.knockdown = vec!["MYC".into()];
req.seed = Some(1);
let p = engine.perturb(&req, &mut |_| Flow::Continue)?;
for (gene, lfc, expression, control) in p.top(10) {
    println!("{gene} {lfc:+.3} ({control:.3} -> {expression:.3})");
}
```

The call resets the conversation (before and after); the engine's sampling and chat settings
are left as they were. In C, `oxi_perturb(engine, request_json)` takes and returns the JSON, and
`oxi_perturb_info_json(engine)` lists the decoders and sample sets.

## Agreement with the reference

The language model is checked with `tools/ref_logits.py` (transformers 5.22, float32, CPU) on the
prompt of the K562 MYC knockdown above (4484 tokens, fed with `--raw` as the card writes it):

- the token ids are the same, all 4484 (the gene tokens of the extended vocabulary included);
- the last position's logits differ by at most 1.0e-4 (mean 2e-6) on the CPU; CUDA's are within
  7.6e-5 of the CPU's;
- greedy decoding gives transformers' 24 tokens on both, `+GYPB -VIM +BLVRB -WDR43 +HBZ -RRP1B
  +SLC25A37 -TSR1 +ALAS2 -PSMG1 +CRYM -NDUFAF2`.

The decoding is checked with `tools/ref_cellgemma.py`, the model card's code (its
`ExpressionDecoder` with the checkpoint's weights, `parse_genes`, `reconstruct`) run on oxinfer's
response (`--perturb-out`): on the sampled list above (306 up, 312 down, 606 distinct genes) the
parsed lists are the same, the baseline is identical and the predicted expression and log-fold
change are within 9.5e-7 of the reference over all 18,238 genes; the prompt is the same text when
ties are ordered as oxinfer orders them (with the card's `np.argsort`, 1130 of its 2004 listed
genes are at the same place, the others being equal values in another order). The same on the
Tahoe Panobinostat example (sample cell 3, a list of 2048 up and 2048 down, cut at 8192 tokens):
identical lists and baseline, expression and log-fold change within 3.6e-7. The unit tests run
the same pipeline on tiny random decoders against numbers from that script (`--tiny`), both
branches of the decoder's activation included, and the whole path (engine, server) on a tiny
random checkpoint (`oxinfer::cellgemma::tiny`).

No example outputs are published with the model to compare the sampled lists themselves with;
the one above is biologically plausible for MYC knockdown in K562 (ribosome biogenesis,
nucleolar and chaperone genes down, erythroid genes up).

## Speed

RTX PRO 6000 Blackwell (sm_120; the GPU otherwise idle, the 192-core host shared with other
jobs), bf16 weights, the K562 MYC prediction above:

| | prefill (4484 tokens) | decode |
|---|---|---|
| CUDA | 315 tok/s (14.2 s) | 100-111 tok/s (the 1236-token list in 12.4 s) |
| CUDA, `--quant q8` | 377 tok/s | 138 tok/s |
| CPU (96 threads) | 266 tok/s | 14 tok/s |

A prediction is about half prompt, half list: 27 s on CUDA for this one. Lists can run to the
8192-token limit (the Tahoe example: 4096 genes, 88 s of decoding at 93 tok/s). The CUDA prefill
in that table kept the GPU at 15-20%: every step of the prefill plan was declined and ran on the
CPU (below), which is fixed since.

**Prompts on CUDA (December 9).** Gemma 4 E4B's MLP products reach 1.6e6 (the first layer's
GELU(gate) times up), past f16's range, and the fast prefill GEMMs take their inputs as f16 rows:
every prompt step was declined ("an activation outside the GEMMs' range", `OXINFER_GPU_PLAN_DEBUG=1`)
and the CPU path ran it. Now a declined step records, for each GEMM whose input went past the
range, its largest value; that GEMM's f16 rows become its input times a power of two that brings
the largest value under 16384 (its outputs times the inverse, through the weights' factor:
exact), and the step runs again (nothing of the declined step is kept). The scales stay with the
plan: the first steps learn them (19 of E4B's GEMM inputs over the first three prompts, scales 2^-11 to 2^-2), later
steps run once. Inputs that stay in range are converted as before (scale 1, the same bits); the
f16 rows are clamped to f16's range, so a step past it stays finite and every input past the
range is measured in the same step. Applies to every model on the fast prefill plans.

One DGX Spark (GB10, sm_121, unified memory), the machine's cluster server idle, `parity_bench
google/cellgemma-e4b device=cuda lookup=0 draft=none`, warm, best of 3, tok/s:

| | pp512 | pp4096 | tg128 |
|---|---:|---:|---:|
| before | 134 | 134 | 24.2 |
| inputs past f16's range scaled | 1493 | 994 | 24.2 |
| + the sandwich norms and the heads' norms batched (below) | **3568** | **1808** | 24.2 |
| `quant=q8`, before | 263 | 204 | 41.3 |
| `quant=q8`, after | **3627** | **1818** | 41.3 |

Measured again later the same day (the same machine and settings): master `b7a08e5` built
again 2707 / 1617 / 24.0 (`quant=q8` 2813 / 1625 / 41.1), master `50b94ae` 2713 / 1605 / 24.0
(3570 / 1646 / 41.2): pp512 was bimodal from run to run (2700-3360) and pp4096 11% under the
rows above, with the same code. Two causes, both for unified memory ([platforms](platforms.md#prompts-on-the-gb10)):
a step's hidden rows came down into the prompt's freshly allocated buffer, whose pages the
driver filled at 80 ms per 10 MB (now written first: 3 ms), and the graph (66,826 activation
floats a token) took the small graphs' 1024-token steps, 7% slower here at 4096 tokens than
512 (now from 50,000 floats down only). After both:

| | pp512 | pp4096 | tg128 |
|---|---:|---:|---:|
| master (`50b94ae`) | 2713 | 1605 | 24.0 |
| after | **3446** | **1841** | 23.9 |
| `quant=q8`, master | 3570 | 1646 | 41.2 |
| `quant=q8`, after | **3605** | **1840** | 41.0 |

(pp512 after: 3350-3590 over five runs.) `pf_check` (2100 tokens, then 32 greedy tokens)
against the CPU path: 32 of 32 tokens, the top-20 log-probabilities within 1.8e-3 (2.5e-3
before).

The RTX PRO 6000 above (otherwise idle), the same `parity_bench` settings, tok/s; "scales" is
master `52d121a` (the rescaling above), "after" master with the residual's add + norm and the
per-head norms of every token in one launch (`b7a08e5`, above: Gemma 4's sandwich norms ran as a
launch per token in prefill steps, 108 of a 512-token step's 278 ms here) and the grouped
experts' round ([Qwen4](qwen4.md#cuda-prompts-and-adapters-december-9); nothing of it is
CellGemma's but the batched norms):

| | pp512 | pp4096 | tg128 |
|---|---:|---:|---:|
| before (`8e01551`) | 267 | 314 | 116.9 |
| scales | 1388 | 3096 | |
| after | **12754** | **7617** | 114.5 |

A 2100-token prompt then 32 greedy tokens (`pf_check`) against the CPU path: the same 32
tokens, the last prompt position's top-20 log-probabilities within 3.6e-3.

Decoding reads the 9.4 GB of bf16 weights a token (about 220 GB/s here): `--quant q8` halves
that. A 1292-token chat prompt: the last position's logits within 7.4e-3 of the CPU path's (KL
6e-11), and the 48 greedy tokens after it the CPU's, token for token.

The prefill plans then still ran two of Gemma's ops a token at a time: the sandwich norm's
residual step (`dadd_norm`, two a layer) and the norms of several rows a token (the heads'
query / key / value norms). They take a step's tokens in one launch now (`dadd_norm_t`,
`dnorm_rt`, each token's arithmetic the one-token kernel's: the logits are bit-identical), and
since every op of the graph then has such a launch, the Q8 / Q4 weights of `--quant` get a
prefill plan too (they were declined, "an op without a kernel over a step's tokens", which
now names the op, and their prompts ran op by op). With `--quant q8` the 1292-token prompt's
last logits are at KL 2.9e-7 from the CPU path's on the same weights, the same top token.

The K562 MYC prediction (4484 prompt tokens, `--perturb k562 --knockdown MYC`, the CLI's
whole prefill including the plan's build and its first steps' rescaling): 30.1 s (149 tok/s)
before, 7.3 s (616 tok/s) with the range scaling alone; its list decodes at 22.4 tok/s (36
tok/s with `--quant q8`).

**Metal (M3 Ultra, December 9).** Mac Studio, M3 Ultra (80-core GPU, 96 GB), otherwise idle,
under `caffeinate -d -i -u`: whole prompts and decoding steps on the GPU plans (Gemma 4 E4B's,
nothing of CellGemma's). `parity_bench google/cellgemma-e4b lookup=0 draft=none`, warm, best of
3, tok/s:

| | pp512 | pp4096 | tg128 |
|---|---:|---:|---:|
| Metal, bf16 | 2761 | 3589 | 66.9 |

The K562 MYC prediction above (`--seed 1`): the 4484-token prompt in 1.39 s (3216 tok/s), the
1058-token list in 17.8 s (59.5 tok/s at that depth), 35 s with the 16 s load from disk; the list
opens as the CUDA run's (`+HBZ -VIM +BLVRB -C1QBP +SLC25A37 -PAICS +HBG2 ...`; later the
sampled lists part), 254 up and 273 down. Decoding is bound by the weights' bytes: a step reads 9.39 GB
(the 282,240-row head 1.44 GB of it), 628 GB/s at 66.9 tok/s, the matvecs alone
(`OXINFER_DEC_ONLY=barrier,mv`) 703 GB/s, near the bf16 matvec's rate on this GPU; `--quant q8`
would halve the bytes. llama.cpp's Homebrew build there (5780) does not load Gemma 4.
