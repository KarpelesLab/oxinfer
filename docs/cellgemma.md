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

## The CPU's steps in two planes

On quantized weights (`--quant q8` / `q4`) the CPU's decode kernels round each activation to
int8 before a product. Until December 19 this model's did so once (one plane), as every
dense model's did, and a step was then up to 0.04 nats from the model's own float pass on
ordinary text and half a nat at the worst position met (the second token after `<bos>`,
which the device self-check of a CUDA load compares: a sound device was taken out of use for
it, [platforms](platforms.md#the-cpus-own-rounding)). A greedy reply left the float pass's
text at its 24th or 43rd token as `q8` and at its 8th or first as `q4`.

A dense model of the Gemma family now rounds in **two planes** (the second is the rounding of
what the first left; the routed Gemma models take three,
[Gemma 4 26B](gemma-4-26b.md#the-cpus-int8-activations-three-planes-december-2026)).
Measured with `examples/planes_check` on the released E4B checkpoint, two prompts (28 and
369 tokens), a float prompt pass and then 100 greedy steps on the decode kernels, each step
against the float pass's; a DGX Spark (20 threads) and a Threadripper 9970X (16 threads, the
machine busy with other work):

| | steps: mean KL from the float pass (largest) | replies of the two prompts leaving the float text | Spark, steps tok/s | 9970X, steps tok/s |
|---|---|---|---|---|
| `q8`, one plane | 4.7e-3 to 4.9e-3 (3.9e-2) | at step 24 and 43 | 21.5 to 21.8, 20.3 to 20.4 | 10.6 to 11.4, 11.1 to 11.5 |
| `q8`, two planes (the default) | 7e-8 to 9e-8 (6.6e-7) | neither | 21.1 to 21.5, 20.2 (1 to 2% less) | 10.2 to 10.9, 10.6 to 11.0 (3 to 5%) |
| `q8`, three planes | 2e-9 | neither | 21.5, 20.1 | |
| `q4`, one plane | 3.5e-3 to 5.3e-3 | at step 8 and 1 | 39.1 to 39.2, 33.6 to 33.8 | 20.3 to 21.1, 18.7 to 20.2 |
| `q4`, two planes (the default) | 7.4e-8 to 7.9e-8 | neither | 35.7 to 37.2, 32.1 to 32.9 (3 to 9%) | 18.6 to 20.0, 15.6 to 18.8 (5 to 9%, one round 17% on the busy machine) |

Whole runs of the command line on the CPU (a prompt of 89 tokens, 96 tokens of reply, three
runs each): `q8` decodes at 21.4 to 22.6 tok/s with one plane and 21.6 to 22.4 with two on
the Spark, 12.7 to 12.9 and 11.8 to 12.4 on the 9970X (4 to 7%); `q4` at 40.4 to 41.2 and
37.0 to 39.1 on the Spark (4 to 8%), 20.9 to 22.7 and 19.0 to 19.5 on the 9970X (8 to 15%).
The replies differ between the two, as they must: one plane's was the one that left the
float pass's text.

What two planes do not buy cheaply, and what was therefore left:

- **Short passes on the decode kernels** (a pass of up to 15 tokens: the tokens a lookup or
  a draft proposes, verified at once) share the steps' rounding, so that a verified token
  is the token a step gives; they take the two planes too and are 23% slower as `q8` on the
  Spark (67 to 52 tok/s in passes of seven; 16 to 19% on the 9970X) and 37 to 40% as `q4`.
  Their largest distance from the float pass goes from 1.96 nats to 5.6e-6.
- **The prompt's matrix products** (passes of 16 tokens and more) keep the engine's fast
  GEMM, which rounds once: 250 to 315 tok/s on the Spark and a mean 0.005 to 0.011 nats a
  position from the float pass (1.3 at the worst, the same likeliest token at 499 of 516
  positions), where the two-plane GEMM reads 151 to 175 tok/s (40 to 45% less; 13 to 21%
  less on the 9970X) at 3e-7. That is more than correctness may cost unasked:
  `--prefill-gemm int8x2` (or `exact`) selects it.

`OXINFER_GEMMA_ACT_PLANES=1` gives the steps of before. On a CUDA device nothing changes: a
dense Gemma's decode plan keeps its one plane there (`model::device_act_planes`), measured
0.00001 nats from the CPU's two-plane steps at a load of this checkpoint in either format.
On Metal it was not run.

The other families that round once on the CPU, for comparison (the same tool, the Spark;
they were left at one plane, because the decode plans of the Qwen and Llama path on a CUDA
device round as the CPU does, and moving one side alone would part the two):

| model, steps | one plane: mean KL (largest) | two planes | tok/s, one -> two |
|---|---|---|---|
| MiniCPM5-15B-A2.5B safetensors `q8` | 1.7e-3 to 4.8e-3 (8e-2), the texts part at step 24 and 1 | 3e-8 to 4e-5 | 34.6 to 35.6 -> 32.8 to 33.1, 29.9 to 30.6 -> 27.8 to 29.9 (2 to 7%) |
| Llama-3.2-1B Q4_K_M | 3e-5 to 2.9e-4 (1.2e-3), one text parts at step 14 | 5e-9 | 119 to 125 -> 115 to 120, 103 to 105 -> 100 to 102 (3 to 4%; on the 9970X 3 to 10%, Q8_0 5 to 11%) |
| Orpheus 3B Q4_K_M | 1.3e-4 to 1.7e-4 | 2e-9 | 49.4 to 49.8 -> 47.7 to 48.8, 40.4 to 40.7 -> 39.2 to 39.8 (1 to 4%) |
| Qwen3.8-27B UD-Q4_K_M | 4.5e-5 to 7.6e-5 (1.9e-3) | 1e-9 | 7.24 -> 6.96, 6.98 -> 6.42 to 6.73 (4 to 8%) |
| Raon-1 nano `q8` | 3.0e-4 to 5.6e-4 (5.3e-3), one text parts at step 70 | 4e-9 to 8e-9 | 51.9 to 52.2 -> 51.3 to 51.6, 50.7 to 51.6 -> 50.1 to 50.7 (1%) |
| Raon-1 nano `q4` | 4.3e-5 to 8.8e-4 (4.5e-3), one text parts at step 85 | 7e-10 to 1.4e-8 | 70.8 to 76.6 -> 72.7 to 72.8, 76.8 to 77.1 -> 73.4 to 73.7 (4 to 5%) |

Their steps are a tenth to a hundredth of what CellGemma's were from the float pass, and
within the cost a correct default may have; they are the next candidates, with their device
plans moved in the same change.
