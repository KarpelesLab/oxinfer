# Looped Qwen4

`sliderforthewin/Looped-Qwen4-35B-A3B` (MIT; trainer and runtimes in `jasontitus/loopedqwen` and
`jasontitus/loopedqwen-next`) is not a model. It is a loop adapter (26.1M parameters, 12.8M of
them other than its zero LoRA pairs) for an unchanged [Qwen4-35B-A3B](qwen4.md): it runs the
base's layers 12-27 (four blocks of three Gated DeltaNet layers and one QSA layer) `T` times per
token instead of once. The layers before them
(the n-gram embedding included) and after them run once. Between passes, a workspace entry mixes
the streams entering the loop with the ones the last pass left, and four cross-pass mixers (before
layers 15, 19, 23 and 27, the QSA layers) add a projection of the last pass's exit. The
checkpoint's layer LoRA pairs are all zero (its `B` matrices), so every pass runs the base's own
weights. The authors recommend `T = 3`, the depth it was trained at, and report gains on reasoning
benchmarks (LiveCodeBench v6 48.3% to 66.7%, AIME 2024 86.7% to 93.3%, with vLLM on the FP8
release).

```sh
# unsloth's UD-Q4_K_M (35.2 GB) and the adapter (0.1 GB): layers 12-27 three times per token
./target/release/oxinfer --model sliderforthewin/Looped-Qwen4-35B-A3B --think -p "How many primes are below 100?"
# two passes; another quant of the base (:QUANT names unsloth's file)
./target/release/oxinfer --model sliderforthewin/Looped-Qwen4-35B-A3B:UD-Q4_K_XL --loop-depth 2 -p "..."
# any Qwen4 base with the adapter (a repo id, a folder holding ckpt_best.safetensors, or the file)
./target/release/oxinfer --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M --loop sliderforthewin/Looped-Qwen4-35B-A3B -p "..."
# LoopCD-Hidden (the authors' other setting): the last pass pushed away from the first
./target/release/oxinfer --model sliderforthewin/Looped-Qwen4-35B-A3B --loop-cd 0.15 -p "..."
# the server: the model reference, or per-model options (loop, loop_depth, loop_cd)
./target/release/oxinfer serve --model sliderforthewin/Looped-Qwen4-35B-A3B \
    --model looped2=sliderforthewin/Looped-Qwen4-35B-A3B,loop_depth=2
```

`--loop-depth 1` (or `loop=none`) runs the base model. In the library: the `EngineOptions` keys
`loop`, `loop_depth` and `loop_cd`, or `QwenModel::attach_loop` on a loaded Qwen4. Depths up to
8 are accepted (the checkpoint's `max_passes`); past 3 the per-pass gates reuse the last trained
slots, as the authors' code does.

## What runs

From the trainer's `loop_math.py` and `LoopedQwen4Exp.forward_from_anchor` (`loopedqwen-next`),
with `A` the four residual streams entering layer 12 (the anchor), `S` the streams leaving layer
27 in the previous pass, per stream `s` of 2048 and `rms(x) = sqrt(mean x^2 + 1e-6)`:

- **Entry** (before each extra pass `p = 1..T-1`): `ns = rmsnorm(S) (1 + w_s)`, `na = rmsnorm(A)
  (1 + w_a)`, `d = B (A_r [ns ; na])` (rank 128), then `x = A + tanh(g_s) (ns rms(A) / rms(ns) - A)
  + tanh(g_m) d rms(A) / rms(d)`.
- **Mixers** (before layers 15, 19, 23 and 27 in the extra passes, from the same `S`): `d = B_l
  (A_l rmsnorm(S) (1 + w_l))`, `x = (1 + tanh(dk)) x + tanh(g) d rms(x) / rms(d)`.
- **Gates** (per element): `g = g_base + g_pass[p - 1] + g_rem[T - 1 - p]`, the two indices
  clamped to `max_trained_passes - 2` (1).
- **LoopCD-Hidden** (off unless asked): before layer 28, `x' = x + w (x - S_0)` rescaled per
  stream to `rms(x)`, `S_0` the first pass's exit.

This is the v4 form of the checkpoint's metadata (`delta_rms_match`, `s_hat_mode = rms_match`,
`mixer_source = core_exit`); other forms are refused at load rather than misread. The gates are
small: `tanh(g_s)` reaches 3.6%, `tanh(g_m)` 0.5%, the mixers' 0.4%. So each extra pass starts
from about the anchor again, and the loop's output stays near the base's (a KL of 7e-3 to 2e-2
per token, below).

**Caches.** Each pass's layers keep their own KV caches, QSA indexer keys and Gated DeltaNet
states: the trainer runs every pass over the whole sequence, and the authors' vLLM plugin gives
each extra pass and layer a cache entry of its own (`loop_pass_{p}.layers.{l}`). A session holds
them as slots after the base layers' (`QwenSession`), so the device plans, rewinds (speculative
decoding) and prompt passes handle them as more layers. The n-gram embedding (before layer 2) runs
once per token, outside the loop.

## Which bundle

The repository has five: the canonical f32 checkpoint (`ckpt_best.safetensors`, 104.6 MB, with
`ckpt_best.json`), the same in the alesha-v3 layout for vLLM, and three exports for one depth each
(`loop/` and `sushi/` for beamivalice/sushi, `mlx/` for Hibana), with the projections rounded to
bf16 and the gates folded for `T = 2` or `3` (and in the `sushi/` ones, the `tanh` folded in
too). oxinfer reads `ckpt_best`: it is the trainer's own parameters, in f32, with the per-pass
tables, so any depth folds from it as the trainer computes it. The exports are refused with a
message naming it.

## Agreement

- **The adapter's math against the authors' code.** `loop_math.py` from `loopedqwen-next` (its
  `FourStreamWorkspaceEntry`, `GroupedCrossPassMixer` and `apply_loop_cd_hidden`, loaded from its
  own folder with PyTorch 2.15 for the CPU in a venv on the RTX PRO 6000 machine; `ckpt_best`
  loaded into them strictly), given the streams oxinfer computed for 48 tokens of
  [qwen4.md](qwen4.md) on the real UD-Q4_K_M (`qwen4_loop_check --dump`: the anchor, the first
  pass's exit), against oxinfer's entry of both extra passes at `T = 3`, all four mixers of both
  and LoopCD-Hidden (`w = 0.15`): at most 1.9e-6 apart (absolute), 7.9e-5 of the change the
  adapter makes to its input.
- **The composition.** The authors' whole model was not run: it needs transformers' `qwen4_moe`
  and the bf16 base (113.7 GB), neither on these machines. Which layers loop, where the entry and
  the mixers sit, which streams they read and that each pass has its own caches are oxinfer's
  reading of `forward_from_anchor` and of the vLLM plugin's cache entries. A test
  (`qwen4_loop_matches_reference`, `qwen35_tiny.rs`) checks oxinfer's implementation against a
  plain transcription of that reading: on a tiny random Qwen4 of six layers (a QSA layer and a
  Gated DeltaNet layer in the loop, a coda after it) with a tiny adapter in the release's layout,
  the reference runs each pass in a session of its own, layer by layer, the adapter's math in f64
  from the raw tensors; depths 2, 3 and 5 and LoopCD-Hidden agree with it within 1e-3 of the
  logits' scale over a prompt in three passes and four steps, and the passes move the logits by
  more than 5% of their scale. Depth 1 gives the base model's logits bit for bit. MTP speculative
  decoding over the looped model gives its plain greedy tokens.
- **CUDA and Metal.** The decode, multi-token (speculative verification) and prefill plans take
  the loop (`Op::LoopBlend`, one new op for the entry, the mixers and LoopCD-Hidden; the low-rank
  projections are f32 matrices). On the tiny model the device's logits are the CPU path's within
  2e-3 on CUDA (RTX 5080: one-token steps, passes of 1 to 8 tokens, the prefill plan, MTP's
  greedy tokens) and within 3.3e-7 on Metal (M3 Ultra: 24 greedy steps, a 4-token pass, MTP).
  On the real UD-Q4_K_M (RTX PRO 6000), CUDA steps against the CPU path from the same state
  (`OXINFER_GPU_DECODE_CHECK=1`, 48 steps after a 200-token prompt): the same argmax at 47 of 48
  steps and a mean KL of 4.6e-3 at depth 1, 45 of 48 and 1.8e-2 at depth 3. On the M3 Ultra
  (Metal, the same files and check): 48 of 48 and 9.7e-3 at depth 1, 47 of 48 and 6.5e-3 at
  depth 3. On the tiny model the depth-3 graph agrees with the CPU as closely as the base's, so
  CUDA's larger spread at depth 3 is taken to be rounding over 1.8 times as many layers (not
  traced further).

## Effect

Teacher-forced NLL on texts the adapter was not trained on, 2048 tokens each (`qwen4_loop_check`,
UD-Q4_K_M, the CUDA prefill plan, passes of 512 tokens), and the KL of each depth's distribution
from depth 1's:

| text | T = 1 | T = 2 | T = 3 | T = 3, LoopCD 0.15 | KL from T = 1 (T = 3) |
|---|---|---|---|---|---|
| README.md (prose, tables) | 1.5667 | 1.5702 | 1.5695 | 1.5694 | 6.7e-3 |
| docs/performance.md | 1.5497 | 1.5529 | 1.5506 | 1.5525 | 8.0e-3 |
| src/qwen4_loop.rs (written for this) | 1.4561 | 1.4561 | 1.4541 | 1.4541 | 1.0e-2 |
| src/kernels.rs | 1.1659 | 1.1704 | 1.1712 | 1.1723 | 8.9e-3 |
| AIME 2024's 30 reference solutions as chat turns (`<think>` solution `</think>` answer), 8192 tokens | 0.9936 | 0.9868 | 0.9880 | 0.9866 | 1.5e-2 |

On plain text and code the depths are level (within 0.005 nats either way). On reasoning in the
chat format, which the adapter was trained on, two and three passes lower the NLL by 0.006-0.007
nats, the size of the authors' own held-out gain (0.0073 at `T = 2`, 0.0076 at `T = 3`, on their
validation set). Metal's prefill plan on the M3 Ultra, the first 4096 tokens of the same chat
text: 1.2296 / 1.2257 / 1.2232 at `T = 1 / 2 / 3`. The CPU path's figures differ from the CUDA
plan's by more than the depths do (qwen4.md, 1024 tokens, `T = 1 / 2 / 3`: 2.3183 / 2.3085 /
2.3116 nats on the CPU, 2.2833 / 2.2838 / 2.2970 on CUDA; the base 0.035 apart), so depths are
compared on one path only.

Six AIME 2024 problems (the `HuggingFaceH4/aime_2024` statements with "Please reason step by
step, and put your final answer within \boxed{}.", `--think`, greedy, at most 16384 tokens;
UD-Q4_K_M on CUDA, prompt-lookup drafts on), at depths 1 and 3 (problem: answer; what each
depth boxed, in how many tokens):

| problem | answer | T = 1 | T = 3 |
|---|---|---|---|
| 28 (the greatest four-digit N) | 699 | 699, 4955 tokens | 699, 2804 |
| 26 (the equilateral hexagon) | 80 | none: stopped at 16384 | 80, 5893 |
| 14 (the eight circles of radius 34) | 197 | none: stopped at 16384 | none: stopped at 16384 |
| 11 (the two rectangles) | 104 | 104, 4478 | 104, 3253 |
| 19 (the unit segments in the first quadrant) | 23 | 23, 4682 | 23, 8685 |
| 7 (the boxes of surface area 54) | 721 | 721, 3423 | 721, 2172 |

Five against four, and fewer tokens on three of the four both solved: in line with the authors'
claim (fewer tokens and more solved), but six greedy runs are anecdotes, not a measurement. The
problem numbers are the dataset's order from 1; 28 is the one their earlier Qwen3.8 runs
(`runs/v3_bugopt`) solved at `T = 2` and 3 but not at 1. The answers read coherently at both
depths (the depth-3 hexagon solution first recalls a wrong answer, 70, then derives 80).

## Speed

Each extra pass runs 16 of the 40 layers again: 1.4 times the base's work per token at
`T = 2`, 1.8 times at `T = 3`, and decoding slows about that much. RTX PRO 6000 Blackwell (96
GB) in a 192-thread machine shared with other jobs, UD-Q4_K_M, the release build, 128 greedy
tokens after the chat prompt, prompt lookup off (`--no-lookup`), two runs each on CUDA:

| | code (a prime-number function) | prose (a short story) |
|---|---|---|
| `--device cuda`, T = 1 | 125.3, 131.8 tok/s | 123.9, 131.1 |
| T = 2 | 94.2, 93.8 | 89.4, 93.8 |
| T = 3 | 71.8, 73.5 | 70.9, 72.5 |
| `--device cpu`, T = 1 / 2 / 3 | 15.2 / 11.1 / 8.6 | 14.9 / 11.1 / 8.5 |

Mac Studio M3 Ultra (96 GB), Metal, the same files, prompts and settings, the `ci` profile's
build (release optimizations without LTO), under `caffeinate`, two runs each (the first one read
the weights from storage):

| | code | prose |
|---|---|---|
| Metal, T = 1 | 75.1, 88.3 tok/s | 70.7, 88.5 |
| T = 2 | 61.0, 63.0 | 59.8, 63.8 |
| T = 3 | 49.1, 50.0 | 47.3, 49.9 |

With prompt lookup on (the default), the AIME runs above decoded at 88-128 tok/s at `T = 1` and
62-69 at `T = 3`. MTP speculative decoding (`--mtp`, the GGUF's MTP layer) works over the loop:
on the code prompt at `T = 3` it gave plain decoding's 96 greedy tokens exactly, 79% of the drafts
accepted (2.44 tokens per forward), at 64.2 tok/s against 75.9 plain: as for the base on this
card, the verification passes cost more than they save.

December 6, after MTP's drafts moved to the device and the multi-token steps' launches were
batched ([Qwen4](qwen4.md#cuda-decoding)), the same card at load averages 45 to 120, builds
without LTO, `--loop sliderforthewin/Looped-Qwen4-35B-A3B --loop-depth 3`, one run each, tok/s
(code / prose): plain 69.8 / 62.1 before and 85.0 / 83.4 after; with `--mtp` 65.8 / 50.0
before and 114.0 / 82.7 after (2.49 and 1.55 tokens per forward), the greedy replies plain
decoding's byte for byte.

Prompts: the CUDA prefill plan read the 8192-token chat text above at 312-336 tok/s at `T = 1`,
241 at `T = 2` and 185-209 at `T = 3` (passes of 512 tokens, the plan's building included);
Metal's prefill plan read its first 4096 tokens at 421, 373 and 338. The extra passes' caches
are those of 16 more layers per pass: at `T = 3`, 8 more KV caches (and indexer keys) and 24
more Gated DeltaNet states than the base's 10 and 30. The adapter takes about 0.1 GB of memory.

Concurrent requests on CUDA (December 16): the server's batched decode steps take the looped
model as they take the base ([Qwen4](qwen4.md#concurrent-requests-on-cuda-december-16)), each
row its one-token step bit for bit (the tiny looped model in `tests/cuda_qwen4.rs`). One DGX
Spark, UD-Q4_K_M, depth 3, 160 greedy tokens a request, the `ci` profile: 32.4 tok/s alone and
38.5 / 53.3 / 63.5 in all with 2, 4 and 8 requests at once, against 31.1 / 26.8 / 25.7 when
they took turns, every reply its request's alone.

## Not done

- The authors' whole model as a reference (transformers' `qwen4_moe` and the bf16 base); the
  composition is checked against a transcription of their code (above).
- Adapters with nonzero layer LoRA pairs (refused at load), the v3 forms (`delta_rms_match`
  off, `s_hat_mode = mul_ref_rms`, `mixer_source = layer_tap`), the global LoopCD RMS mode, and
  the one-depth exports (`loop/`, `sushi/`, `mlx/`).
- Weight streaming and split models with a loop adapter (refused).
- The benchmarks themselves: only the problems above were run.
