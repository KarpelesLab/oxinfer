# Qwen4

`Qwen/Qwen4-35B-A3B` (December 2026, Apache-2.0) is the release of the architecture previewed as
Qwen4-Exp ([Qwen3.8-Flash-Next](qwen-flash-next.md)): transformers' `qwen4_moe` classes
(`modular_qwen4_moe.py`) subclass the `Qwen4Exp*` ones without changing them (the generated
`modeling_qwen4_moe.py` differs from `modeling_qwen4_exp.py` in docstrings only; the config adds
defaults for the indexer and spells the MTP layer `indexed_attention`), and llama.cpp converts it
to the same GGUF architecture, `qwen4exp`. So it runs on `qwen4exp.rs`, which reads `qwen4_moe`
as Qwen4-Exp. The model is smaller: 40 layers of 2048 (3 Gated DeltaNet layers with 16 key and
32 value heads of 128, then one gated QSA attention layer with 16 query and 2 KV heads of 256),
256 experts (8 routed + 1 shared, 512 wide), 4 hyper-connection streams with a rank of 256, the
n-gram embedding before layer 2 (16 heads of 128 rows from a 160M-row table, 20.5B values), an
MTP layer, and Qwen3.5's vision tower (27 layers of 1152, no DeepStack) into 2048-wide tokens.

What is new is outside the network:

- **Tokenizer.** Qwen3.5's vocabulary, tiktoken-encoded: a word found whole in the vocabulary is
  one token (`ignore_merges`), and there is no NFC normalizer. The release's own tokenizer is
  Python code over `tiktoken.model`; the conventional `tokenizer.json` (with the chat template)
  is in `tokenizer-compat/`, which oxinfer fetches and reads when the top has none. unsloth's
  GGUF files name the split `qwen4` (`tokenizer.ggml.pre`), read as Qwen3.5's with whole words.
- **Chat format** (`encoding_qwen4.py`; the compat template renders the same text): every
  conversation opens with a system turn of its own, `Reasoning effort is set to high.` (`off`
  without thinking), which also holds the tools; a system prompt is a second system turn. The
  generation prompt opens the think block with no newline (`<think>`, or `<think></think>`
  without thinking), past replies are `<think>reasoning</think>` then the text and calls, and tool
  results are `tool` turns without `<tool_response>` tags. Tools are declared as JSON signatures
  and called with Qwen3.5's XML (`<tool_call>` / `<function=...>` / `<parameter=...>`). (Qwen's
  encoder tokenizes message text with special tokens off, so a user's `<think>` stays text; the
  rendered prompt here, like the compat template's, is tokenized as a whole.)
- **unsloth's GGUF files** write llama.cpp's merged weights: `attn_qkv_gate` (the Gated
  DeltaNet's `in_proj_qkv` rows then `in_proj_z`), `ssm_beta_alpha` (`in_proj_b` then
  `in_proj_a`) and `hc_*_down_inject` (the hyper-connection's low-rank down rows then its 4 write
  rows; `conversion/qwen4exp.py`, `_SHARED_INPUT_MERGES`). They are split again when the file is
  read: each half is a byte range of whole rows, so nothing is copied. The MTP layer is in the
  main file too (`blk.40`), and in `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`. The second file of every
  quant is the n-gram table alone (IQ4_NL up to UD-Q4_K_XL); unsloth's `engram/` folder has the
  same table at other precisions under another name, which is not picked up.

```sh
# 35.2 GB (11.5 GB of it the n-gram table, read a few rows a token); mmproj-BF16.gguf comes along
./target/release/oxinfer --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M -p "Why is the sky blue?"
./target/release/oxinfer --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M --think -p "How many primes are below 100?"
./target/release/oxinfer --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M --image painting.jpg -p "What painting is this?"
# MTP speculative decoding: the main file's own MTP layer, or unsloth's MTP file
./target/release/oxinfer --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M --mtp -p "Write a Python function that checks whether a number is prime."
./target/release/oxinfer --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
    --mtp-from ~/.cache/oxinfer/hub/unsloth--Qwen4-35B-A3B-GGUF/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf -p "..."
```

## Packagings

| Repository | What it is | Status |
|---|---|---|
| unsloth/Qwen4-35B-A3B-GGUF `:UD-Q4_K_M` | GGUF, two files (23.7 + 11.5 GB), `mmproj-BF16.gguf` (0.90 GB), `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (2.0 GB) | run: text, thinking, tools, images, MTP, server (below) |
| the same repository's other quants (`UD-IQ1_S` to `UD-Q8_K_XL`, `Q8_0`) | the same layout, other ggml types (IQ1-IQ4, Q2_K-Q6_K, Q8_0; table IQ4_NL, Q5_1 or Q8_0) | not run; the types are ones the GGUF loader reads |
| Qwen/Qwen4-35B-A3B (and its copy unsloth/Qwen4-35B-A3B) | bf16 safetensors, 113.7 GB; the table in 128 row shards with int64 hash constants, the vision tower, `mtp.*` | not run with its weights: on files of the real sizes holding the real headers, the small tensors (norms, hash constants) and zeros elsewhere, the model loads, a forward pass runs, `--mtp` loads its MTP layer, `--image` its vision tower (6.60 GB read per token) |
| Qwen/Qwen4-35B-A3B-FP8 | FP8 E4M3 experts in 128 x 128 blocks (one tensor per expert), the table FP8 with one scale (`ngram_embedding.weight_scale`), the rest bf16, 60.2 GB | not run with its weights, checked as the bf16 release (5.59 GB read per token); the FP8 table loads as an FP8 matrix with one block (a tiny checkpoint's FP8 table gives the logits of the same table in bf16 bit for bit) |
| unsloth/Qwen4-35B-A3B-MLX-4bit | MLX affine 4-, 5- and 8-bit weights, 34.0 GB | **not supported**: a layout of its own, not only a format: the hyper-connections' down and write rows merged into one quantized `input_mix_weight_down` of 260 rows, the n-gram table as 16 per-head 4-bit tables, convolution weights in MLX's `[C, K, 1]` order; no vision tower and no MTP layer in the files |

The `qwen4_moe` config, the tokenizer from `tokenizer-compat/`, the chat template there, the
table's shards and int64 constants, the fused QSA projection and the MTP layer's `fc_embedding` /
`fc_hidden` are also run on a tiny random checkpoint in the release's layout
(`qwen35_tiny.rs`, `write_qwen4`): one pass against three plus cached steps, MTP speculative
decoding against plain greedy decoding (the same tokens), the engine's rendering and a reply.

## Agreement

No transformers on this machine, so no reference run of the release's Python code. The GGUF was
compared with llama.cpp master (`59b7165`, 2026-12-03, a CPU build) on the same files:
`tools/llama_logits_dump.cpp` and `examples/qwen_greedy_dump.rs`, oxinfer on the CPU, each
greedy, every step until the first different token:

| prompt | tokens | same greedy tokens | KL (mean / max) | largest logit difference (mean / max) |
|---|---|---|---|---|
| chat, thinking ("Why is the sky blue?") | 28 + 48 | 8, then a near tie (llama.cpp: 0.51 / 0.48) | 1.8e-3 / 7.1e-3 | 1.5 / 2.5 |
| chat, no thinking (a prime-number function) | 35 + 48 | 1 (llama.cpp gives the other token 0.12, oxinfer 0.45 / 0.30) | 0.15 / 0.30 | 3.3 / 4.3 |
| raw text ("The history of the Roman Empire") | 6 + 32 | 12, then a near tie (0.49 / 0.44) | 1.9e-2 / 7.3e-2 | 1.6 / 2.5 |
| 4269-token prompt (QSA sparse past 2051 tokens) | 4269 + 24 | 8, then two tokens of 0.046 / 0.030 | 6.9e-2 / 0.17 | 2.6 / 3.3 |

These are larger than Qwen3.8-Flash-Next's (KL 2e-4 to 3e-3 against llama.cpp), and of the same
size as oxinfer against itself with the prompt run through the other kernel path
(`qwen_greedy_dump --chunk 7`, the first 5 steps): KL 7e-4 / 3.0e-3 on the first prompt, 3.9e-2 /
7.9e-2 on the second (where it picks llama.cpp's token at the step where the two split), 3.1e-2 /
7.0e-2 on the long one, logit differences up to 2.4-3.8. llama.cpp against itself at 16 and 32
threads is bit-identical. Layer by layer (`llama-eval-callback`: the sums of the first layer's
mixed input, -30.970 here against -30.968, and of every layer's streams), the two stay within 1-2%
over the first ten layers on the short prompt. So the differences look like this quantized
model's sensitivity to rounding (4 residual streams gated by sigmoids, 8 of 256 experts per
layer), not a misread weight; checked layer by layer only by those sums. llama.cpp's greedy texts
and oxinfer's are both coherent and differ after the splits.

## Speed and memory

Threadripper 9970X (32 cores, 125 GB) with an RTX 5080 (16 GB), the machine shared with other
jobs (load averages up to 58 at the end), UD-Q4_K_M mapped (not loaded: the files' pages the
model touches stay in the page cache). Decoding, 128 tokens, prompt lookup off, two runs each:

| | code (a prime-number function) | prose (a short story) |
|---|---|---|
| CPU (`--device cpu`) | 11.5, 14.4 tok/s | 12.6, 13.9 |
| CPU + MTP (`--mtp`, 3 drafts) | 15.4, 17.9 (77% of drafts accepted, 2.4 tokens per forward) | 13.1, 13.6 (1.02-1.09 tokens per forward) |
| `--device cuda` | 12.9, 14.6 | 13.0, 13.9 |
| `--device cuda` + MTP | 19.1, 21.2 (76-78%, 2.49 tokens per forward) | 15.4, 16.0 (1.67-1.79) |

The CUDA decode plan declines this model at its first hyper-connection op (`hc-pre`: the CUDA
kernels have none of Qwen4-Exp's ops, as for Qwen3.8-Flash-Next), so decoding and speculative
verification run on the CPU there too, and 35 GB of weights would not fit the card anyway; the
CUDA backend takes the prompt's matmuls. MTP with unsloth's `MTP/` file accepted 80% of the drafts
on the code prompt (2.54 tokens per forward), the main file's own layer 77%.

Prefill: 41-45 tok/s on prompts of 40-45 tokens (33-38 with `--device cuda`), 127 tok/s on a
328-token image prompt, 154 tok/s on 4269 tokens (156 with `--device cuda`), then 11.2 tok/s
decoding (12.0). llama.cpp on the same machine during the comparison (CPU, 32 threads): the 4269
tokens at 190 tok/s, then 13.6 tok/s decoding; 10.5 tok/s decoding a short prompt with
`llama-simple`'s default threads.

Memory (peak resident set, which counts the mapped weight pages touched): 13.3-15.6 GB decoding
after a short prompt, 16.4-16.9 GB with MTP, 17.8 GB with an image, 24.3-24.6 GB after the
4269-token prompt.

## Images, server

The vision tower is Qwen3.5's, as in [Qwen3.8-Flash-Next](qwen-flash-next.md) (`mmproj-BF16.gguf`
from the repository's top, `clip.projector_type` `qwen3vl_merger`, fetched with the model). Given
Vermeer's "Girl with a Pearl Earring" (500 x 592 JPEG, 328 prompt tokens), the model names the
painting and the painter, from the CLI and from the server (`image_url` content part); the server
also answered a tool request with a `get_weather` call (`{"city":"Paris"}`, `finish_reason`
`tool_calls`). Not compared with a reference tower (no transformers here).

Not done: CUDA decoding (the hyper-connection, n-gram and QSA ops have no CUDA kernels), the MLX
layout, the release's token-level anti-injection (message text tokenized with special tokens off),
reasoning efforts other than `high` / `off`, video input. Metal was not run with Qwen4 (no Mac
here); it runs Qwen3.8-Flash-Next's graph, which is the same.
