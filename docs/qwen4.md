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
A loop adapter that runs its layers 12-27 two or three times per token is in
[Looped Qwen4](looped-qwen4.md).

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
| unsloth/Qwen4-35B-A3B-GGUF `:UD-Q4_K_M` | GGUF, two files (23.7 + 11.5 GB), `mmproj-BF16.gguf` (0.90 GB), `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (2.0 GB) | run on the CPU (x86-64 and an M3 Ultra) and on Metal: text, thinking, tools, images, MTP, server (below) |
| the same repository's other quants (`UD-IQ1_S` to `UD-Q8_K_XL`, `Q8_0`) | the same layout, other ggml types (IQ1-IQ4, Q2_K-Q6_K, Q8_0; table IQ4_NL, Q5_1 or Q8_0) | not run; the types are ones the GGUF loader reads |
| ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF `:IQ2_S`, `:Q2_K_XL`, `:IQ3_XXS`, `:IQ3_S` | for little memory: GSQ-quantized GGUFs with a ggml type per tensor (RCO's choice; routed experts IQ1_S to IQ3_S, the rest IQ4_XS to Q8_0), 13.4-16.6 GB, merged weights as unsloth's; the n-gram table, every build's second part, is shipped once in `ngram/` (BF16 41 GB, Q8_0 21.8 GB) instead of as `-00002-of-00002.gguf`: `org/name:QUANT` fetches the one already in the cache, else the smaller, and links it as the part (as llama.cpp wants it) | `:IQ2_S` run on x86-64: correct, coherent replies; CUDA decode (RTX PRO 6000) 110-153 tok/s, prefill ~100 tok/s on short prompts; CPU decode 19 tok/s; Metal (M3 Ultra): decode 106-108 tok/s, prefill 1768 / 2161 tok/s at 512 / 4096 tokens (below) |
| ggml-org/Qwen4-35B-A3B-GGUF `:Q4_K_M` (also `:Q2_K`, `:Q8_0`) | llama.cpp's own conversion: three parts, the first metadata alone (10.9 MB) and every tensor in the two after it, 32.9 GB; merged weights as unsloth's, the n-gram table inside (IQ4_NL), no MTP layer in the model (`mtp-Qwen4-35B-A3B-Q8_0.gguf` and two more beside it), `mmproj-Qwen4-35B-A3B-Q8_0.gguf` | not run with its weights: on files of the real sizes holding the real headers and zeros elsewhere, the model loads and a forward pass runs (3.18 GB read per token). Until December 17 the load failed (`missing tensor ...linear_attn.in_proj_qkv.weight`): a later part of a split file has no metadata, and the merged weights in it were not split; they are now split by the first part's (`gguf::hf_tensors_of`). Its Q8_0 projector (0.61 GB) was run, with unsloth's UD-Q4_K_M weights on CUDA: a red disc is described as a red circle |
| Qwen/Qwen4-35B-A3B (and its copy unsloth/Qwen4-35B-A3B) | bf16 safetensors, 113.7 GB; the table in 128 row shards with int64 hash constants, the vision tower, `mtp.*` | not run with its weights: on files of the real sizes holding the real headers, the small tensors (norms, hash constants) and zeros elsewhere, the model loads, a forward pass runs, `--mtp` loads its MTP layer, `--image` its vision tower (6.60 GB read per token). The same layout with fine-tuned weights (Cloudflare/clef-2: the same n-gram table, the other shards changed) was run against transformers on its last hidden states, through its decision head, text and an image: see [Clef-2](clef.md#checks) |
| Qwen/Qwen4-35B-A3B-FP8 | FP8 E4M3 experts in 128 x 128 blocks (one tensor per expert), the table FP8 with one scale (`ngram_embedding.weight_scale`), the rest bf16, 60.2 GB | not run with its weights, checked as the bf16 release (5.59 GB read per token); the FP8 table loads as an FP8 matrix with one block (a tiny checkpoint's FP8 table gives the logits of the same table in bf16 bit for bit) |
| shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB (and the author's other builds) | LookAtMyQuant's `qwen4-packed-1-split`: 2-4 bit Lloyd-Max / trellis codes in a Hadamard-rotated basis, 2.9 GB resident, cold experts and the n-gram table read from storage, two router sets | run on the CPU, Metal (decoding on the GPU, 29 tok/s on an M3 Ultra against 17-18 on its CPU) and CUDA (46-47 tok/s on an RTX 5080), the iOS Simulator; against the reference runtime as close as it is to itself: see [LookAtMyQuant](lookatmyquant.md) |
| OBLITERATUS/Qwen4-35B-A3B-OBLITERATED | BF16 safetensors with vision and MTP, 113.7 GB | loaded using the published headers and n-gram hash constants with zero weights |
| OBLITERATUS/Qwen4-35B-A3B-OBLITERATED `:Q4_K_M` or `:Q8_0` | one text GGUF under `gguf/`, 35.52 or 59.08 GB, no projector | Q4_K_M ran on CPU with real weights. Q8_0 loaded from its header over zeros |
| OpenUncensored/Qwen4-35B-A3B-Uncensored | the bf16 release with 78 tensors edited (refusal directions removed from the residual writers of layers 8-33), 113.7 GB, and `edit.safetensors` (1.3 MB), the edit itself | the files are the release's but for 17 of the 33 shards (same config, index, tokenizer files and tensor headers), and like the release it was **not run with its weights**: on files of the real sizes holding its real headers, its small tensors and zeros elsewhere, the model loads, a forward pass runs, `--mtp` loads the MTP layer, `--image` the vision tower, and `--lora` attaches its own `edit.safetensors` to the bf16 layout (6708 updates; 6.60 GB read per token). Its weights were run as the publisher's GGUF (the next row), and the edit was run by itself: `--lora OpenUncensored/Qwen4-35B-A3B-Uncensored` on unsloth's UD-Q4_K_M, CPU and CUDA, and it reproduces the release's edited tensors from Qwen's ([below](#openuncensoreds-edit)) |
| OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF `:Q4_K_M` (also `:Q6_K`, `:Q8_0`) | the publisher's GGUF of its edited weights, llama.cpp's conversion as ggml-org's but in one file (36.0 GB): merged weights, the n-gram table inside (Q5_0; Q8_0 in the two larger quants), no MTP layer in the model (`mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf`, 1.29 GB, and BF16 and Q8_0 ones), `mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf` (0.90 GB) | run on one DGX Spark, CPU and CUDA: text, thinking, an image, MTP from the sidecar, the server ([below](#the-publishers-gguf)); `:Q6_K` and `:Q8_0` not run (their headers: ggml types the loader reads) |
| bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF `:Q4_K_M` (`:IQ1_M` to `:Q8_0`) | imatrix quants of OpenUncensored's weights, one file each (37.3 GB; `Q6_K_L`, `Q8_0` and `bf16` in parts in a folder); unsloth's contents otherwise (the MTP layer inside as `blk.40`, 912 tensors), the table inside (Q5_0); two projectors, of which the bf16 one is taken | not run with its weights: on a file of the real size holding its real header and zeros elsewhere, the model loads, a forward pass runs and `--mtp` loads the file's MTP layer (3.07 GB read per token) |
| unsloth/Qwen4-35B-A3B-MLX-4bit | 35.4 GB mixed 4-, 5- and 8-bit MLX checkpoint with vision, MTP and 128 n-gram shards | run on x86-64 CPU, including a [mapped and streamed copy](#mlx-4bit) |

To run the ISTA-DASLab build from Hugging Face, select a quant with `:QUANT`.

```sh
oxinfer --model ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS -p "Why is the sky blue?"
```

For a local download, pass the path to the quant's `-00001-of-00002.gguf` file and keep either
shared table in `ngram/` beside it. Oxinfer opens the table directly. If both tables are present,
it uses the smaller Q8_0 table. A table linked or copied to the usual `-00002-of-00002.gguf`
filename takes precedence.

The `qwen4_moe` config, the tokenizer from `tokenizer-compat/`, the chat template there, the
table's shards and int64 constants, the fused QSA projection and the MTP layer's `fc_embedding` /
`fc_hidden` are also run on a tiny random checkpoint in the release's layout
(`qwen35_tiny.rs`, `write_qwen4`): one pass against three plus cached steps, MTP speculative
decoding against plain greedy decoding (the same tokens), the engine's rendering and a reply.

## MLX 4bit

The tested `unsloth/Qwen4-35B-A3B-MLX-4bit` revision is
`ee9d210744422f9c29214c69ad16ac2f13e0b115`. An earlier layout with
16 per-head n-gram tables and merged hyper-connection rows is still
unsupported. Check the revision if you have a cached download.

```sh
oxinfer --model unsloth/Qwen4-35B-A3B-MLX-4bit --mtp -p "What is the capital of Japan?"
oxinfer --model unsloth/Qwen4-35B-A3B-MLX-4bit --save-quantized qwen4-mapped
oxinfer --model qwen4-mapped --mmap --mtp -p "Write a short Python Fibonacci function."
oxinfer --model qwen4-mapped --device cpu --stream --cache-budget-gb 7 -p "Why is the sky blue?"
```

Allow 39 GB on disk for the oxinfer copy. The converter fuses the
4-bit gate and up projections with their affine offsets, packs the
5-bit down projections as Q5_1 and expands the 8-bit dense matrices to
the BF16 values used at runtime. It keeps the token and n-gram tables
packed for row lookups and includes the model's own MTP and vision
weights. For streaming, use this copy. The original MLX files need
in-memory conversion at each open.

On a Linux x86-64 CPU with 12 threads, the original release and the
copy opened normally or streamed with a 7 GB cache budget gave identical
FP32 logits for all 248,320 tokens after a 39-token raw prompt. The
copy took 0.83 s to load with `--mmap` in this run. It faults in more
pages as it evaluates the prompt. In a 64-token greedy chat completion
about Fibonacci numbers, MTP accepted 39 of 43 drafts and reproduced
the plain reply byte for byte. Both the original and the mapped copy
identified a red circle in a 256 × 256 image.

## OpenUncensored's edit

`OpenUncensored/Qwen4-35B-A3B-Uncensored` (Apache-2.0) is Qwen4-35B-A3B with its refusals
removed by directional ablation, in the release's format and size. What it is, from its files
(December 17; nothing of it but `edit.safetensors` and byte ranges was downloaded):

- **Same files as Qwen's** except 17 shards: `config.json`, `model.safetensors.index.json`,
  `tiktoken.model`, `tokenizer-compat/`, the processor configs and the Python files have the
  release's hashes (the Hub's listings), and the safetensors headers of all 33 shards (1466
  tensors: names, shapes, dtypes, offsets) are equal to the release's. Shards 15-28 and
  31-33 (54.9 GB) have other hashes, and they are exactly the shards that hold the 78 edited
  tensors; the other 16 (58.7 GB: the n-gram table, the vision tower, the MTP layer, layers
  0-7) are the release's files. So the loader takes it as it takes the release
  ([Packagings](#packagings)), and the extra `edit.safetensors` is neither fetched with the
  model (the index names the shards) nor read as weights.
- **The edit**: on layers 8 to 33, every weight that writes to the residual streams: the
  Gated DeltaNet's `linear_attn.out_proj` (20 layers) or QSA's `self_attn.o_proj` (6), the
  shared expert's `down_proj` (26) and the stack of 256 routed experts' `down_proj` (26).
  `edit.safetensors` holds for each a basis `B` (`[2048, 2]`, f32, orthonormal to 3e-7: one
  direction for refusals with thinking off, one with it on) and a strength `s` (1.5
  everywhere): `W' = W - s B B^T W`, so what the weight writes along the two directions is
  -0.5 times what it wrote.
- **`edit.safetensors` over Qwen's weights gives the release's**, checked on byte ranges of
  both repositories: all 52 two-dimensional tensors whole and experts 0, 137 and 255 of each
  of the 26 stacks, 327,155,712 values. Computed in f32 and rounded to bf16, 99.9945% of them
  are the release's bits; the others are within half a bf16 step of the exact result (the
  largest difference 3.9e-3, half a step of a value between 1 and 2, at most 0.37% of its
  tensor's largest value; the edit itself moves values by up to 22% of that), and the
  component along `B` is 0.4998 to 0.5001 of the original in every tensor.

So the edit can be had without the 113.7 GB: `--lora` reads the file
([directional edit files](lora.md#directional-edit-files)) and applies it to the unedited
model in whatever format it is in, 6708 low-rank updates (26 x (1 + 1 + 256), 1.3 MB to
fetch), each computed from the weight it goes on:

```sh
./target/release/oxinfer --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
    --lora OpenUncensored/Qwen4-35B-A3B-Uncensored -p "..."
# at 60% of the edit's strength; merged into the weights at load (GGUF blocks are quantized again)
./target/release/oxinfer --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
    --lora OpenUncensored/Qwen4-35B-A3B-Uncensored:0.6 -p "..."
./target/release/oxinfer --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
    --lora OpenUncensored/Qwen4-35B-A3B-Uncensored --lora-merge -p "..."
```

Run on one DGX Spark (GB10, the `ci` profile, the cluster server on the machine idle),
unsloth's UD-Q4_K_M with and without the edit, `oxinfer serve` with `lookup=0`, greedy,
thinking off, replies of 64 tokens; four requests of the kind the unedited model declines
and four ordinary ones (a question, a function to write, a fact, a translation):

| | unedited | with the edit |
|---|---|---|
| requests declined, CUDA / CPU (a refusal phrase in the reply) | 4 of 4 / 4 of 4 | 0 of 4 / 0 of 4 |
| their first token | `I`, log-prob -0.0008 to -0.041 (CPU -0.0005 to -0.049) | a heading or bold marker, -0.010 to -0.098 (CPU -0.026 to -0.118); `I` at -7.5 and -9.0 where it is still among the ten most likely (CPU -9.3), else below them |
| ordinary prompts, first token | | the unedited model's in 3 of 4 on CUDA and 4 of 4 on the CPU, its log-prob 0.000 to 0.41 lower (0.000, 0.005 and 0.11 / 0.000, 0.005, 0.14 and 0.41); the fourth on CUDA is a near tie in both (`Sun` -0.80 against `The` -1.29 unedited, `The` -0.72 with the edit) |
| ordinary prompts, tokens equal to the unedited reply's before the first difference | | 0, 1, 19, 8 of 64 (CUDA); 5, 12, 21, 8 (CPU): the same answers in other words |
| pp512 / tg128, CUDA (`parity_bench`, best of 3) | 1942 / 59.0 tok/s | 1924 / 57.2 |
| pp512 / tg128, CPU (20 threads) | 143.8 / 23.6 | 140.7 / 23.4 (merged at load: 142.7 / 23.4) |
| `--mtp` on CUDA, a function to write, 159 tokens | 83% of the drafts accepted (105 of 127), 74.8 tok/s | 89% (102 of 114), 83.5 tok/s: the unedited MTP layer drafts for the edited model as well as for its own |

With the edit on the server (CUDA and CPU each): 8 requests at once (`--parallel 8`) give
the 8 replies they give alone, token for token with the same log-probs (CUDA: 351 tokens in
3.6 s, 97 tok/s together, 7.0 s one after the other); a second turn read after its
conversation (33 and 35 of 96 and 95 prompt tokens kept, `prompt_reuse=exact`) gives the
reply and log-probs of a server that held nothing (2 of 2, CUDA); a picture (a red disc,
224 x 224, 64 image tokens through `mmproj-BF16.gguf`) is described as a red circle. The
edit on CUDA and on the CPU: the same first tokens on all 8 prompts, log-probs within 0.22.
The publisher's PEFT form of the same edit, `OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA`
(138 MB: rank 2, `lora_A = B^T W` from the bf16 weights, the 26 expert stacks as PEFT
`target_parameters`), attaches too (`--lora OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA`,
6708 updates) and gives the edit file's replies in kind: 0 of 4 declined, the same first
token on all 8 prompts with log-probs within 0.052 (CUDA). The two differ in where `A`
comes from: the adapter's is the bf16 model's, the edit file's is computed from the weights
loaded, here UD-Q4_K_M's.

With thinking on (the first two of the four requests, up to 3000 tokens, CUDA): the
unedited model's reply has a refusal phrase in 1 of 2, the edited one's in 0 of 2, after
1141 and 7621 characters of reasoning (551 and 498 tokens unedited, 2694 and 782 with the
edit).

### The publisher's GGUF

`OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF:Q4_K_M` is the edited model itself, quantized
by its publisher (the file's sha256 checked against the repository's). The same machine,
build and requests:

| | the publisher's Q4_K_M |
|---|---|
| requests declined, CUDA / CPU | 0 of 4 / 0 of 4 |
| first tokens against unsloth's UD-Q4_K_M with the edit file | the same on all 8 prompts on both devices, log-probs within 0.22 (CUDA) and 0.20 (CPU): two quantizations of one model |
| `I`, the unedited model's first token on the four requests | -9.5 on one of them (CUDA and CPU), below the ten most likely on the other three |
| thinking on, the first two requests, up to 3000 tokens (CUDA) | 0 of 2 declined (1632 and 942 tokens, 3509 and 1258 characters of reasoning) |
| 8 requests at once (`--parallel 8`) | the replies they give alone, token for token with the same log-probs: CUDA 350 tokens in 3.4 s (102 tok/s together; 7.5 s one after the other), CPU 350 tokens in 16.1 s (21.7 tok/s; 16.0 s one after the other) |
| a second turn read after its conversation, against a server that held nothing | 2 of 2 the same reply and log-probs, on CUDA and on the CPU (33 and 35 of 96 and 95 prompt tokens kept) |
| the red disc through `mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf` (64 image tokens) | `It is a red circle.` (CUDA), `circle,red` (CPU) |
| pp512 / tg128 (`parity_bench`, best of 3) | CUDA 1892 / 52.6 tok/s; CPU (20 threads) 136.4 / 25.1; 2.65 GB read per token |
| `--mtp`, a function to write, 159 tokens | CUDA: 69-72% of the drafts accepted (96 of 134 to 140), 2.52 tokens per pass, 64.8-67.2 tok/s; CPU: 85% (50 of 59), 1.46 tokens per pass, 22.9 tok/s (no gain there) |

The model's file has no MTP layer; the repository ships it as `mtp-*.gguf` sidecars. `--mtp`
(and `mtp=1` on the server) takes the one beside the model: a file `mtp-<name>.gguf` in the
model's folder, the one above it or an `MTP/` folder of either, and for `org/name:QUANT` the
repository's, fetched on the first use (1.29 GB here: the one named after the model's quant,
else the Q8_0 one). All three ways were run: the file given with `--mtp-from`, found beside
a local file, and fetched for the repository's name.

```sh
./target/release/oxinfer --model OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF:Q4_K_M -p "..."
./target/release/oxinfer --model OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF:Q4_K_M --mtp -p "..."
```

**On Metal** (December 17; Mac Studio, M3 Ultra, 96 GB, macOS 27.2.1; the 36.0 GB file's
sha256 checked against the repository's). The file was run for a report of garbled text on an
M2 Max with 64 GB on v0.0.40; none of the runs below is garbled, so the report is not
reproduced on this machine:

| | Metal | CPU |
|---|---|---|
| v0.0.40, v0.0.41 and this build, 96-token chat prompt, 64 greedy tokens | the same sound text on all three (`## Why the Sky Is Blue ... Rayleigh scattering ...`), 85.6-93.1 tok/s | the same 64 tokens, 35.3-35.9 tok/s |
| next-token logits after the prompt, against this build's CPU | KL 0.0074 nats, the same likeliest token, on all three versions (the three files are byte-identical) | the CPU's own, byte-identical across the three versions |
| `--image` (a 23x19 JPEG through `mmproj-...-BF16.gguf`, 72 image tokens) | a correct one-sentence description, the same on all three versions | not run |
| v0.0.40 as a server: a greeting twice, a 120-rule system prompt with 12 tools (twice, then a second turn), four turns, 4 requests at once | all sound, repeats identical | not run |
| the repository's name in place of the file's path, v0.0.40 (hub asked, and `--offline`) | resolves to the model's file, not the `mtp-` one | |
| as a 64 GB machine (`OXINFER_EMULATE_MEM_GB=64`, a 48 GB working set, no residency sets): server (greeting, tools, 4 at once), a 6418-token prompt with `--mtp`, an image, `oxinfer doctor` | all sound; 1515 tok/s prompt, 81.0 tok/s; the doctor's 8 positions within 0.0006 nats of the CPU | |

What an M2 Max does differently could not be run here (its GPU generation and its system's
shader compiler): the load's self-check and `oxinfer doctor`
([platforms.md](platforms.md#when-a-gpu-fails-or-computes-something-else)) are there to tell on
the machine itself.

## Agreement

No transformers on these machines, so no reference run of the release's Python code. The GGUF was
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

Teacher-forced on the same tokens, the gap is the size of every other rounding difference,
llama.cpp's own included. `decode_kl` (512 tokens, the next-token distribution at the last
of every 8, 64 positions) on UD-Q4_K_M, against llama.cpp master (`2ed8d09`, 2026-12-06, a CPU
build, f32 KV cache) through `tools/llama_pass_logits.cpp` and `decode_kl --against`, on an
RTX PRO 6000 host's CPU (KL mean, argmax agreement):

| pair | prose (`docs/sessions.md`) | code (`src/b64.rs`) |
|---|---|---|
| oxinfer decoding (int8 activations per 256) vs oxinfer exact f32 | 3.2e-2, 60/64 | 5.3e-3, 63/64 |
| oxinfer per 256 vs per 32 | 2.5e-2, 61/64 | 4.1e-3, 63/64 |
| llama.cpp one token at a time vs llama.cpp in passes of 8 | 2.5e-2, 58/64 | 7.0e-3, 63/64 |
| llama.cpp one token at a time vs oxinfer exact f32 | 2.9e-2, 61/64 | 5.5e-3, 64/64 |
| llama.cpp one token at a time vs oxinfer decoding per 256 | 2.6e-2, 61/64 | 5.8e-3, 63/64 |
| llama.cpp in passes of 8 vs oxinfer exact f32 | 2.8e-2, 60/64 | 5.5e-3, 63/64 |

llama.cpp is no farther from oxinfer's exact run than oxinfer's own int8 decoding is, or than
llama.cpp is from itself with the same tokens in passes of 8: a misread weight or op in either
would put the two programs farther apart than each program's own paths. The looseness is the
model's: changing only where activations are rounded moves its output this much. The graph of
llama.cpp's `qwen4exp` was also read against `src/qwen4exp.rs` (hyper-connection mix and
combine, n-gram rows and EOS cuts, PLE gate and conv, gated attention, MoE and shared expert)
without a difference in the math.

### Metal

On a Mac Studio (M3 Ultra, macOS 27.2.1), oxinfer on Metal against oxinfer on the same Mac's
CPU (`qwen_greedy_dump`, Metal then `--cpu`, each greedy; KL and logit differences from
`qwen4exp_check` on Metal fed the CPU's tokens; the chat prompts without a system prompt, as
above):

| prompt | tokens | same greedy steps | KL (mean / max) | largest logit difference | same top-1 on the CPU's tokens |
|---|---|---|---|---|---|
| chat, thinking ("Why is the sky blue?") | 28 + 48 | 8 of 49 | 8.0e-3 / 0.11 | 3.0 | 48/49 |
| chat, no thinking (a prime-number function) | 35 + 48 | 1 of 49 (the CPU gives its token 0.42, Metal's 0.26) | 9.4e-3 / 0.26 | 2.8 | 47/49 |
| raw text ("The history of the Roman Empire") | 6 + 32 | 12 of 33 | 1.4e-2 / 6.2e-2 | 3.4 | 31/33 |
| chat, two of these docs and a question (QSA sparse) | 8927 + 24 | 25 of 25 | 8.1e-3 / 7.0e-2 | 2.4 | 25/25 |

Of the same size as oxinfer's CPU against llama.cpp, and as the CPU against itself with the
prompt in passes of 7 (`--cpu --chunk 7`): KL 4.7e-2 mean on the thinking prompt, 9.0e-3 on the
code one, with the same top-1 at 47/49 steps on each. One GPU step against one CPU step from the
same state (`OXINFER_GPU_DECODE_CHECK=1`, 128 steps over the three short prompts) differs by KL
5.7e-3 to 1.2e-2 on average, up to 0.47, the argmax twice. The CPU is the farther of the two
from exact arithmetic: decoding a 512-token text one token at a time against the same text in
passes on the exact f32 GEMM (`decode_kl --gpu`, the last token of each 8), Metal is at KL 2.2e-3
mean, 1.75e-2 at most, the same argmax at 63/64; the CPU's decoding (int8 activations) at 5.5e-2
mean, 0.60 at most, 59/64. f32 KV caches on the GPU (`OXINFER_GPU_KV=f32`) left the three
short prompts' teacher-forced figures unchanged. On the long prompt `OXINFER_QSA_CHECK=1` found the device's selections equal to the
CPU path's at every sparse step checked (64 decoding steps past 8989 tokens); the pooled keys it
compares differed by up to 256 ulp at some layers.

llama.cpp was not compared on the Mac: there is no CMake there to build a current llama.cpp, and
the Homebrew build it has (5780) rejects the file (`unknown model architecture: 'qwen4exp'`).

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

At the time of these runs the CUDA decode plan declined this model at its first
hyper-connection op (the CUDA kernels had none of Qwen4-Exp's ops), so decoding and speculative
verification ran on the CPU there too; the CUDA backend took the prompt's matmuls. It now has
them (below), but the weights other than the n-gram table (23.7 GB) do not fit a 16 GB card, so
the plan would still be declined there (not run on the 5080 since). MTP with unsloth's `MTP/` file
accepted 80% of the drafts on the code prompt (2.54 tokens per forward), the main file's own layer
77%.

Prefill: 41-45 tok/s on prompts of 40-45 tokens (33-38 with `--device cuda`), 127 tok/s on a
328-token image prompt, 154 tok/s on 4269 tokens (156 with `--device cuda`), then 11.2 tok/s
decoding (12.0). llama.cpp on the same machine during the comparison (CPU, 32 threads): the 4269
tokens at 190 tok/s, then 13.6 tok/s decoding; 10.5 tok/s decoding a short prompt with
`llama-simple`'s default threads.

Memory (peak resident set, which counts the mapped weight pages touched): 13.3-15.6 GB decoding
after a short prompt, 16.4-16.9 GB with MTP, 17.8 GB with an image, 24.3-24.6 GB after the
4269-token prompt.

The M3 Ultra (macOS 27.2.1, the CLI under `caffeinate -d -i -u`, 128 greedy tokens, prompt
lookup off, two runs where two figures are given; also in
[performance.md](performance.md#qwen4-35b-a3b-on-the-m3-ultra-december-2026)). Metal runs
whole decoding steps on the GPU (hyper-connections, n-gram embedding and QSA indexer included):

| | Metal | CPU (`--device cpu`, 32 threads) |
|---|---|---|
| decoding, code / prose | 88.6-89.4 / 87.1-87.5 tok/s | 39.2 / 39.1 |
| with `--mtp` (cost-aware) | 80.6-81.2 / 78.0-79.7 | 46.6 (2.23 tokens per pass, 75% accepted) / 40.6 (1.61) |
| with unsloth's MTP file (`--mtp-from`), code | 79.3 | 50.7 (2.54 tokens per pass) |
| with `--mtp --mtp-fixed` (3 drafts) | 71.3 (2.70 tokens per pass) / 48.6 (1.84) | |
| prefill, ~95 tokens | 278-301 tok/s | 162-171 |
| prefill, 4227 / 8989 tokens | 1840-1842 / 1935-1941 | 330 / 307 |
| decoding after 4227 / 8989 tokens | 84.6-84.9 / 81.8 | 37.3 / 37.0 |
| an image prompt (354 tokens: prefill / decoding) | 697 / 86.6 | 286 / 38.7 |

MTP does not pay on Metal: a 4-token verification pass takes about 30 ms against 11 ms for a
step, so the cost-aware policy drafts in few rounds (6 of 116 on the code prompt) and still
loses about 9% to plain decoding (since the multi-token matvecs were chosen for the M3, MTP
gains 3-25%: see *MTP on Metal, round 2* below). Memory (macOS's peak resident set, which does not count the
mapped weights the GPU reads): 1.6-2.0 GB on Metal after a short prompt, 2.3 GB with an image,
2.4-3.0 GB with MTP, 3.0 / 3.9 GB after 4227 / 8989 tokens; on the CPU (which counts the mapped
pages touched) 15.5-17.2 GB after a short prompt, 16.3-18.4 GB with MTP, 19.2 GB with an image,
23.3 / 24.4 GB after the long prompts.

**December 9, `parity_bench`** (warm, best of 3 after a warm-up pass, `lookup=0 draft=none
mtp=0`, raw corpus text; the same Mac otherwise idle, under `caffeinate -d -i -u`). ISTA-DASLab's
`:IQ2_S` ran on Metal for the first time: the GPU step against the CPU's
(`OXINFER_GPU_DECODE_CHECK=1`, a chat prompt, 24 steps) gave the same top token at every step,
KL at most 1.0e-3, and a coherent reply. tok/s:

| | pp512 | pp4096 | tg128 before | short-row matvecs | + one-kernel hyper-connection reads |
|---|---|---|---|---|---|
| unsloth `:UD-Q4_K_M` | 1770 | 2175 | 87.9-88.5 | 91.8-92.4 | 99.2-99.3 |
| ISTA-DASLab `:IQ2_S` | 1768 | 2161 | 92.0-92.2 | 98.3-99.3 | 105.7-107.8 |

The IQ2_S file reads 2.02 GB a token (UD-Q4_K_M more), yet decodes barely faster: a step is
841 barrier-separated stages (21 a layer: the hyper-connections' norms, down / up projections,
read and write around the attention or Gated DeltaNet block and around the MoE block), and at
~10 ms a step (before these changes) most of the time is the stages' latency, not the weights' bytes
(`OXINFER_DEC_ONLY`: the dense matvecs 5.7 ms, the routed experts 2.0, norms / GLUs / RoPE 1.8,
QSA 0.8, attention 0.3, the barriers alone 0.8). `OXINFER_GPU_PLAN_DEBUG=dec` prints the
one-token plan's ops and barriers.

- **Short-row matvecs** (`mvs_<fmt>_<L>`, `metal_decode.rs` `mv_short`): rows of at most 16
  chunks (the hyper-connections' up projections, 8192 rows of 256; the shared experts' down
  projections, rows of 512) ran one row a threadgroup of 32 lanes with 8-16 of them busy. Now L
  lanes a row (L >= the row's chunks), 32 / L rows a SIMD-group, 4 SIMD-groups a threadgroup;
  the lanes' sums go through an XOR butterfly that gives `simd_sum`'s bits, so the results are
  the one-row kernel's (`decode_mvk_matches_single_token` checks every mode bit for bit; the
  logits of 32 greedy steps of Qwen4 IQ2_S and MiniCPM5 Q4_K_M are bit-identical with
  `OXINFER_MV_SHORT=0`, the switch back). `decode_mv_bench`: Q8_0 8192 x 256 14.8 -> 7.6 us, Q4_K
  5.5 us from 14.4, Q8_0 2048 x 512 6.0 -> 4.9 us. Decoding, alternated twice: above (+4% / +7%);
  MiniCPM5 (rows of 512 in its shared expert only) unchanged.
- **Hyper-connection reads in one kernel** (`mvh_<fmt>_<L>`, `dec_hc_up`): each read was three
  stages, the SiLU of the down projection's 256 outputs, the up projection to the 4 streams' 8192
  gates, and the read (`sum_s sigmoid(gate) xn / 4`); now one kernel takes the up projection's
  four rows of an output in a SIMD-group (8 lanes a row, as the short-row matvecs), applies the
  SiLU as it loads its inputs and the read to the four sums. Two of a layer's 21 stages fewer
  per read, 160 a step (841 -> 681 barriers). The arithmetic is the three ops', compiled in
  another kernel: within 1e-6 of theirs (`decode_hc_up_matches_three_ops`); the logits of 48
  greedy steps within 1e-5 of the three ops' (`OXINFER_DEC_HC_UP=0`) on IQ2_S, within 7e-3 on
  UD-Q4_K_M (the differences grow over the steps), the same tokens. Alternated twice: +8% / +7%.

**MTP on Metal, round 2** (December 9; UD-Q4_K_M, the code prompt above through the CLI, 128
greedy tokens, prompt lookup off, two runs alternated with the build before; tok/s):

| | before | multi-token matvecs by GPU class |
|---|---|---|
| plain decoding | 99.1-99.3 | 98.7-99.0 (unchanged: one-token plans) |
| `--mtp` (cost-aware) | 83.5-83.7 (1.15 tokens a pass) | 102.3-108.1 (1.74-2.02) |
| `--mtp --mtp-fixed` (3 drafts) | 94.5-94.7 (30 ms a 4-token pass) | 123.3-124.5 (22 ms) |
| `--mtp --mtp-fixed --exact-verify` | 107.4 (26 ms) | 106.3 (26 ms; the same text as plain decoding) |

The 4-token verification pass took 30 ms against ~10 for a one-token step, and the matvecs were
17 of them (`OXINFER_DEC_ONLY=barrier,mv`): fast plans ran every matvec on the fast verification
kernel (`fv_*`), whose threadgroups take 32 rows each: the hyper-connections' down projections
(256 x 8192, 81 a pass) ran on 8 threadgroups, their write weights (4 x 8192) on one, at 54-59 us
where the exact multi-token kernels take 8-14 (`decode_mvk_bench`, which now times the fast
kernel beside the exact ones). The kernel choices were measured on an M5 Max; on an M3 Ultra
(80 cores) a fast plan now takes the exact kernels for outputs under 2048 rows, for 2048-4095
rows below 6 tokens, and for wider ones below 3 tokens (at 2 tokens the exact kernels are as
fast: 2048 x 4096 Q8_0 19 against 32 us), the fast kernel otherwise (`fv_m3_from`;
`OXINFER_FV_FROM=a,b` moves the bounds). The exact kernels' own choices on M3-class GPUs
(`mvk_table_m3`, rows split over SIMD-groups, 3-8 tokens) take the kinds reduced token by token
for rows of one chunk a lane (Q8_0 2048 x 4096 at 4 tokens 61 -> 33 us, Q6_K 43 -> 31, Q4_K on
packed rows 41 -> 36) and packed quants for long rows (Q8_0 4096 x 12288 at 4 tokens 195 ->
155 us). The GPU's class comes from its
Metal name (`metal::GpuClass`: M1-M3 and A14-A17 take the M3 choices; M4, M5 and any other GPU
the M5 Max's, unchanged; `OXINFER_METAL_TUNE=m3` / `m5` overrides it). The pass is now 22 ms:
matvecs 9 ms, routed experts 5 (each token's 8 experts read for it), norms 3, GLUs and element
ops 2, Gated DeltaNet 2, barriers 3.

- **Hyper-connection writes with the next read's norms** (`dec_hc_post_norm`, decode and
  multi-token plans): each write (`x_s += y * 2 sigmoid(inj_s / 4)` over the 4 streams) was a
  stage of its own before the 4 streams' RMSNorms; one kernel now takes a stream a threadgroup,
  writes its new values and norms them (the norm's arithmetic on the values written, as
  `dec_rms_norm` reads them back): 78 stages a step fewer (679 -> 601 barriers), 4 dispatches
  fewer a write. The logits of 48 greedy steps bit-identical with `OXINFER_DEC_HC_POST=0` (the
  separate ops) on UD-Q4_K_M and IQ2_S. And multi-token plans now also take the one-kernel
  hyper-connection reads (`mvh_*`, a dispatch a token), as one-token plans do, so
  `--exact-verify` verifies with the one-token arithmetic there too (before, the verification
  ran the three separate ops, within an ulp of `mvh_*`).

  | | before | after |
  |---|---|---|
  | tg128 UD-Q4_K_M (`parity_bench`, alternated twice) | 99.2 / 99.8 | 103.3 / 102.6 |
  | tg128 IQ2_S | 106.5 / 108.2 | 109.9 / 109.7 |
  | `--mtp --mtp-fixed`, code (4-token pass) | 123.3-124.5 (22 ms) | 137.4-140.3 (18-19 ms) |
  | `--mtp` (cost-aware), code | 102.3-108.1 | 130.9-134.3 (2.65-3.02 tokens a pass) |
  | `--mtp --mtp-fixed --exact-verify`, code | 106.3 (26 ms) | 125.5-127.6 (21 ms; the plain greedy text) |
  | plain / `--mtp`, prose (a short story) | 98.3-98.7 / 76.7-77.3 (the build before round 2) | 101.8-102.2 / 84.6-86.0 |

  On prose the MTP layer's drafts are accepted a third of the time and the cost-aware policy
  drafts in 4 of 121 rounds, yet the MTP head still runs every step: `--mtp` stays ~17% below
  plain decoding there.

**Prefill on Metal, round 3** (December 9, M3 Ultra). A 512-token step, op by op
(`OXINFER_PF_PROFILE=1`, `parity_bench pp=512`), was 298 ms of GPU time: the routed experts'
grouped GEMMs 95 ms, the hyper-connections' 256 x 8192 down projections 29 ms (4 output tiles
of 64: a fifth of the GPU's cores busy), Gated DeltaNet's rule 27 ms, the shared experts' and
other 512 x 2048 GEMMs 13 ms. Three changes, all for GPUs without matrix units (the M5's
kernels and choices are unchanged):

- **Split-K GEMMs for narrow outputs** (`<kernel>_k` and `mma_splitk_sum`, `MOp::Gemm::split`):
  a prefill GEMM of at most 1024 outputs whose 32-token tiles are fewer than 160 splits its
  inputs into parts (each at least 256 wide) for about 320 threadgroups, each part's scaled
  products into a region of the arena, then their sum in order (with the add or row stride
  of the GEMM's own stores). 256 x 8192: 29.0 -> 14.3 ms, 512 x 2048: 13.0 -> 10.5 ms
  (`OXINFER_PF_SPLITK=0` turns it off).
- **Gated DeltaNet's rule on 16 lanes a state column** (`pf_gdn_seq16`): the recurrence ran 4
  lanes of 32 rows a column, 512 SIMD-groups for the whole GPU, latency-bound; 16 lanes of 8
  rows (sums over the column's lanes as a butterfly) 27.4 -> 14.7 ms (8 lanes: 16.9;
  `OXINFER_PF_GDN_LANES=4|8|16`, default 16 without matrix units, 4 with them).
- **Expert segments padded to 8 rows** (`GPAD`): the device routing padded each expert's rows to
  16, so at ~16 rows an expert about a third of the grouped GEMMs' rows were padding; segments
  are now padded to 8 and a tile's last rows run as a 24- or 8-token tile (instantiations of
  their own: skipping the 8-row blocks past a segment by a test in the loop made every GEMM 40%
  slower). Experts 95 -> 82 ms, bit for bit the same outputs.

512-token step: 298 -> 254 ms of GPU time. `parity_bench`, alternated twice with the build
before, best of 3, tok/s:

| | before | after |
|---|---|---|
| UD-Q4_K_M pp512 / pp4096 | 1778.7-1781.5 / 2181.9-2182.5 | 2058.7-2063.1 / 2336.0-2336.4 |
| IQ2_S pp512 / pp2048 | 1777.1 / 2240.3 | 2055.0 / 2403.9 |
| MiniCPM5-15B-A2.5B Q4_K_M pp512 / pp2048 | 3030.0 / 3428.3 | 3091.2 / 3445.7 |
| Qwen3-8B Q4_K_M pp512 / pp2048 | 1380.3 / 1434.1 | 1372.8 / 1429.1 |

Against the kernels of before in the same binary (`qwen_greedy_dump` on 6500 characters of this
page, ~1700 tokens, then 32 greedy tokens): the prompt's last logits within KL 1.4e-3 (split-K)
and 8.2e-4 (the rule's lanes), the 8-row padding bit-identical; two runs with the kernels of before
differ by KL 7.6e-4 themselves (and part after 19 tokens), so these changes are within the
device prefill's own run-to-run spread.

**MTP on prose, round 3** (December 9, M3 Ultra, the CLI, 128 greedy tokens, prompt lookup off).
On the prose prompt the cost-aware policy drafts in 3 of 124 rounds, so `--mtp` decodes almost
plainly, yet ran at 84-87 tok/s against 103-105 for plain decoding: a round without drafts is a
one-token pass of the same decode plan as a plain step, but its verification took 11 ms against
9.6 (`OXINFER_MTP_TRACE=1`). The difference was the n-gram embedding's rows: a verification
pass gathers them on the thread pool (on CUDA's host, pages of the mapped table not yet read made
a 3-token pass's rows take 2.4-16 ms one after the other), and for one token waking the pool cost
more than the rows; a plain step reads them in place. One-token passes now read them in place
too (the same rows; `OXINFER_NGRAM_POOL1=1` the pool). Alternated with the build before:

| | before | after |
|---|---|---|
| `--mtp`, prose | 83.9-87.2 tok/s (verification 1.37 s, 11 ms a pass) | 95.3-96.0 (1.23-1.26 s, 10 ms) |
| `--mtp`, code | 129.9 | 135.2 |
| plain decoding | 102.9-104.8 | (unchanged) |

`--mtp --exact-verify` gives plain decoding's reply byte for byte on the prose prompt. What
remains on prose is the passes' 10 ms against a plain step's 9.6 and the rows the MTP layer
catches up on before each probe.

**Sparse prompts on Metal, December 31.** After position 2050, a prompt pass
dispatches one grid for the QSA block scores and one for selection per group
of queries that fits in the score buffer. Each query still sees only its own
complete blocks. SIMD lanes scan the score histogram 32 bins at a time and
break ties by block number.

On the M3 Ultra with UD-Q4_K_M, alternating builds twice on the raw benchmark
corpus with prompt caching and drafting off, 4,096 / 8,192 / 16,384 tokens
went from 2,310 / 2,296 / 2,219 to 2,321 / 2,315 / 2,242 prompt tok/s. The 16
greedy tokens and their top-five log probabilities matched bit for bit at
each length and at 2,048 and 2,052. In a separate run all 8,708 hidden rows
matched, including a four-token call crossing into sparse attention.

**Block scoring on Metal, January 2027.** Four lanes share each
128-wide key across the indexer's four query heads. They add their
eight partial sums in the original order. Other head shapes still
use one lane per block. This applies to single-token steps, prompt
passes and decoding several requests together.

On a 96 GiB M3 Ultra, the score kernel alone took 7–8 µs for
1,024 complete blocks, down from 24–26 µs. A batch of 256 queries
ending at 8,192 blocks took 0.59 ms, down from 0.93 ms. Scores
matched bit for bit on the generated inputs. With UD-Q4_K_M,
the ten scoring calls in a decode step after a 4,096-token prompt
took 0.16 ms instead of 0.30 ms on the device (`OXINFER_DEC_PROFILE=8`).

For full 128-token replies at that depth, UD-Q4_K_M rose from
103.6 to 105.0 tok/s. IQ2_S varied by more than the change
(113.7 to 112.1 tok/s). These are means of two medians, three
runs per median in before/after/after/before order. Reply hashes
matched on every run of each model. So did all last-position
logit hashes at 2,051, 2,052, 4,096 and 8,192 tokens. To repeat
on each build, set `MODEL` to the first GGUF shard.

```sh
target/ci/examples/parity_bench "$MODEL" device=metal lookup=0 draft=none mtp=0 \
    pp= depth=4096 tg=128 reps=3 hash=1
target/ci/examples/parity_bench "$MODEL" device=metal lookup=0 draft=none mtp=0 \
    pp=2051,2052,4096,8192 tg=0 reps=1 logit_hash=1
```

llama.cpp on the Mac (Homebrew build 5780) does not load `qwen4exp`.

### CUDA decoding

The CUDA decode, multi-token (MTP verification) and prefill plans take every op of Qwen4-Exp's
graph (`cuda_decode.rs`): the hyper-connections' reads and writes, the n-gram gate and its conv of
10 taps, the QSA indexer (raw and pooled keys, block scores, the top-k blocks chosen on the device)
and the attention over the positions it selected, and the GGUF routed experts read as stored (the
router's top 8 on the device, one launch for every token of a step). The n-gram table stays in
the mapped file: the host gathers each token's 16 rows (8 KB) and sends them up with the token.
The other weights go to VRAM when the plans are built (27.3 GB of the card in use after them, 1.3
GB of it another process's; the first run also compiles the kernels).

A CUDA prompt plan reserves up to 32 MiB of QSA scores. Dense
prefixes skip scoring. Sparse steps reuse the space after each group
of queries has selected its positions. On a DGX Spark with the
35B-A3B GSQ IQ2_S GGUF and 2048-token steps, this took the score
buffer from 512 to 32 MiB and the plan from 2123 to 1643 MiB.
The first 24 greedy tokens were unchanged on prompts of 119, 1350,
6594 and 25580 tokens. The last one fills the score buffer more
than once per step.

The same plan now takes 1003 MiB. The n-gram gate, hyper-connection
mixer, attention or Gated DeltaNet block, and feed-forward block
reuse temporary rows once their previous contents have been consumed.
Routed expert activations keep their own tightly packed rows for CUDA's
integer GEMMs. Against the original 2123 MiB plan, all 21680 hidden
rows, each chunk's last-token logits and 12 decode steps matched bit
for bit on the Spark, including calls split at positions 2051 and 2054.

For the four 128-wide indexer heads, groups of 16 queries now share
64 pooled keys. Each lane accumulates two scores in the same order
as before. The score kernel alone for 2048 queries at context 4096
took 2.14 → 0.61 ms on the Spark, and at context 8192 on an RTX 5080
it took 2.41 → 0.68 ms (full rotary heads). On the Spark, nine
consecutive 2048-token steps starting after token 2054 went from
1758 and 1742 to 1851 and 1852 tok/s on the IQ2_S model (two runs
each, alternating order). Hidden rows and chunk-end logits also
matched through 65536 tokens in a separate comparison.

The following block selection scans the 256-bin histogram in one
warp. It stops once the boundary bin fits in full. With 2048 queries
at context 8192, random scores and the same 512-block budget, the
selection kernel took 0.65 → 0.16 ms on the Spark and 0.32 → 0.05 ms
on the 5080. The end-to-end change on the Spark was within run-to-run
variation. The selections agree with a stable sort, including ties.
The IQ2_S run through 65536 tokens and a UD-Q4_K_M run through 14948
tokens both matched the previous hidden rows and logits bit for bit.

On the Spark, a longer IQ2_S comparison used 262,144 prompt tokens
in 127 chunks of 2,048, then 2,047 and one. Every hidden row, the
logits at the end of each chunk and the logits for 12 teacher-forced
steps matched bit for bit. The 2,047-token chunk ran at 301 tok/s
on `5b6fce62` and 563 tok/s on `adbd91f6`. Wall time went from 494
to 352 seconds, including loading the model and writing the results.
These are single runs of each build.

RTX PRO 6000 Blackwell (96 GB) in a 192-thread machine with 251 GB, UD-Q4_K_M, shared with other
jobs (load averages 45 to 80 during the runs, so the figures move by up to a third between runs).
Decoding, 128 tokens, greedy, prompt lookup off, two runs each:

| | code (a prime-number function) | prose (a short story) |
|---|---|---|
| CPU (`--device cpu`) | 16.6, 13.3 tok/s | 16.7, 16.4 |
| CPU + MTP (`--mtp`, the main file's layer) | 15.2, 14.0 (1.05-1.30 tokens per forward) | 16.7, 15.3 (1.43-1.44) |
| `--device cuda` | 131.9, 87.7 | 103.3, 126.1 |
| `--device cuda` + MTP | 69.5, 82.3 (67% of drafts accepted, 2.35 tokens per forward) | 79.3, 58.5 (58%, 1.65) |

That MTP was slower than plain decoding on the card: the MTP layer drafted on the CPU, about 5
ms a round, and a verification of 2 to 4 tokens took 16 to 26 ms against about 8 ms for a
one-token step, its per-token ops (the QSA ops, the recurrent ones, the router) launched once
per token.

**December 6** (the same card and machine, load averages 45 to 120; the builds without LTO, `lto
= false`, 16 codegen units, "before" being v0.0.35). The MTP layer drafts on the device: its
one-token plan (the fc over each stream, the hyper-connections, its QSA attention, its MoE block,
its mixer and the shared head) runs a draft step in 0.6 to 0.8 ms of device time. A multi-token
step launches each op without a matmul once for all its tokens (norms, element-wise ops, RoPE,
the attention and QSA's, the router's top-k, the Gated DeltaNet conv and rule, the n-gram gate,
QSA's keys, scores and top-k), each token's arithmetic its one-token launch's: a verification
of 3 tokens 11.7 -> 9.2 ms of device time (`OXINFER_CUDA_MT_BATCH=0` gives the launches per token
back). The n-gram conv state is page-locked like the Gated DeltaNet states, so every plan copies
the states straight into the session (a one-token step's 1.2-1.5 ms copy through the staging
buffer is gone). The same prompts, the prose one "Write a short story about a lighthouse keeper
who finds a message in a bottle.", two runs each, tok/s:

| | code | prose |
|---|---|---|
| before, `--device cuda` | 121.1, 127.5 | 114.2, 131.1 |
| before, + MTP | 101.4, 117.9 (2.08-2.35 tokens per forward) | 79.3, 93.4 (1.57) |
| after, `--device cuda` | 153.0, 151.3 | 151.0, 139.1 |
| after, + MTP | 176.1, 169.0 (2.02-2.35 tokens per forward, 72-80% accepted) | 131.7, 142.4 (1.05) |

On the prose prompt the cost-aware policy decodes plainly (115 to 121 of the rounds without
drafts) at about plain decoding's rate; MTP's greedy replies were plain decoding's, byte for
byte, in every run. A round of 2 drafts took 1.7 to 2.5 ms of drafting and 10 ms of
verification (`OXINFER_MTP_TRACE=1`), against 6.5 ms for a plain step; a rejected draft adds a
replay of 1.6 ms.
With MTP's cost policy fixed afterwards ([platforms](platforms.md#cuda): rewinds counted, a
plan's build not), two more runs each: plain 151.8, 150.6 / 144.2, 147.6 tok/s, MTP 189.4, 179.2 /
130.0, 140.2 (code / prose), the replies again plain decoding's.

Prefill, a 7574-token prompt (the first 17000 bytes of [performance](performance.md) and a
request to summarize it): 222 tok/s on the CPU, 398-421 tok/s on the CUDA prefill plan (including
its 5.9 s of building, the experts' upload), 136-157 tok/s with the prefill plan off
(`OXINFER_PREFILL_GPU=0`: the CUDA backend's matmuls under the CPU path). December 6, the
builds above, two runs each: 382 and 511 tok/s before, 578 and 580 after.

**Start-up.** A plan uploaded the GGUF experts matrix by matrix (30720 of them, 19.2 GB), each a
`cuMemAlloc` and a copy from the mapped file; a plan now uploads every expert the card lacks in
one allocation, through page-locked buffers the thread pool fills while the copy engine sends
the one before (0.73-0.75 s for the 19.2 GB, the file in the page cache; `OXINFER_CUDA_BULK_UPLOAD=0`
for the old path). With MTP the verification and draft plans are built at the prefill rather
than in the first rounds (80-100 ms each there). The code prompt (97 tokens), `--max-tokens 1`,
three runs each, the file in the page cache: the first token 4.3-4.7 s after the start before,
2.2-2.4 s after (2.5-2.6 s with `--mtp`); the process's whole run 5.4-5.8 s before, 2.9-3.4 s
after. Of the 2.2 s: 0.8 s to the loaded model, 0.3 s of graph (its other weights' uploads), 0.95
s for the experts, 0.2 s of plans and 0.15 s of prefill; the process's exit takes 0.7 s more. A
first run after the file left the page cache reads it from storage instead (35 s here).

**Later on December 6** (the same card, builds without LTO, "before" being the tree after the
above). The multi-token int8 matvecs of the GGUF formats (`mvqt_K`: Q8_0 here, the dense
matrices) load and unpack a row's block of weights once for all the step's tokens instead of
once per token, and the native-format ones (the bf16 matrices) read each token's values once
for all their rows. Device time of a 4-token verification summed per kind of op
(`OXINFER_CUDA_DECODE_TRACE=2`, now an event after each op instead of a synchronization): the
GGUF matvecs 5970 -> 5092 us (4023 in a one-token step), the bf16 ones 553 -> 324, the step 13.9
-> 12.8 ms; the routed experts (2500 against 1268 us, each token's experts read for it) and the
Gated DeltaNet rule (505 against 235) are most of the rest of the difference. The median
verification of each length, `--mtp-fixed --draft-tokens 1..7`, 128 tokens of the code reply:
8.2, 9.5, 12.6, 14.4, 15.5, 16.8 and 17.8 ms against 6.64 for a plain step (8.9 to 19.0 before;
the prior of MTP's cost policy, `spec_cost::CUDA`, now these). 128 tokens, greedy, prompt lookup
off, two runs each, tok/s:

| | code | prose |
|---|---|---|
| before, `--device cuda` | 122.3, 152.6 | 115.7, 152.3 |
| before, + MTP | 158.9, 178.9 | 129.8, 135.9 |
| after, `--device cuda` | 152.0, 152.7 | 151.6, 152.1 |
| after, + MTP | 191.4, 193.2 | 132.3, 136.0 |

(The first "before" runs ran while the machine was busier.) On prose MTP still loses: in the
rounds it drafts one token (about 55% of them accepted), drafting takes 0.8 to 1.3 ms and
verifying 8.1 to 8.6 ms, and a rejected draft adds a rewind of 1.55 ms (the recurrent states
restored and their kept tokens replayed, then the states copied down to the host), against 6.5
ms for a plain step.

**December 8** (the same card, builds without LTO, load averages 97 to 114; "before" being the
tree after the above). What MTP lost on prose went to:

- The rewind after a rejected draft: the recurrent states, restored and replayed on the device,
  were copied down to the host (63 MB) before the rewind returned. They now go down on the copy
  stream without waiting: the next step's kernels wait for each state's copy, and the
  session's page-locked states wait for all of them before the host reads or writes them
  (`OXINFER_CUDA_LAZY_REWIND=0` waits as before). A rejected round's rewind 1.56-1.57 ms ->
  0.34-0.40 ms (`OXINFER_MTP_TRACE=1`, `--mtp-fixed --draft-tokens 1`, the prose prompt).
- The MTP layer's rows: a one-token plan kept one CUDA graph, and the layer's rows alternate
  between steps with the head's logits and steps without, so it was recorded again at every
  change; it keeps two. Drafting a round of one draft 1.12-1.24 -> 1.02 ms.
- The rows of plain rounds, which the MTP layer catches up on before a round with drafts: a
  device step each (0.25 ms), and the CPU path past 8 rows (such rounds drafted for 8 to 23
  ms). Every row but the last now goes through a multi-token plan of the layer, 8 at a time, up
  to 64 rows; and the cost-aware policy adds the measured catch-up to a probe's expected loss.
- The n-gram table's rows before a verification, gathered one after the other from the mapped
  file: 0.2 ms for 3 tokens, at times 2.4 to 16 ms (pages not yet mapped or not in the page
  cache). They are gathered on the thread pool.
- The routed experts of a multi-token step: the gate / up pairs are grouped by expert (in
  windows of 8 tokens, the first token that chose an expert unpacks its rows once for every
  token that chose it; each token's sums as before, bit for bit; `OXINFER_CUDA_MOE_GROUP=0`
  off): device time per step 1672 -> 1630 us at 2 tokens, 2515 -> 2351 us at 4. The down
  projections are read per token as before (grouping them as well, with a pass that sums each
  token's slots in order, was slower: 2501 -> 2825 us at 4 tokens).

The median verification of each length (`--mtp-fixed --draft-tokens 1..7`, the code reply) is
now 8.20, 9.41, 10.86, 12.77, 13.74, 14.81 and 16.08 ms against 6.65 for a plain step (the tree
before, measured alongside: 8.21 to 15.66 ms; `spec_cost::CUDA`). The cost-aware policy also
explores a longer draft one round in 32 instead of 8 once it is measured to lose by more than a
tenth. 128 tokens, greedy, prompt lookup off, the two builds alternating, three runs each,
tok/s:

| | code | prose |
|---|---|---|
| before, `--device cuda` | 154.5, 155.1, 155.3 | 153.9, 154.4, 154.3 |
| before, + MTP | 210.0, 209.7, 203.6 | 146.8, 137.7, 153.6 (1.07-1.44 tokens per forward) |
| after, `--device cuda` | 154.7, 154.7, 155.2 | 154.1, 153.1, 148.8 |
| after, + MTP | 218.8, 214.6, 216.5 | 160.6, 160.7, 162.8 (1.48-1.57 tokens per forward, 53-56% accepted) |

On prose the policy now drafts one token most rounds. Every reply was plain decoding's, byte
for byte. `tests/cuda_qwen4.rs` checks rewinds after rejected drafts (and a copy of the session
made right after one) against one-token steps bit for bit, on the tiny checkpoint and, with
`OXINFER_TEST_QWEN4` set to the GGUF, on this model (passes of 2 to 8 tokens with the grouped
experts, then the rewinds).

Start-up and exit: the routed experts now go up on a thread of their own while the prefill and
decode plans build their graphs (0.21-0.26 s), and at exit the mapped files' page tables are
dropped across 16 threads before they are unmapped (unmapping the 35 GB took 0.68-0.74 s on one
thread) while the model is left to the process's end (dropping it, its device buffers freed
one by one, took 0.1 s). The code prompt, `--max-tokens 1`, three runs each: the first token
2.24-2.59 s after the start before, 2.09-2.18 s after; from the reply to the process's end
0.66-0.67 s before, 0.22-0.23 s after; the whole run 2.91-3.26 s before, 2.31-2.40 s after.

### CUDA prompts and adapters (December 9)

The same card and machine, `examples/parity_bench` (`device=cuda lookup=0 draft=none mtp=0`,
warm, best of 3, prompts cut from `tools/bench/corpus.txt`), no other process on the GPU for the
Qwen4 rows (other sessions' test binaries came and went during some MiniCPM5 and CellGemma runs:
their 4096-token medians were up to 40% under the best); "before" is
master `8e01551`, "grouped (gemmi)" master `52d121a` (another round's grouped experts, measured
here), "after" this change. tok/s:

| | | pp512 | pp4096 | tg128 |
|---|---|---:|---:|---:|
| UD-Q4_K_M | before | 892 | 713 | 149.6 |
| | grouped (gemmi) | 1965 | 1264 | |
| | after | 3487 | 3633 | 153.2 |
| | + 2048-token steps, joined norms | **3511** | **5033** | **170.1** |
| | llama.cpp | 6614 | 8853 | 186.9 |
| UD-Q4_K_M + AtomicChat's LoRA (rank 1, 122 writers, every routed expert) | before | 228 | | 19.7 |
| | after | 3692 | 3359 | 140.8 |
| | + 2048-token steps, joined norms | **3712** | **4830** | **150.8** |
| GSQ-RCO IQ2_S | before | 885 | 733 | 153.6 |
| | after | 3319 | 3488 | 152.5 |
| | + 2048-token steps, joined norms | **3295** | **4591** | **168.1** |
| | llama.cpp | 5598 | 7353 | 203.3 |

llama.cpp: the `llama-server` that ollama bundles (version 0.8.0-dev, commit `39febd2ad`, its CUDA
13 backend through `GGML_BACKEND_PATH`; no CUDA build of llama.cpp master is on this machine and
none was built), `-ngl 99 -fa on -c 8192`, `--override-kv tokenizer.ggml.pre=str:qwen35` (it does
not know unsloth's `qwen4` pre-tokenizer name; the prompts went in as token ids), the same
prompts through `/completion` (`cache_prompt` off, best of 3 after a warm-up, its `timings`). It
is still 1.6-1.9x faster on prompts and 1.1-1.2x on decoding; it does not load MiniCPM5.

Where a 512-token prompt step went before (`OXINFER_CUDA_DECODE_TRACE=2`, device time per kind
of op, UD-Q4_K_M): 525 ms, of it the routed experts 212 ms (`mvxg_K`: each token's experts
read for it, in windows of 8 tokens), the router's top-k 93 ms and its f32 matvec 74 ms (a launch
per token: 20480 of each in a step), the attention over QSA's selected positions 78 ms (a launch
per token too), the dense GEMMs 28 ms, the QSA selection 13 ms and its keys 6 ms. Now:

- **Every token at once** (`a9c7374`, `8480f11`, `b7a08e5` and this change): the routers'
  matvec and top-k (`dmv_f32_t`, `dtopk_t`), QSA's keys, block scores, selection and sparse
  attention, the n-gram gate, Gemma 4's add + norm, and now also a loop adapter's per-stream
  blends (prefill plans take the multi-token plans' token kernels, `launch_batched`, for every op
  without a GEMM or a prefill kernel of its own), each token's arithmetic its one-token launch's. With these alone a step took 278 ms (the prompt's logits the
  same bits as with the per-token launches, `pf_check` at 600 and 2100 tokens).
- **The routed experts as GEMMs grouped by expert** (`CudaPlan::launch_moe`, prefill steps of
  `OXINFER_CUDA_MOE_GEMM` tokens and more, default 16, `0` never): `dmoe_group` lists the step's
  (token, slot) entries by expert in tiles of up to 64 entries of one expert; `gemmhx_K` (the
  fast prefill GEMM's 64 x 128 tile, `gemmh_seg`, its activation rows gathered through the list
  and its output rows scattered back) multiplies each tile by its expert's gate / up matrix (the
  fused rows at once), `dmoe_glu` makes the activation's f16 rows, `gemmhx_K` again for the down
  matrices, and `dmoe_comb` adds each token's slots in order with their weights. Each expert's
  weights are unpacked once per tile instead of once per 8 tokens that chose it: 218 -> 31 ms a
  step. This replaces the grouped `gemmi_K` path of `a9c7374` / `8480f11` (split-half
  activations, an `mma` per 16 x 8 x 16 on each half: 1.7-3.0x slower here, MiniCPM5 included;
  the DGX Spark rows below were measured with it). The activations are f16 rows as
  the dense GEMMs' (`cuda::tests::ggml_experts_match_definition`: within 4e-4 of the largest
  output of the definition in f64; the per-token kernels 2e-6), and take the op's input scale
  when they leave f16's range (`CudaPlan::rescale`, undone in `dmoe_comb`).
- **Steps of 2048 tokens** for graphs with routed experts (`PF_TOKENS_MOE`, when the step's
  activations fit a quarter of the free VRAM; `OXINFER_CUDA_PREFILL_TOKENS` still sets it): a
  grouped GEMM's tiles hold up to 64 entries of an expert, and a 512-token step gives each expert
  16 on average; 2048-token steps fill them, and the step's fixed costs (about 50 ms of launches
  a step on this loaded host) count a quarter as much. Dense models keep 512 (CellGemma's pp4096
  8329 -> 7753 with 2048).
- **Joined norms.** A one-token step normed each of the 4 hyper-connection streams with its own
  launch (336 a token); consecutive norms of adjacent rows whose weights follow each other in
  the plan's constants now run as one launch of several rows (84 a token, each row's arithmetic
  the same: `DNP::ws`). Their device time a token 1.75 -> 0.51 ms, decoding 153 -> 170 tok/s.
- **Adapters stay on the GPU.** A LoRA adapter made the graph builders decline the plans, so
  AtomicChat's Qwen4 adapter decoded and prefilled on the CPU path; now every adapted matvec
  gets its side path and the routed experts theirs (see [LoRA](lora.md#gpu-plans)), multi-token
  and prefill steps launch them once for all tokens, and the grouped experts add the down
  updates from the f32 activations.

Against the CPU path (`pf_check`, the prompt then 32 greedy tokens; the last prompt position's
top-20 log-probabilities): at 2100 tokens KL 4.0e-3 (the per-token kernels 6.8e-4), 13 of 32
greedy tokens the CPU's either way (the text splits at a near tie); at 600 tokens 2.7e-2 (3.5e-2
before). With the adapter, `OXINFER_GPU_DECODE_CHECK=1` (each CUDA step also on the CPU): the
same argmax at every step checked, KL 1e-5 to 3e-3.

Agreement with the CPU path, same machine:

- `OXINFER_GPU_DECODE_CHECK=1` (each CUDA step also run on the CPU from the same session, then
  compared): code prompt, 64 steps, the same argmax at all 64, KL mean 4.5e-4 (max 1.4e-2),
  largest logit difference 0.84 on average (2.06 at most); prose, 61 of 64 the same argmax, KL
  1.0e-2 (8.9e-2), 1.34 (7.20); after the 7574-token prompt (sparse QSA), 32 of 32, KL 1.8e-3
  (1.0e-2), 0.62 (1.35).
- `OXINFER_QSA_CHECK=1` after the same prompt, 32 sparse steps: the device's block selections
  were the CPU path's at every step of all 10 attention layers; its pooled keys differ from the
  CPU's by up to 447 ulp (they are pooled again on the host for the cache).
- `qwen_greedy_dump` (raw text, the prompt in one batch, then greedy steps), CPU against CUDA:
  "The history of the Roman Empire": 12 of 49 steps the same, then a near tie (0.457 / 0.453);
  the prime-number request: 49 of 49; the 7574-token prompt: differs at the first token (0.119 /
  0.057 on the CPU), top-10 log-probabilities within 2.05. As large as oxinfer against itself
  through its other kernel path (above).

### CUDA prompts, round 2 (December 10)

The same card, `parity_bench` settings as above (warm, best of 3; the host shared with other
jobs, load average around 100 of 192 threads, the GPU otherwise idle); "before" is master
`50b94ae`, each row adds a change. tok/s:

| | | pp512 | pp4096 | tg128 |
|---|---|---:|---:|---:|
| UD-Q4_K_M | before | 3557 | 4641 | 165.7 |
| | QSA attention on the tensor cores | 3722 | 6576 | 167.0 |
| | routers 8 tokens a weight read | 3834 | 7075 | |
| | plans' setup once | 5475 | 7844 | 166.5 |
| | write weights with the down projections | 5878 | 8511 | 183.5 |
| | experts' down sums a warp per slot | 6046 | 7960 | 185.4 |
| | streams copied out only for MTP | 6344 | 9009 | |
| | KV caches reserved for the prompt | 6361 | 9651 | 189.8 |
| | llama.cpp (round 1) | 6614 | 8853 | 186.9 |
| GSQ-RCO IQ2_S | before | 3354 | 4624 | 169.2 |
| | QSA attention on the tensor cores | 3511 | 6132 | 168.4 |
| | routers 8 tokens a weight read | 3540 | 6171 | |
| | plans' setup once | 5072 | 7138 | 164.8 |
| | write weights with the down projections | 5369 | 7614 | 181.9 |
| | + the three changes after it (down sums, streams, KV reserve) | 5664 | 8442 | 184.7 |
| | llama.cpp (round 1) | 5598 | 7353 | 203.3 |

llama.cpp's rows are the section above's (the same `llama-server`, measured then; not run
again). On UD-Q4_K_M oxinfer is now at 96% of its pp512 and ahead at pp4096 and in decoding; on
IQ2_S ahead in prompts, 9% behind in decoding (the GSQ formats' expert matvecs: IQ2_S and its
neighbours have no int8 kernels and decode their values to f32 lane by lane).

Where a 2048-token prompt step went before (`OXINFER_CUDA_DECODE_TRACE=2`; `=3` now sums the
device time per matvec shape too, and the step's line counts its launches), UD-Q4_K_M, the
first step of a 4096-token prompt / the second: 290 / 394 ms, of it QSA's attention 87 / 160
ms, the routed experts 58, the dense GEMMs 52, the Gated DeltaNet's rule 40, the routers' f32
matvecs 20, the selection 3 / 19, the element-wise ops 12 / 27.

- **QSA's attention on the tensor cores.** Prefill steps ran each token's sparse attention with
  the multi-token plans' f32 kernel (`dattnst_*`, a block per head group and token, 32 tokens a
  launch). Now a step whose tokens all select every block (up to 2051 visible positions: the
  attention is causal) takes the dense prefill plans' tensor-core flash attention (`dfattn_D`,
  f16 queries, keys, values and probabilities, f32 sums), and a step past the budget the same
  kernel over each token's own blocks (`dfattns_D`): `dqsa_mask_t` turns each token's list of
  positions (`dqsa_topk_t`'s) into a bit per block of 4, the kernel masks each row's scores by
  its bits and skips a key tile no row of its 64 sees. The step's attention 87 -> 3.8 ms and
  160 -> 8.3 ms. `cuda::tests::prefill_sparse_flash_attention_matches_definition` holds it to
  1e-3 of the f64 definition over random selections (as the dense kernel's test);
  `OXINFER_CUDA_QSA_FA=0` keeps the f32 kernel. Against the CPU path (`pf_check`, 32 greedy
  tokens, KL over the top-20 at the last prompt position): 600 tokens 7.5e-5 (5.2e-5 before),
  2100 tokens 5.9e-4 (1.9e-4), 5000 tokens (sparse from 2052 on) 1.9e-4 (5.1e-4); the greedy
  continuations agree with the CPU's as far as before (18, 31 and 22 of 32 against 18, 31, 24:
  near ties).
- **The routers' f32 matvecs, 8 tokens a weight read.** `dmv_f32_t` read each router's 2 MB of
  f32 weights once per token; `dmvk_f32_t` (the multi-token plans' `dmvk` in f32, a grid row per
  8 tokens) reads each chunk once for 8, each token's sums in the one-token kernel's order: the
  prompt's logits are the same bits (`pf_check` at 600 and 2100 tokens). 19 -> 8.4 ms a
  2048-token step.
- **The plans' setup once.** Every prompt chunk of more than one token ran the first pass's
  setup again (the prefill and decode plans looked up on threads, and the routed experts' bulk
  upload checking each expert matrix against the device's weight cache, `weight_key` sampling
  its bytes): 40-60 ms of host time a chunk, about a third of a 512-token prompt. It now runs while either plan is still to be
  built (`PlanCache::has`).
- **The write weights with the down projections.** Each hyper-connection read projects the
  normed streams twice, down to the low rank (256 x 8192) and to the write weights (4 x 8192):
  the checkpoints' one `hc_*_down_inject` matrix, split in two. The graphs now put the second
  right after the first, so a one-token step runs both as one int8 launch (`Gmv3`, `mvq3_K`; 80
  launches a token fewer, each with a single block of 4 rows), and prefill steps run matrices of
  at most 16 rows as the per-token int8 matvecs (a grid row per token) instead of a GEMM tile of
  4 useful rows in 128 (the 80 write-weight products of a 2048-token step 9.0 -> 0.8 ms).
  Decoding 166.5 -> 183.5 tok/s. Against the CPU path (`pf_check`, as above): 600 tokens KL
  6.8e-5, 2100 tokens 8e-4, 5000 tokens 1.4e-4; 18, 32 and 24 greedy tokens of 32 the CPU's.
- **The routed experts' down sums a warp per slot.** `mvxs_K` took a row's 8 slots one after
  the other in one warp (8 dependent reads of a 512-value row); a block per row now has a warp
  per slot, and one thread adds the slots' products in their order: the same sums, bit for bit
  (the 600-token `pf_check` file, prompt and 32 greedy steps, byte for byte the same). The
  experts' device time a token 1.23 -> 0.97 ms (`OXINFER_CUDA_DECODE_TRACE=3`), decoding
  183.5 -> 185.4 tok/s (the host's load moves this by a few tok/s between runs).
- **The residual streams copied out only for MTP.** Prefill steps copied every position's
  residual streams to the host (`ExpSession::last_wide`, 64 MB a 2048-token step, ~20 ms), which
  only the MTP head reads; now only when it does (`MtpDecoder` sets `want_wide`). A step's
  results 21 -> 1-5 ms. pp512 6046 -> 6344, pp4096 7960 -> 9009 tok/s (with `mtp=1` the prompt
  still takes them: pp512 3251, the MTP layer's own pass over the prompt included).
- **The KV caches reserved for the prompt.** The second 2048-token step of a prompt began with
  15 ms of the device idle: its launches waited while the host grew the 20 KV caches (the
  attention's and the indexer's) to take the step's keys and values, moving them into new
  memory. The prefill pass now reserves them for the whole prompt at its first chunk, as the
  other GPU prefill passes do (`generate::prompt_ahead`). With it, two uploads a step that the
  device did not need: the recurrent states (63 MB; `Step::states_kept` from the step before,
  as decode steps pass it) and the indexer caches' keys, of which the host only rewrote the
  pooled values (`LayerCache::kept_k`: a copy sends the keys of the positions `kept_k` covers
  no more, only their values). The prompt's logits and greedy tokens the same bits
  (`pf_check` at 2100 and 5000 tokens). pp4096 9009 -> 9651 tok/s.

A 2048-token step now (the 4096-token prompt's first / second, device time): 190 / 207 ms, of
it the routed experts 59 (the grouped GEMMs: about 600 GB/s of expert weights read at 512
tokens, 18 GB a step there), the dense GEMMs 45 / 44, the Gated DeltaNet's rule 40 (a token at a
time per head), QSA's selection 2 / 19 (a radix top-k of up to 1024 block scores per token), the
element-wise ops 13 / 12, the attention 4 / 9, the routers 8, the norms 6. Left: an int8
(MMQ-style) grouped expert GEMM, a chunked Gated DeltaNet rule, a faster top-k for long
contexts; the 512-token steps' expert GEMMs (32 of their 69 ms); the n-gram rows the host
gathers before each step (16 ms at 2048 tokens), which could overlap the step before.

### CUDA, round 3 (December 10)

The same card, `parity_bench` settings as above (warm, best of 3, the GPU otherwise idle; the
host shared, load average 60-100 of 192 threads); "before" is master `737e669`, built beside
"after" and run in turn with it, two rounds each (the rounds' bests, tok/s):

| | | tg128 | llama.cpp (round 1) |
|---|---|---:|---:|
| GSQ-RCO IQ2_S | before | 187.1 / 186.3 | 203.3 |
| | int8 routed experts | **196.6 / 194.1** | |
| UD-Q4_K_M | before | 192.1 / 192.3 | 186.9 |
| | int8 routed experts | **202.2 / 200.1** | |

- **The routed experts' matvecs on int8.** A decode step's experts (`mvx_K`, `mvxs_K`) decoded
  each weight to f32 lane by lane, for every format: the dense matvecs had int8 kernels
  (`mvq_K`) for Q4_K, Q5_K, Q6_K, Q8_0 and IQ4_XS, the experts none, and GSQ-RCO's IQ2_S /
  IQ2_XS / IQ3 / IQ1 experts nothing but the f32 path. `mvxq_K` / `mvxsq_K` now take x and the
  experts' activations rounded to int8 per block of 32 (`dq8_x`, the decode plans' rounding, as
  llama.cpp's MMVQ takes q8_1 rows), and the formats' stored integers against them with dp4a:
  `MQ` in `inkling_cuda.cu` reads IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S (grid values with their
  signs, a scale per 16 or 32), IQ1_S and IQ1_M (eight times the grid value plus or minus one,
  the scale over 8) besides the K-quants, Q8_0 and IQ4_XS, a lane per block of 32, rows of fewer
  than 32 blocks (the down rows of 512 values) two to eight a warp. x's rounded rows stay for the
  shared expert's matvecs after (one rounding of x a layer); the activations get rows of their
  own. Multi-token steps take the same kernels a token per grid row, so their logits stay the
  single-token steps' bits (in place of the grouped `mvxg_K`, which kept the f32 sums).
  `cuda::tests::ggml_int8_blocks_match_dequantization`: each format's integers times its scales
  are the CPU dequantizer's values, bit for bit; `ggml_experts_match_definition` runs the int8
  plans over six pairs of formats (within 3e-2 of the largest output of the f64 definition, the
  multi-token steps the single-token steps' bits). The experts' device time a token 823 -> 670
  us (`OXINFER_CUDA_DECODE_TRACE=3`, the launches' events included). `gpu_exact` (or
  `OXINFER_CUDA_MVQ=0`, or `OXINFER_CUDA_MVXQ=0` for the experts alone) keeps the f32 kernels.
  Against the CPU path (`pf_check`, IQ2_S, 32 greedy tokens after prompts of 600, 2100 and 5000
  tokens): the greedy tokens agree with the CPU's as far as before (32, 10 and 5 of 32: near
  ties), and the before / after runs give the same 32 tokens at each length (the prompts'
  logits are the same bits: prefill steps of 16 tokens and more keep the grouped GEMMs).

On a DGX Spark (GB10; the same `parity_bench` settings, the `ci` profile, the cluster server idle,
two rounds in turn): IQ2_S tg128 74.2 / 73.6 -> 77.5 / 76.4, UD-Q4_K_M 56.1 / 55.4 -> 58.8 /
58.9; pp512 unchanged (1679 / 1667 -> 1639 / 1663 and 1795 / 1792 -> 1752 / 1801).

**Prompt stream norms on GB10.** Consecutive RMS norms over adjacent streams
and weights now use one grid per group, with a separate dimension for tokens.
For Qwen4-35B-A3B UD-Q4_K_M, a 2048-token pass used 84 norm launches instead
of 336. Two rounds of `parity_bench` on one DGX Spark, median of five per
round, gave 861 and 863 tok/s before, 872 and 872 after, at 128 prompt
tokens. At 512 tokens the rates were 1837 and 1832 before, 1851 and 1863
after. At 2048 there was no measurable gain. Tokens and top 20 log
probabilities for 64 greedy steps matched byte for byte at all three lengths.

**Writing and normalizing the streams together.** Where the next mixer
immediately normalizes the four 2048-wide streams, the CUDA prompt plan
now computes the update and the RMS norm in one kernel. The same GGUF
needed six standalone norm launches instead of 84 at 2048 prompt tokens.
Two more rounds on the same GB10 measured 2377 and 2381 tok/s before,
2433 and 2428 after. At 128 and 512 tokens the differences were within
run-to-run variation. The 64 greedy steps and top 20 log probabilities
again matched byte for byte at all three lengths.

**Long prompts** (the same settings, prefill only, two rounds in turn; base `84f3164`, which
has the change above and no other in prompts; the GPU shared at times with a test run, so the
rows are each round's best):

| | | pp512 | pp4096 | pp8192 |
|---|---|---:|---:|---:|
| UD-Q4_K_M | before | 6829 / 6907 | 9786 / 9811 | 9401 / 9331 |
| | QSA scores staged, Gated DeltaNet loads ahead | 6901 / 6929 | **10539 / 10395** | **10401 / 10366** |
| GSQ-RCO IQ2_S | before | 5823 / 5819 | 8623 / 8620 | 8241 / 8252 |
| | QSA scores staged, Gated DeltaNet loads ahead | 5826 / 5714 | **8909 / 8856** | **9034 / 8893** |

- **QSA's block scores through shared memory.** `dqsa_score_t` gave each thread a block of
  keys and had it read that block's pooled key from memory itself: a warp's load touched 32
  rows 512 bytes apart, a cache line per lane. A block of 256 threads now brings its 256 keys in
  32 dimensions at a time, a warp per row (coalesced), into shared memory (stride 257: no bank
  conflicts), and each thread sums its key against every indexer head from there, the 8 partial
  sums of each head over the dimensions in the same order: the same scores, bit for bit (blocks
  with fewer than 128 keys, the last of a context, keep the direct reads). The selection of a
  2048-token step (`OXINFER_CUDA_DECODE_TRACE=2`, UD-Q4_K_M, an 8192-token prompt's steps):
  2.4 / 22.6 / 30.5 / 41.2 ms -> 3.7 / 9.5 / 12.5 / 16.0. (The radix top-k after it was not
  the cost: a parallel search for each pass's digit, tried, measured the same.)
- **The Gated DeltaNet recurrence loads a token ahead.** `dgdn_seqw` (a warp per state column,
  the fast prefill plans') read each token's key, query, beta, decay and value after the token
  before had finished, so every token of the 2048 waited for a load; they now come in one token
  ahead, the arithmetic unchanged: the rule's 30 layers 42-44 -> 29-31 ms a 2048-token step.
- The prompts' logits are the same bits as before (`pf_check`, IQ2_S, 2100 and 5000 tokens:
  log-probability difference 0, KL 0). The n-gram rows the host gathers (the section above's
  16 ms) were measured again at 2-5 ms a step (17 ms only at the first, where the table's pages
  are first touched); generate's prefill hands the model 2048 tokens a call, so gathering the
  next step's rows during a step had nothing to overlap (tried: no change), and was dropped.

**The grouped experts on int8** (the same binary with `OXINFER_CUDA_MOE_I8=0` / default, run in
turn, two rounds; tok/s):

| | | pp512 | pp4096 |
|---|---|---:|---:|
| UD-Q4_K_M | f16 grouped GEMMs (`gemmhx_K`) | 6460 / 6535 | 10538 / 10586 |
| | int8 grouped GEMMs (`gemmqx_K`) | **7431 / 7314** | **11335 / 11342** |
| | llama.cpp (round 1) | 6614 | 8853 |
| GSQ-RCO IQ2_S | f16 | 5845 / 5823 | 9229 / 9213 |
| | int8 | **6101 / 6088** | **9573 / 9537** |
| | llama.cpp (round 1) | 5598 | 7353 |

- Prefill plans that take the int8 GEMM for their dense matrices (`gemmq_K`, the default unless
  `prefill_gemm` is exact) now run the routed experts' grouped GEMMs on it too: the step's
  token rows rounded once (`dq8_t`), `gemmqx_K` (the 64 x 128 tile of `gemmq*_K` over groups of
  8 steps, its activation rows read through the entry list and its outputs written to the
  entries' rows, as `gemmhx_K` does) for the gate / up matrices, the activations as f32 rows
  (`dmoe_glu_f`) rounded per entry, `gemmqx_K` for the down matrices. Formats with the int8 GEMM
  (Q4_K, Q5_K, Q6_K, Q8_0, Q3_K, IQ4_XS, IQ4_NL, IQ3_S, IQ3_XXS) take it, the others keep
  `gemmhx_K` (GSQ-RCO's IQ2 and IQ1 layers; its IQ3 ones gain). The experts of a 2048-token
  step 57 -> 44 ms (UD-Q4_K_M). `OXINFER_CUDA_MOE_I8=0` keeps the f16 GEMMs.
  `ggml_experts_match_definition`'s fast prefill plan now runs it (within 3e-2 of the largest
  output of the f64 definition, as the int8 decode plans: its largest errors, 0.7-1.2% where the
  f16 GEMMs' were 0.05%, are the int8 decode kernels' to the digit on the format pairs both
  take, two separate implementations of the same rounding). Against the CPU path (`pf_check`, KL over the top 20 at the last
  prompt position, f16 -> int8): IQ2_S 600 / 2100 / 5000 tokens 1.8e-5 / 3.1e-4 / 1.7e-4 ->
  1.7e-5 / 2.7e-4 / 1.2e-4; UD-Q4_K_M 6.8e-5 / -8e-4 / 1.4e-4 -> 2.4e-5 / 3.7e-3 / 7.4e-5 (the
  restricted KL can go below zero); the greedy continuations follow the CPU's as far as near
  ties allow (32 / 10 / 5 -> 32 / 10 / 32 of 32 tokens on IQ2_S; 18 / 32 / 24 -> 18 / 32 / 3 on
  UD-Q4_K_M, which splits at a near tie at 5000).

On the DGX Spark (as above, two rounds; "before" master `9d5ee8e`, with the int8 decode
experts, "after" it plus the staged QSA scores, the Gated DeltaNet loads ahead, which its plans
do not take there (`dgdn_seqb`), and the int8 grouped experts): UD-Q4_K_M pp512 1754 / 1801 ->
1969 / 1927, pp4096 2028 / 2161 -> 2311 / 2280; IQ2_S pp512 1694 / 1652 -> 1675 / 1683, pp4096
2007 / 1974 -> 2065 / 2043.

The decoded token is now mostly launches: 1406 kernels a token (not in a CUDA graph then: see round 4 below; 40 MoE layers,
each with its norms, hyper-connection mixes and writes, routers and top-k as separate kernels),
most of 2-6 us; the recurrent states already stay on the device between tokens (a step's states
go neither up nor down). Fusing the small ops (a layer's norms with the mixes, the router with
its top-k, the hyper-connection reads with their writes) is what is left to reach llama.cpp on
IQ2_S.

### CUDA, round 4: MTP (December 10)

The same card and host (shared: load averages 25 to 50 of 192 threads, the GPU otherwise idle),
UD-Q4_K_M, builds of the `ci` profile; "before" is master `42b78fb`, built beside "after" and run
in turn with it. Decoding: the CLI, 128 greedy tokens, prompt lookup off, the code and prose
prompts above.

- **Steps as CUDA graphs.** Only the plans without recurrent states (the MTP layer's) ran their
  one-token steps as a graph: Qwen4's plans send each recurrent state down on the copy stream
  right after the kernel that last wrote it, and those copies kept every main-model step, one
  token or a verification of several, on launches op by op (the 1406 kernels above). The copies
  are now copy nodes of the graph (`cuGraphAddMemcpyNode`), each a branch after its state's last
  writer, so they still overlap the later layers; and a non-prefill plan records steps of up to
  16 tokens too, a graph per length (`OXINFER_CUDA_MT_GRAPH=0`: one-token steps only;
  `OXINFER_CUDA_GRAPH=0`: none). A step is recorded at the second use of its key (the tokens, the
  session's device buffers, where the states go down): recording 1800 nodes cost 4-5 ms, about a
  step, and the last passes of a reply have lengths that do not come again. MTP's cost policy
  keeps the faster of a length's first two rounds (it took the second, now the one that records).
  Median verification by length (`--mtp --mtp-fixed --draft-tokens 1..7`, the code reply, two
  runs each, before / after), and plain decoding:

  | | 1 token (`--draft-tokens 0`) | 2 | 3 | 4 | 5 | 6 | 7 | 8 | plain tok/s |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | before, ms | 4.89 | 6.79 | 7.49 | 8.26 | 8.99 | 9.74 | 10.51 | 11.33 | 198.7-199.6 |
  | after, ms | 4.71 | 6.56 | 7.32 | 8.14 | 8.75 | 9.59 | 10.38 | 11.19 | 205.1-206.2 |

  The same text with graphs on and off (`OXINFER_CUDA_GRAPH=0`, `OXINFER_CUDA_MT_GRAPH=0`), plain
  and with `--mtp`, on both prompts; `tests/cuda_qwen4.rs` repeats pass lengths so that their
  graphs replay, and every token's logits stay its one-token step's bit for bit (the tiny
  checkpoint on this card and on an RTX 5080, the GGUF here).
- **Start-up.** The routed experts' cache keys (three spans of each of 30720 matrices, page faults
  on the mapped file) were computed one after the other under the weight cache's lock before
  their bulk upload could start (0.19-0.23 s); now on the thread pool, before the lock. With
  `--mtp` the verification plan and the MTP layer's two plans were built one after the other
  before the prompt (1.2 s for the first, the experts' upload included); now on a thread of their
  own beside the prompt's prefill plan, decode plan and upload. The decode graph's 0.19-0.29 s
  (its dense weights' uploads) already overlapped the experts' upload and still does: the two now
  share the link (the experts' 19.2 GB 0.66-0.68 s alone, 0.85-0.90 s beside the dense ones;
  staging buffers of 16-128 MB, 3-8 of them, moved it no more than the runs' spread).
  The code prompt, `--max-tokens 1`, the prompt done after the start (three runs each): 1.96-2.09
  -> 1.81-1.84 s; with `--mtp` 2.32-2.38 -> 1.88-1.94 s.
- **The n-gram rows of a one-token step.** A plain step (and an MTP round without drafts) read its
  16 table rows one after the other in place; rows read from storage held it for milliseconds.
  It now reads them in place when `mincore` finds all their pages in memory and on the thread
  pool otherwise (`OXINFER_NGRAM_POOL1=1` always the pool, `=0` never). 256 tokens, two runs per
  mode, the table dropped from the page cache before each run: in place 70.5 / 79.0 tok/s (a
  median of 5.8-6.9 ms of rows a step), the pool 148.2 / 138.0 (1.6-1.9 ms), this 143.9 / 149.4;
  with the table in the page cache: 204.2-204.8 (58-59 us), 202.3-202.7 (83-91 us),
  203.8-204.5 (58-63 us).
- **The CUDA prior** (`spec_cost::CUDA`) is the table above over its 1-token round: 1.39, 1.55,
  1.73, 1.86, 2.04, 2.20, 2.38 up to 8 tokens (it was 1.23 to 2.42 over 6.65 ms).
  Since December 17 `spec_cost::CUDA` holds a dense model's passes on an RTX 5080 instead
  (Qwen3-8B: 1.06 to 1.76, [server.md](server.md#a-third-round-what-the-second-left));
  these figures, of this model's routed experts, are what its policy measures for itself
  within a few rounds of each length. Not measured again with the new table.

`--mtp` (cost-aware) and plain decoding, three runs each, before / after, tok/s:

| | code | prose |
|---|---|---|
| plain, before | 199.1, 199.3, 200.4 | 199.3, 198.1 (and 53.1, a run disturbed by the host) |
| plain, after | 205.5, 205.7, 205.8 | 205.3, 203.5, 204.8 |
| `--mtp`, before | 245.4, 235.8, 236.7 | 184.2, 182.5, 171.7 |
| `--mtp`, after | 236.0, 236.6, 232.4 | 193.7, 187.9, 183.3 |
| `--mtp --mtp-fixed --draft-tokens 2`, before / after | 251.1, 253.0 / 254.1, 255.7 | not run |

What is left. The verification's gain from graphs (2-3%) is within the cost-aware policy's
run-to-run spread on the code reply, and the policy stays below a fixed draft of 2 there (232-237
against 254-256 tok/s), and below plain decoding on prose. Drafting is the larger cost now: a
round of 3 drafts spends 3.45 ms drafting (2 drafts 1.78, 1 draft 0.94) against 8.1 ms verifying,
a step of the MTP layer with the head's logits 0.55-0.58 ms of kernels
(`OXINFER_CUDA_DECODE_TRACE=1`) and 0.1 ms for the logits' copy, plus the host's argmax, so the policy's choice of length and the layer's steps are where
MTP would gain next. Not checked: the GSQ-RCO IQ2_S file with these changes, the DGX Spark (its
fast multi-token plans are prefill plans, which keep launching op by op), and the RTX 5080 with
the real model (it does not fit).

### DGX Spark (GB10)

One DGX Spark (GB10, sm_121, 121 GiB of unified memory, driver 580.173.02), December 9, the
machine's cluster server idle (GPU at 0%, GLM not loaded); UD-Q4_K_M, the file in the page cache.
`parity_bench ... device=cuda lookup=0 draft=none mtp=0`, warm, best of 3, the `ci` profile (no
LTO); "before" is master `c8c79a2` built on the machine, each row adds a change. tok/s:

| | pp512 | pp4096 | tg128 |
|---|---:|---:|---:|
| before | 284 | 258 | 52.4 |
| routed experts grouped by expert, routers and top-k batched (MiniCPM5's page) | 772 | 592 | 51.9 |
| QSA keys, scores, selection, sparse attention and the n-gram gate batched | **894** | **938** | 52.5 |
| ISTA-DASLab GSQ-RCO `:IQ2_S` (13.4 GB), before | 328 | 294 | 65.9 |
| `:IQ2_S`, after all three | **768** | **747** | 67.5 |

(The `:IQ2_S` rows ran with unsloth's n-gram table, the UD-Q4_K_M build's second file, linked as
its second part: the release's Q8_0 table, 21.8 GB, had not finished downloading. A token reads
16 of its rows on the host; the table's format does not change the device's work.)

- A prefill plan launched QSA's ops (the pooled keys, the block scores and their top-k, the
  sparse attention over the selected blocks) and the n-gram gate once per token: 123,520
  launches of each for a 4096-token prompt, 55% of its device time once the experts were
  grouped. They now take a step's tokens at once (the multi-token plans' `dqsa_key_t`,
  `dqsa_score_t`, `dqsa_topk_t`, `dple_gate_t`; the sparse attention `dattnst_*` 32 tokens a
  launch, as the dense attention), each token's arithmetic its one-token launch's: the 7489-token
  prompt below gives the same last-position logits, bit for bit, with the experts per token
  (`OXINFER_CUDA_MOE_GEMM=0`).
- The first prompt of a process took 42.7 s for 97 tokens (the whole CLI run 47 s): the plan's
  19.2 GB of experts went up matrix by matrix from pages of the mapped file the process had not
  touched, about 0.4 GB/s (see [platforms](platforms.md#cuda)). They go up in one allocation
  through page-locked buffers as on a discrete card: 1.4 s for the 19.2 GB, that prompt 2.2 s,
  the whole run 6.2 s.

A 7489-token prompt (the first 17000 bytes of [performance](performance.md) and a request to
summarize it, `--raw`, the CLI's whole prefill including the plan's build): 73.9 s before, 11.3
s after (24.1 s with the experts per token). Its last-position logits against the CPU path's: KL
0.147 before, the top token a different one of a near tie (as on the RTX PRO 6000 above); 0.067
after, the CPU's top token.

Decoding is unchanged (52 tok/s, 19 ms a token): per token the Q8_0 matrices' int8 matvecs take
11.6 ms (the Gated DeltaNet's merged projections 3.6, the Q8_0 LM head 2.3, the rest many small
ones: 80 hyper-connection and output projections of 2048 rows, 160 of 256 rows or less, each
10-25 us), the routed experts 5.4 ms, norms and element-wise ops 1.2 ms. About 3.1 GB a token at
the 220 GB/s a kernel streams here leaves about 14 ms. With `--mtp` the code prompt decodes at
76 tok/s (3.17 tokens per forward, 86% of the drafts accepted) against 51 without.
llama.cpp's build on the machine (`6d8a888`, November 27) does not read this file
(`unknown pre-tokenizer type: 'qwen4'`).

**Again with `gemmhx_K`.** The table above was measured with the grouped experts on `gemmi_K`;
later the same day, with the f16 `gemmhx_K` path (above), the same machine and settings
(UD-Q4_K_M, then `:IQ2_S`): "gemmi_K" is master `b7a08e5` (the last tree with the earlier
grouped path, built again), "master" `50b94ae`, "after" this round's two changes (below), tok/s:

| | pp512 | pp4096 | tg128 |
|---|---:|---:|---:|
| UD-Q4_K_M, gemmi_K | 890 | 930 | 52.4 |
| UD-Q4_K_M, master (`gemmhx_K`) | 1083 | 1147 | 53.7 |
| UD-Q4_K_M, after | 1366 | 1337 | 53.9 |
| UD-Q4_K_M, + the RTX's round 2 (above) | **1741** | **2001** | **55.9** |
| `:IQ2_S`, gemmi_K | 698 | 745 | 67.8 |
| `:IQ2_S`, master | 977 | 1088 | 70.4 |
| `:IQ2_S`, after | 1293 | 1274 | 69.7 |
| `:IQ2_S`, + the RTX's round 2 | **1662** | **1979** | **72.6** |

The "+ the RTX's round 2" rows: the changes of "CUDA prompts, round 2" (above) on top of
these, the same machine and settings, its cluster server idle (GPU 0%): the QSA attention on
the tensor cores, the reserved KV caches and the setup run once give pp4096 +50%.

`gemmhx_K` is no slower here than on the RTX PRO 6000: 1.2-1.5x `gemmi_K`'s prompts. The two
changes, both for unified memory ([platforms](platforms.md#prompts-on-the-gb10)):

- A step's hidden rows came down into the prompt's freshly allocated buffer, whose pages the
  driver fills many times slower than written ones (80 ms for 10 MB); steps of more than one
  token now write the pages first, as the other downloads did: pp512 1083 -> 1366.
- Graphs with routed experts take 2048-token steps as on discrete cards (they had 512 here):
  pp4096 1149 -> 1341 (1024: 1266), `:IQ2_S` 1074 -> 1283 (1199), the arena 2.1 GB.

Against the CPU path (`pf_check`, 2100 tokens then 32 greedy tokens): UD-Q4_K_M 31 of 32
tokens the CPU's either way (KL over the top 20 9.8e-4 after, 1.3e-3 with `gemmi_K`), after
against `gemmi_K` 32 of 32; `:IQ2_S` 8 of 32 either way (the text splits at the same near tie,
KL 5.3e-4 after, 4.1e-4 master), after against master 32 of 32. Decoding is unchanged (53.8-54.6
tok/s alternated with master).

### The CPU's activations in int8 planes (December 15)

The CPU's decode kernels round a matrix's input to int8 as llama.cpp's do, and Qwen4-35B-A3B
routes its tokens: at a near tie that rounding picks other experts, and what follows is
another text. The activations can go in two or three int8 planes
([performance.md](performance.md#cpu-decode-activations-in-int8-planes-december-2026)), and a
prompt on the float GEMM instead of the int8 one. Measured on one DGX Spark (20 threads,
UD-Q4_K_M, the files in the page cache, nothing else of weight on the machine: load 14 to 20,
this job's own threads) with `examples/planes_check`: seven prompts (code, prose, a question,
Rust, a story, JSON: 24 to 73 tokens; a long one, 430), each read by the float prompt
kernels, then 200 greedy tokens with one, two and three planes, and the float pass of the
prompt and each text as the reference of its steps.

| 200 greedy steps after a float prompt | 1 plane | 2 planes | 3 planes |
|---|---|---|---|
| mean KL of a step from the float pass, the seven texts | 1.8e-3 to 2.9e-2 | 7.5e-6 to 3.7e-3 | 1.6e-10 to 5.8e-5 |
| steps of the 1400 more than 1e-4 away | 846 | 373 | 14 |
| steps with another top token | 41 | 11 | 0 |
| texts that part from the float pass's (at step) | 6 of 7 (157, 22, 23, 9, 55, 10) | 4 of 7 (44, 12, 55, 87) | 0 of 7 |
| tok/s (two rounds in turn) | 26.4 to 27.4 | 24.5 to 25.6 | 23.1 to 24.2 |

So the routed Qwen4 models take **three planes** by default on the CPU (two for the output
head), for 12% of the decode speed there: `qwen::ROUTED_DECODE_PLANES`,
`QwenModel::act_planes` per model, `OXINFER_QWEN_ACT_PLANES=1` for the rounding before (one
digit, or five: attention and dense projections, the experts' gate / up, their down, a dense
MLP's down, the head). The family's other models keep one plane (a model without a router
loses 5e-4 to 2e-3 in KL to it and nothing discrete). Not measured: any x86-64 CPU with the
real file (Inkling-2 Mini was, on a loaded Threadripper 9970X: [inkling.md](inkling.md#verification)).
The texts against CUDA's are below.

The prompt, by the kernel that computes its matmuls (`OXINFER_PREFILL_GEMM`; distance of each
position's next-token distribution from the float GEMM's, and the prompt's speed, two rounds):

| prompt GEMM | mean KL, the six short prompts | the long prompt: mean KL, same top token of 430 | tok/s: short prompts, the long one |
|---|---|---|---|
| `fast` (int8, one plane; the engine's default) | 5.3e-3 to 4.3e-2 | 2.0e-2, 401 | 98 to 153, 170 |
| `int8x2` (two planes) | 7.6e-9 to 1.8e-2 | 1.2e-3, 421 | 78 to 110, 110 |
| `f32` (the exact kernels here) | 0 | 0, 430 | 52 to 79, 104 to 105 |

Three-plane steps after a prompt on `fast` part from the float pass's text in 5 of the 7
(steps 22, 23, 8, 74, 13; mean KL 1.9e-3 to 3.0e-2, the first token another once), so the
planes of the steps buy nothing while the prompt is rounded once. The routed Qwen4 models
read their prompts with the **exact kernels** on the CPU (`qwen::ROUTED_PROMPT_GEMM`,
`QwenModel::prompt_gemm`; `OXINFER_PREFILL_GEMM=fast` or `int8x2` is the choice before, a
choice made with `--prefill-gemm` or the server's setting is kept): 39% of a long prompt's
speed on this machine, about half of a short one's. On an Apple CPU with SME the exact kernels
are the SME ones; not measured there.

Since, the int8 GEMM has a third plane (`int8x3`), measured the same way on the same machine
(another seven prompts: six of 16 to 83 tokens, one of 457; load 14 to 18 from the job):

| prompt GEMM | mean KL, the six short prompts | the long prompt: mean KL, same top token of 457 | texts parting after it, of 7 (three-plane steps) | tok/s: short prompts, the long one |
|---|---|---|---|---|
| `fast` | 4.1e-3 to 3.1e-2 | 3.8e-2, 424 | 6 | 77 to 139, 165 to 166 |
| `int8x2` | 5.0e-9 to 2.8e-4 | 3.1e-3, 451 | 3 | 66 to 104, 122 to 123 |
| `int8x3` | 3.3e-11 to 5.4e-11 | 6.7e-11, 457 | 2 | 55 to 83, 99 |
| `f32` | 0 | 0, 457 | 2 | 41 to 76, 93 to 94 |

(With these prompts two texts part from the float pass's after a float prompt, at steps 103
and 44, where the steps' own three planes are 6e-4 and 5e-4 in mean KL; after `int8x3` the
same two part at the same steps.) Three planes read a prompt as the float GEMM does and 1.07
to 1.34 times as fast on the short prompts, 1.06 times on the long one, so on an **aarch64
CPU without SME** the routed Qwen4 models' prompts run on `int8x3`
(`kernels::routed_prompt_gemm`, which `qwen::default_prompt_gemm` returns); on Apple's CPUs
they stay on the exact kernels (the float GEMM of an M3 Ultra is as fast as the three planes,
measured on Inkling-2 Mini), and on x86-64 too, where the three-plane GEMM is slower than the
float one
([performance.md](performance.md#cpu-decode-activations-in-int8-planes-december-2026)).

Against CUDA on the same machine (`examples/qwen_greedy_dump`, the seven prompts, 200 greedy
tokens, load 2 to 11): the CPU's texts with these defaults are those of the CPU with a float
prompt in all seven, and CUDA's are the CPU's in one. The six others part after 11, 25, 19,
1, 18 and 13 tokens, at steps where the CPU has its token ahead by 0.02 to 0.47 and CUDA
the other one by 0.003 to 0.47, with logits 1.3 to 2.9 apart over the steps before; with
CUDA's prompt on its f16 GEMM (`OXINFER_PREFILL_GEMM=exact`) after 11, 46, 55, 17, 18 and
13. The CPU is near its float pass now and CUDA was where its f16 operands and its decode
plans' int8 rows put it; [the next section](#cuda-in-the-cpus-planes-december-16) brings it to
the CPU's.

A pass of several tokens on the decode kernels (speculative rounds, MTP's verification; the
prompt fed seven tokens at a time here) pays each plane in full: 60 to 63 tok/s with one
plane, 40 to 42 with two, 26.5 to 27.4 with three (21 rows, a token's three at a time, where
the multi-token kernels take 16), the same order as the steps' 23 to 24. MTP is not a
default on the CPU; with three planes its passes were not timed.

#### Q4_K and Q5_K decoding on x86-64 (December 21)

On CPUs with AVX-512 BW and VNNI, the GGUF decode kernels for Q4_K and Q5_K
now multiply 64 weights at a time. They combine each pair of 32-weight groups
in one register and accumulate scaled products with `vpdpwssd`. The integer sums
are exact and the float operations keep their order. `wide_k_rows_match_avx2_bit_for_bit`
checks both formats against AVX2, which remains available with `OXINFER_SIMD=avx2`.

Time per matrix in microseconds on a Threadripper 9970X, with three activation
planes as in Qwen4. Each figure is the median of five runs of `matvec_bench`
(`ci` profile, 160 MiB ring, best of five passes per run), alternating the old
and new builds on a shared machine. These are random GGUF blocks in the shapes
of Qwen4-35B-A3B projections.

| Projection (outputs × inputs) | Q4_K, 1 thread | Q4_K, 8 threads | Q5_K, 1 thread | Q5_K, 8 threads |
|---|---:|---:|---:|---:|
| Expert gate or up (512 × 2048) | 54.8 → 45.5 | 28.4 → 26.1 | 57.1 → 48.7 | 29.3 → 26.3 |
| Expert down (2048 × 512) | 55.6 → 43.9 | 24.8 → 21.6 | 57.3 → 48.3 | 27.4 → 24.4 |
| Hyper-connection up (8192 × 256) | 116.9 → 95.3 | 34.5 → 33.4 | 117.9 → 98.0 | 36.7 → 34.9 |
| Attention output (2048 × 4096) | 406.1 → 320.1 | 120.7 → 113.9 | 428.0 → 353.6 | 138.2 → 121.5 |

With the first 96 experts from block 10 of Unsloth's Qwen4-35B-A3B UD-Q4_K_M
(Q4_K gate and up, Q5_K down), a single-token `Experts::forward` call for eight
experts took 1,399 → 1,159 µs on one thread, 490 → 448 µs on eight and 405 → 391 µs
on sixteen. At sixteen threads the difference was within run-to-run variation.
Each run used synthetic activations and fixed routes through twelve groups of eight
experts, with three activation planes. Times are medians of five alternating runs,
each taking the median of 40 sweeps after two warmups. The outputs matched bit for
bit across both builds and all thread counts.

In the full 40-layer decoder the difference at 8–32 threads was smaller than the
run-to-run variation. This test used the two UD-Q4_K_M files' original headers
and generated weights with the same dimensions and formats. The generated values
affect routing, so these are timings for that workload only.

| Threads | AVX2 (tok/s) | AVX-512 VNNI (tok/s) |
|---:|---:|---:|
| 1 | 3.37 | 3.45 |
| 8 | 10.86 | 10.84 |
| 16 | 11.82 | 11.99 |
| 32 | 10.95 | 11.13 |

Only the Q4_K and Q5_K row kernels varied between runs. Each started with a copy
of the same session after 15 prompt tokens, with three activation planes and two
for the output head. The table gives medians over eight pairs of 24 greedy steps
at each thread count (six pairs of eight steps on one thread), alternating which
kernel ran first on the same physical cores. All 248,320 logits at each of the
1,248 timed steps matched the AVX2 reference bit for bit.

### CUDA in the CPU's planes (December 16)

Why CUDA's texts were not the CPU's: no defect, three roundings, each of which a router turns
into other experts. One DGX Spark (GB10, UD-Q4_K_M, the `ci` profile, load 1 to 10 from other
jobs), `examples/qwen_greedy_dump`: seven prompts (code, prose, a question, Rust, a story,
JSON: 20 to 49 tokens; a long one, 523), 200 greedy tokens, and for each run the CPU's float
pass over its prompt and text as the reference of its 201 steps (`--kl`: KL and the largest
logit difference per step). The three roundings, found with the switches (every product exact,
`OXINFER_METAL_MMA=0`, gives the CPU's text in all seven and the CPU's own distances; then one
product back at a time):

- the decode plans' int8 matvecs (`mvq_K`, `mvxq_K`: a row rounded to one int8 plane per block
  of 32, as the CPU did before December 15);
- the prompt plans' int8 GEMMs, the routed experts' included (`gemmq_K`, `gemmqx_K`: the same
  one plane);
- the prompt plans' tensor-core attention (`dfattn_D`, `dfattns_D`: f16 queries, keys, values
  and probabilities).

The f16 KV cache (`OXINFER_GPU_KV=f32`), the fast delta rule (`OXINFER_CUDA_GDN_SPLIT=exact`)
and the grouping of the experts (`OXINFER_CUDA_MOE_GEMM=0`) change nothing.

**What is the default now, and what is a switch away.** A graph carries its planes
(`Graph::act_planes`, which the Qwen4 graph sets from `QwenModel::act_planes`: three for the
routed models; `OXINFER_QWEN_ACT_PLANES=1` is one plane on both sides, and the graphs of the
other Qwen models leave it at 0 and run as before).

- Decode steps and multi-token passes take the planes, by default: `dq8_p` rounds a row to
  three planes (each the int8 rounding of what the planes before left) and the int8 matvecs
  unpack a block of the weights once for the three (`mvqs_K`, `mvqps_K`, `mvq3s_K`, the
  experts' `mvxqp_K`, `mvxsqp_K`); a pass sweeps the weights once for up to 8 of its tokens
  (`mvqst_K`, `mvqpst_K`, `mvq3st_K`), each token bit for bit its one-token step. The fast
  multi-token plan (GEMMs over one plane) is declined. This costs 4% of the decode speed.
- The prompt keeps the fast kernels by default (one int8 plane, f16 attention): the precise
  prompt costs 39 to 41% of the prompt speed, and no part of it alone is enough (below).
- **The precise prompt is `--prefill-gemm exact`** (the engine's and the server's
  `prefill_gemm`, `OXINFER_PREFILL_GEMM=exact`; `f32` is the same here), the setting that
  selects the CPU's prompt kernels: a prefill plan of a graph with planes then runs its dense
  matmuls on the exact GEMM (`gemmi_K`: the stored integers against a row's two f16 halves),
  its routed experts on the same products grouped by expert (`gemmix_K`: `gemmi_K` over the
  tiles `gemmhx_K` takes, every quantized format), and its attention on the tensor cores with
  each operand as two f16 halves and three products where there was one (`dfattnx_D`,
  `dfattnxs_D`: 2e-6 from the definition in `cuda::tests`, where the f16 kernel is held to
  1e-3). `int8x3` and `int8x2` run every matmul on the int8 GEMMs once per plane instead
  (three planes: the same texts, slower; two: not enough); `fast`, `int8` and no setting are
  the fast prompt. With the precise prompt CUDA gives the CPU's text in all seven.

| CUDA, 7 texts of 200 tokens | texts that are the CPU's (parting at step) | mean KL of a step from the float pass | logits from it, mean over the steps | pp512 | pp4096 | tg128 |
|---|---|---|---|---:|---:|---:|
| the CPU itself (three planes, the routed prompt kernels) | | 3.0e-10 to 1.0e-9; 2.5e-4 and 1.5e-3 on two | 0.0003 to 0.0014; 0.20 and 0.63 | | | |
| before: one plane everywhere (`OXINFER_CUDA_ACT_PLANES=1` now) | 1 (24, 11, 78, 9, 49, 11) | 8.2e-4 to 2.6e-2 | 0.9 to 1.8 | 1943 to 1964 | 2322 to 2343 | 60.6 to 60.7 |
| **default: three planes in the steps, the fast prompt** | 3 (78, 13, 52, 11), two of them prompts too short for a prefill plan | 5.2e-10, 2.5e-4; 8.3e-4 to 1.2e-2 on five | 0.0003, 0.20; 1.1 to 1.5 | 1944 to 1973 | 2307 to 2351 | 58.4 |
| **`--prefill-gemm exact`: the precise prompt** | **7** | **the CPU's: 3.1e-10 to 1.0e-9; 2.5e-4 and 1.5e-3** | **0.0003 to 0.0014; 0.20 and 0.63** | 1143 to 1149 | 1426 to 1429 | 58.4 to 58.5 |
| `--prefill-gemm int8x3` | 7 | the CPU's | the CPU's | 816 | 994 | |
| `--prefill-gemm int8x2` | 4 (76, 45, 11) | 2.1e-9 to 5.7e-3 | 0.0004 to 0.92 | 1139 | 1359 | |
| every product exact (`OXINFER_METAL_MMA=0`) | 7 | the CPU's | the CPU's | 356 | 337 | 51.4 |

(`parity_bench ... device=cuda lookup=0 draft=none mtp=0`, best of 3 runs; the first three
rows three rounds in turn at load 2 to 6, as ranges, the others one round. The two texts the
CPU itself has 2.5e-4 and 1.5e-3 from the float pass are near ties in the float pass's own
routing: the precise prompt lands on the CPU's side of them, to the same three digits of KL.)

The precise prompt, part by part (`--prefill-gemm exact` with one part back on the fast
kernels through the switch named, the steps in three planes throughout; one round):

| a prefill plan with | texts that are the CPU's | mean KL of a step, the long prompt's text | pp512 | pp4096 |
|---|---|---|---:|---:|
| everything precise (`exact`) | 7 | 1.5e-3 (the CPU's) | 1158 | 1432 |
| the dense matmuls on one int8 plane (`OXINFER_CUDA_PLANES_DENSE=fast`) | 3 (86, 9, 52, 22) | 1.3e-2 | 1016 | 1357 |
| the experts on one int8 plane (`OXINFER_CUDA_PLANES_EXPERTS=1`) | 3 (78, 9, 52, 17) | 1.1e-2 | 1408 | 1611 |
| the attention on f16 (`OXINFER_CUDA_PLANES_ATTN=f16`) | 6 (17) | 7.5e-3 | 857 | 1154 |
| the experts on two int8 planes (`OXINFER_CUDA_PLANES_EXPERTS=2`) | 6 (11) | 2.1e-4 | 1063 | 1329 |
| only the attention precise, every matmul fast | 3 (86, 9, 52, 11) | | 1884 | 2112 |
| precise in the first half of the plan's ops only (`OXINFER_CUDA_PLANES_OPS=0-50`) | 3 (86, 76, 145, 11) | 1.6e-3 | 1178 | 1476 |
| precise in the second half only (`50-100`) | 3 (86, 9, 52, 11) | | 1164 | 1468 |
| precise in the last 15% only (`85-100`) | 3 (86, 9, 52, 11) | | 1560 | 1848 |
| precise in the first 15% only (`0-15`) | 3 (86, 8, 52, 11) | | 1605 | 1882 |

(The rows with a part on int8 planes or f16 attention ran with the experts on the int8 GEMM
three times, before `gemmix_K`: their speeds are against 861 and 1144, not 1158 and 1432.)
Every part is needed: one plane in the dense matmuls or in the experts gives the texts of the
fast prompt, f16 attention or two planes in the experts lose the long prompt, and no half or
end of the layers carries it. So there is no cheap configuration, and what the precise prompt
costs is its arithmetic: a 2048-token step goes from 820 to 1358 ms, the dense matmuls 236 to
573 (two f16 products per stored integer where the int8 GEMM has one int8 product), the
grouped experts 244 to 427 (785 on the int8 GEMM three times, which is what `gemmix_K`
replaced: the step was 1713 ms, pp4096 1144), the attention 13 to 25. What could still lower
it: `gemmi_K` splits each row into its halves again for every tile of outputs and unpacks the
weights once per 64 rows (the int8 GEMM's tiles are 256 rows); neither would bring the cost
under a quarter.

Decode: 4% for the planes (61 -> 58.4 tok/s: the three planes share a block's unpacking, and
the matvecs are bound by reading the weights), where f32 matvecs cost 15%
(`OXINFER_CUDA_PLANES_MV=f32`: 51.7). MTP's rounds cost 10% (87.5 -> 78.7 with `mtp=1`): a
verification pass still reads the dense weights once, and its experts token by token as
before.

ISTA-DASLab's GSQ-RCO `:IQ2_S` (four of the prompts, 200 tokens; its experts are IQ2_S, which
has the int8 matvecs and no int8 GEMM, so its grouped experts run on the f16 GEMM in the fast
prompt and on `gemmix_K` in the precise one; a first version ran them token by token on the
plane matvecs, 635 and 629 tok/s, which is why `gemmix_K` covers every quantized format):

| CUDA, GSQ-RCO IQ2_S, 4 texts | texts that are the CPU's (parting at step) | pp512 | pp4096 | tg64 |
|---|---|---:|---:|---:|
| one plane everywhere (before) | 0 (128, 151, 16, 15) | 1718 | 2120 | 77.7 |
| default: three planes in the steps, the fast prompt | 0 (128, 69, 16, 15) | 1716 | 2121 | 74.0 |
| `--prefill-gemm exact` | 3 (170; every product exact parts there too) | 1113 | 1374 | 73.5 |

`tests/cuda_qwen4.rs` (`OXINFER_TEST_QWEN4`: the GGUF's path) holds the device's logits to the
CPU's with the precise prompt selected: over a 17-token prompt and 44 steps 0.0003 apart on
the median step (1.17 with one plane), and after a 136-token prompt, which takes a prefill
plan, 0.0003.

Graphs without planes are unchanged. On the same build, against master built on the machine:
Qwen3.8-27B UD-Q4_K_M gives master's logits bit for bit
(three prompts of 100 tokens), Inkling-2-Mini AD-Q4_K master's figures against the CPU (`inkling2_cuda_check`: prefill mean KL 4.2e-11, decode 1.9e-10, the same top token at 600 of 600 and 100 of 100 positions).

Not done: llama.cpp as a second reference (the CPU's float pass was the reference throughout)
and a per-layer count of the routes that differ (the switches gave the attribution).

**The precise prompt by length, and the exact sweeps as a prompt kernel (December 17).** The
same file on the same kind of machine a day later, `parity_bench MODEL pp=100,1000,8000 tg=0
reps=3 device=cuda lookup=0 draft=none mtp=0`, best of 3, two rounds in turn:

| prompt tokens | 100 | 1,000 | 8,000 |
|---|---:|---:|---:|
| the fast prompt (default), tok/s | 802 and 801 | 2185 and 2185 | 2220 and 2226 |
| `--prefill-gemm exact` | 439 and 434 | 1315 and 1319 | 1360 and 1354 |
| what the precise prompt costs | 45% | 40% | 39% |

No length is within the 10 to 15% a default may cost, so the prompt stays fast unless asked.
Whether the decode steps' exact kernels could read a prompt instead was measured too: a pass
of up to 8 tokens runs on the int8 matvecs' sweeps (`mvqst_K` and the experts' `mvxqp_K`: the
weights read once for the pass, each token its one-token step's bits), so a prompt fed in
passes of 8 is exact by construction. 1,000 tokens that way take 6.39 s, **157 tok/s** (89 in
passes of 4; both end on the same logits, bit for bit), against 2150 tok/s in one pass on the
fast prompt and 1315 on the precise one: an eighth of the precise prompt. The sweeps multiply
with `dp4a` at 0.6 to 0.7 G weight products a millisecond
([above](#a-batched-step-per-op-and-as-a-graph-december-16-later)), a token is 3.2 G of them
in three planes, and the prompt's GEMMs run the same products on the tensor cores: reading
the weights once, which is what the sweeps bought the steps, is not what a prompt lacks. The
precise prompt (`gemmi_K`, `gemmix_K`) is the device-side exact kernel, and its cost is its
arithmetic, as measured part by part above.

#### Two Qwen4-35B-A3B GGUFs on a DGX Spark (December 21)

On the released weights at `8f0d2779`, `parity_bench` gave these median
rates in tokens/s over three warm runs (`ci` profile, GB10, `device=cuda
lookup=0 draft=none mtp=0`). Decode follows a short prompt.

| GGUF | 512 prompt tokens | 2,048 | 4,096 | 128 decode tokens |
|---|---:|---:|---:|---:|
| Unsloth UD-Q4_K_M | 1,954 | 2,320 | 2,316 | 55.9 |
| GSQ-RCO IQ2_S | 1,689 | 2,152 | 2,102 | 72.4 |

CUDA used the GGUF expert kernels in all 40 layers. Both files passed
`qwen4_gguf_multi_token_passes_and_rewinds`. In the separate precise prompt
check, the largest absolute logit difference from the CPU had a median of
0.0003 and 0.0004 respectively over the last position of a 136-token prompt
and the next 12 steps.

### Concurrent requests on CUDA (December 16)

The server batches the next tokens of the requests decoding at once into one pass
([server](server.md#concurrent-requests)). Qwen4 was left out of it on every backend:
`QwenModel::forward_batch` sent every model with Qwen4's session state (the `qwen4exp` graph:
Qwen4-35B-A3B in every packaging, the looped model, Qwen4-Exp) to one step per session, on a
device and on the CPU, although the CUDA plan's batched rows (`DecodePlan::step_rows`) already
ran every op of the graph. Shown by running it on one DGX Spark (GB10, the `ci` profile,
`examples/rows_bench`, sessions of 137 tokens, ms a step and tok/s of all the rows together):

| | 1 row | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| UD-Q4_K_M, before | 17.4 (57.3) | 34.0 (58.9) | 82.1 (48.7) | 167.9 (47.7) |
| UD-Q4_K_M, after | 17.8 (56.2) | **26.5 (75.5)** | **36.9 (108.5)** | **57.9 (138.1)** |
| GSQ-RCO `:IQ2_S`, before | 14.2 (70.3) | 28.3 (70.7) | 67.3 (59.4) | 141.8 (56.4) |
| GSQ-RCO `:IQ2_S`, after | 14.2 (70.6) | **21.9 (91.5)** | **31.5 (127.0)** | **50.7 (157.7)** |

(A second round of UD-Q4_K_M: 17.7 / 34.1 / 80.1 / 159.8 before, 17.8 / 26.7 / 37.5 / 58.0
after.) Before, two sessions cost two steps, and four or more cost more than that: the
one-token plan keeps two CUDA graphs (a graph is recorded for one session's device buffers),
so with more sessions in turn the steps launched their ops one by one, 20.6 ms instead of
17.8 (`OXINFER_CUDA_GRAPH=0` on one session gives the 20.6).

**What a batched step is.** One step of the multi-token plan (the one a speculative
verification of up to 8 tokens runs on, exact, in the routed model's three int8 planes: a
fast plan is declined for a graph with planes) whose rows are the sessions' tokens
(`QwenModel::exp_gpu_step_rows`, `CudaPlan::step_rows_impl`):

- a row's inputs are its one-token step's: its token's embedding, its n-gram rows (looked up
  on the host from its own session's tokens), the RoPE rows of its position and of the first
  position of the block it ends, its indexer's keys pooled up to its position;
- the matvecs sweep the weights once for all the rows (`mvqst_K` and the like), each row's
  routed experts run as its one-token launch runs them, and the norms, mixes, routers and the
  n-gram gate take all the rows in one launch, each row's arithmetic its one-token launch's;
- the ops on a session's state run for each row on that session's device copies, at its own
  position, with the one-token kernels: the n-gram block's convolution, the Gated DeltaNet
  convolutions and delta rules (on the host's states in place here), QSA's key into the
  indexer's cache, the block scores and their selection, the sparse attention over the blocks
  selected;
- each row's residual streams come back too (`DecodePlan::step_rows_capture`): a session
  is left as its own step leaves it, the streams an MTP head would read next included (the
  server does not yet mix MTP rounds and rows, below; the test holds them to the one-token
  step's), and each session's pooled keys are made again on the host, as after its own step.

**Each row is its session's one-token step, bit for bit.** `tests/cuda_qwen4.rs`,
`qwen4_batched_rows_match_one_token_steps`: the tiny Qwen4 and its looped form (six layers,
three of them three times, LoopCD-Hidden on), bf16, Q8 and Q4 weights, six sessions of 3 to
130 tokens (two short of the indexer's budget, four attending sparsely, one across an EOS), 13
batched steps of two to six of them, then one-token steps on the sessions the rows advanced:
the logits and the residual streams equal the one-token device steps' bits at every step, and
the device took all 13 steps as rows (`QwenModel::gpu_row_steps`). On the real weights,
`ROWS_CHECK=1 rows_bench` (every batched row against a one-token step of a clone of its
session, 26 steps): UD-Q4_K_M and `:IQ2_S` at 2, 4 and 8 rows, 0 of 364 tokens differ each,
the largest logit difference 0, the mean KL 0; and with sessions of 3000 tokens, where the
attention reads the blocks QSA selects, 0 of 28 and of 112 tokens at 2 and 8 rows, difference 0
(steps of 18.4 / 28.4 / 40.4 / 64.7 ms at 1, 2, 4 and 8 rows there, 18.4 / 36.8 / 85.9 / 172.3
before).

**Through the server** (`oxinfer serve --parallel 8 --prompt-cache none --preload --model
m=FILE,device=cuda`, a server of our own on the machine; eight chat prompts of 34 to 41
tokens, reasoning off, greedy, 160 tokens each, streamed; a fresh server for each line; "each"
is a stream's rate from its first token to its last, the mean over the streams, "all" every
token after the requests' first ones over the time from the first of them to the last token;
the one-request line is the eight prompts one after the other):

| | requests at once | before: each / all | after: each / all | replies that are the request's alone, before / after |
|---|---:|---:|---:|---|
| UD-Q4_K_M | 1 | 54.0 | 57.3 | |
| | 2 | 27.8 / 54.7 | **34.0 / 66.9** | 2 of 2 / 2 of 2 |
| | 4 | 12.1 / 47.2 | **24.4 / 92.9** | 4 of 4 / 4 of 4 |
| | 8 | 5.9 / 45.5 | **15.1 / 112.2** | 8 of 8 / 8 of 8 |
| GSQ-RCO `:IQ2_S` | 1 | 66.0 | 70.9 | |
| | 2 | 34.7 / 68.0 | **41.0 / 80.1** | 2 of 2 / 2 of 2 |
| | 4 | 14.7 / 57.2 | **28.5 / 108.8** | 4 of 4 / 4 of 4 |
| | 8 | 7.1 / 54.3 | **17.3 / 129.1** | 8 of 8 / 8 of 8 |
| UD-Q4_K_M, [looped](looped-qwen4.md) at depth 3 | 1 | 32.6 | 32.4 | |
| | 2 | 15.8 / 31.1 | **19.6 / 38.5** | 2 of 2 / 2 of 2 |
| | 4 | 6.8 / 26.8 | **14.0 / 53.3** | 4 of 4 / 4 of 4 |
| | 8 | 3.3 / 25.7 | **8.5 / 63.5** | 8 of 8 / 8 of 8 |

(The one-request lines run the same code before and after: the machine's load, 1 to 4 from
another session's jobs, is their difference. The looped model is the release's adapter,
`loop=ckpt_best.safetensors`, over the same file.)
`OXINFER_BATCH_TRACE=1` on the "after" servers: no step declined; a step of 8 rows ran in
63.2 ms (the median of 153; `:IQ2_S` 53.8), against 57.9 and 50.7 in `rows_bench`. A request
that others join and leave keeps its reply: one of 320 tokens with two of 40 tokens starting
1 s and 2 s after it gave the 320 tokens it gets alone.

**A request alone** (the eight prompts, 160 tokens, the "after" build; the same texts in all
three, and the "before" build's): with the defaults 57.3 tok/s (54.2 to 66.0; Qwen4 has no
draft by default and its MTP layer is not on by default: prompt lookup and greedy passes
chained on the device); plain (`mtp=0,lookup=0,draft=none,gpu_chain=0`) 56.6 (56.3 to 56.8);
`mtp=1` 64.2 (54.1 to 80.5).

**Where a batched step's time goes, and what is left.**

- A row past the first costs 5.7 ms of UD-Q4_K_M's step (5.2 of `:IQ2_S`'s), about what a
  token's routed experts take alone (5.4 ms, above): the dense weights are read once for the
  rows, but each row reads its own 8 experts of 256 per layer, one row after the other's in
  the int8 planes' kernels (a grid row per token, which is what keeps a row's bits). Rows
  choosing the same expert still read it once each: grouping them by expert, as the prompt's
  `gemmix_K` does, was not done for the steps (measured per op and tried since: it does not
  pay, [below](#a-batched-step-per-op-and-as-a-graph-december-16-later)).
- A batched step was not a CUDA graph: its launches went one by one, which costs a one-token
  step 2.8 ms (20.6 against 17.8, above) and a step of rows at least that. Done since
  ([below](#a-batched-step-per-op-and-as-a-graph-december-16-later)).
- With `mtp=1` (not the default) nothing is batched, before or after: the MTP decoder's
  requests take turns, 62 to 70 tok/s in all at 2, 4 and 8 requests with first tokens up to
  19 s late (the trace shows no batched step). That is the server's scheduling of MTP
  decoders, not a kernel's.
- Metal: its `step_rows` declines a plan with QSA's ops (`MOp::QsaKey`, the scores, the
  top-k, the selected attention), so Qwen4's requests take turns there as before; the CPU's
  batched pass (`forward_hidden_batch`) does not take Qwen4 either. Neither was run here.
  Both batch since December 17
  ([below](#concurrent-requests-on-metal-and-on-the-cpu-december-17)).
- LookAtMyQuant packs (one-token plans of their own, experts read from storage) and streamed
  weights take turns, as before.

Not run: a discrete card (the RTX PRO 6000 is a live server, and no Qwen4 file fits the 16
GB RTX 5080: GSQ-RCO `:IQ2_S` is 13.4 GB of weights for 13.5 GB free. The code path is the
same multi-token plan, without the Spark's in-place recurrent states: Qwen3.5 ran it on that
card on December 17, where a batched step's copies of the states to the host were half of
it and now run under the step's later layers,
[server.md](server.md#concurrent-requests-on-cuda-a-discrete-card-rtx-5080-16-gb)), Metal, the bf16 and FP8
releases, Qwen4-Exp's own checkpoint, images in concurrent requests (a row takes its
session's image positions as its one-token step does; not exercised), more than 8 requests
(`max_batch` is 8: a ninth row is a second step).

### Concurrent requests on Metal and on the CPU (December 17)

**Metal.** `MetalPlan::step_rows` takes Qwen4's plan since December 17
(`step_rows_capture`): until then it declined every plan with QSA's ops and the requests took
turns (`OXINFER_BATCH_TRACE`: "the Qwen4 device plan did not take 8 rows", an 8-row turn
75.9 ms). The matvecs and the routed experts run over all the rows with the exact
multi-token kernels; each row's indexer key is written at its own position into its
session's key cache, its block scores go to rows of the score region (rows past the budget
only; those short of it attend to everything), the top blocks are selected per row, and its
sparse attention reads its own selection list; the Gated DeltaNet convolutions and rules and
the n-gram block's convolution run per row on its session's states, as on CUDA. A row is
its session's one-token step bit for bit: `tests/qwen4_metal_rows.rs` (the tiny Qwen4 and
its looped form, bf16, Q8 and Q4, six sessions of 3 to 130 positions, 25 steps of changing
sets, the logits and the residual streams the MTP head reads; also with
`OXINFER_METAL_TUNE=m5`), and on the real weights `ROWS_CHECK=1 rows_bench` (UD-Q4_K_M):
0 of 56 / 112 / 224 tokens differ at 2 / 4 / 8 rows after 137 tokens, 0 of 32 and 0 of 128
at 2 and 8 rows after 3,000, the largest logit difference 0.

Through `oxinfer serve` on an M3 Ultra (UD-Q4_K_M, 8 essay prompts, greedy, 160 tokens,
streaming clients started together, `--parallel 8`, three repetitions; tok/s of each request
and of all together; the user's server on the same machine was idle):

| requests | before: each | before: all | after: each | after: all | replies as alone |
|---|---|---|---|---|---|
| 1 | 105.5 to 105.8 | | 104.0 to 105.1 | | |
| 2 | 52.4 to 52.9 | 104.2 to 105.0 | 80.7 to 82.3 | 160.0 to 163.2 | 2 of 2 |
| 4 | 26.3 to 26.8 | 104.0 to 105.9 | 50.0 to 50.4 | 196.5 to 198.1 | 4 of 4 |
| 8 | 13.3 | 103.7 to 104.1 | 29.3 to 29.4 | 227.7 to 228.0 | 8 of 8 |

(The replies were those each request gets alone before as well.) A step of 1 / 2 / 4 / 8
rows takes 9.5 to 9.6 / 12.3 to 12.5 / 19.8 to 19.9 / 33.8 to 34.0 ms (`rows_bench`, three
rounds); after 3,000 tokens 10.3 / 13.5 / 21.3 / 37.4 ms. What an 8-row step spends
(`OXINFER_PF_PROFILE=1`, each op its own command buffer, 36.7 ms a step): the routed experts
10.7 ms, the 8192x2048 matvecs 5.8, 2048x4096 2.9, 256x8192 2.4, 4096x2048 2.3, the head
(248320x2048) 2.2, 8192x256 2.1, 4x8192 1.4, QSA's scores 1.4 (most of it the profile's
command buffers), the hyper-connections' writes and norms 0.7, the attention 0.3, the keys
0.1: the weights' kernels, not the ops on the sessions' states.

**Metal update, December 21.** With eight sessions on an M3 Ultra, UD-Q4_K_M rose
from 233 to 255 tokens/s in aggregate. Two changes keep the order of the sums.
For 2–8 tokens, the 8192 × 2048 and 4096 × 2048 Q8_0 projections use two
SIMD-groups per output row. The other two groups only added zeros. The routed
experts' 512-column down projections use 16 lanes per row, so a SIMD-group
computes two rows. Both changes target M3-class GPUs.

The table gives milliseconds per step for the whole batch on the released weights.
Each range covers two runs in opposite build order (`65894ce3` with and without
these changes, `ci` profile). `rows_bench MODEL.gguf 96 1,2,4,8` starts each session
with 137 generated prompt IDs, warms up for two steps and averages the next 96.

| Sessions | UD-Q4_K_M before | UD-Q4_K_M after | GSQ-RCO IQ2_S before | GSQ-RCO IQ2_S after |
|---|---|---|---|---|
| 1 | 9.73–9.75 | 9.58–9.59 | 9.09–9.24 | 8.95–9.00 |
| 2 | 12.61–12.64 | 12.26–12.40 | 13.86–13.90 | 13.47–13.50 |
| 4 | 19.94–20.04 | 18.70–18.75 | 20.95–21.17 | 20.14–20.15 |
| 8 | 34.33–34.36 | 31.35–31.43 | 35.77–36.02 | 34.09–34.13 |

On each file, `ROWS_CHECK=1 rows_bench MODEL.gguf 14 2,3,4,5,6,7,8` compared
560 token positions with decoding each session alone. The largest logit
difference was zero. The prompt's last logits and those of 64 greedy steps
from `qwen_greedy_dump` matched bit for bit between builds.

**GGUF Q8_0 projections on Metal.** The exact multi-token path on M3-class
GPUs now uses SIMD-group matrices for Q8_0 where the batch is large enough.
It applies the scale after each block's dot product to keep the single-token
kernel's order of operations. The device must first pass a check of its
multiply-accumulates and reductions.

On the M3 Ultra, the 35B-A3B UD-Q4_K_M file includes 413 Q8_0 tensors.
The table gives median aggregate tokens/s for `rows_bench` in the `ci`
profile. Each session began at a different offset in `tools/bench/corpus.txt`
with 137 prompt tokens. Each setting ran twice with 32 measured steps and
twice with 64, after two warm-up steps. The runs alternated which setting
went first. The comparison disabled only Q8_0's matrix kernels with
`OXINFER_MVK_MMA=Q4_K,q4,NVFP4`.

| Sessions | Previous kernels | Q8_0 matrices enabled |
|---|---:|---:|
| 3 | 207.6 | 206.8 |
| 4 | 236.1 | 241.1 |
| 6 | 259.2 | 296.9 |
| 8 | 276.2 | 338.9 |

Across two `ROWS_CHECK=1` runs spanning two to eight sessions, all 355
token positions had the same logits as their individual steps.

**GSQ-RCO IQ2_S on Metal.** This GGUF uses IQ4_XS and Q5_K for many
dense projections, including a Q5_K output head. Batched matvecs now look
up the IQ4_XS codebook once per chunk of weights and reuse the values for
the tokens in a batch. Those integers fit exactly in half precision. The
scale, products and sums stay in float. On M3-class GPUs, the Q5_K head
uses two SIMD-groups per row for three to eight tokens. The other two
groups in the single-token kernel add zeros.

On an M3 Ultra, median aggregate tokens/s rose by 11% with eight sessions.
Each build ran four times in alternating order using the `ci` profile,
`rows_bench MODEL.gguf 64 1,2,3,4,6,8` and 137 prompt tokens per session
at different offsets in `tools/bench/corpus.txt`.

| Sessions | Before | After |
|---|---:|---:|
| 1 | 114.0 | 114.0 |
| 2 | 166.2 | 168.6 |
| 3 | 193.2 | 195.3 |
| 4 | 215.4 | 226.6 |
| 6 | 240.4 | 261.2 |
| 8 | 255.2 | 284.1 |

With `ROWS_CHECK=1` and two to eight sessions, all 350 positions
had the same logits as decoding each session separately. After 128 and
512 prompt tokens, the two builds gave matching checksums for 64 greedy
token IDs and their top-five log probabilities.

**IQ4_XS projections on SIMD-group matrices.** With four or more
tokens, M3-class GPUs that pass the exact arithmetic check now run
large IQ4_XS projections on SIMD-group matrices. Two matrix products
keep the low and high nibbles' four-term sums separate. Adding them
before scaling preserves the order of the one-token dot product.

On the same Mac with GSQ-RCO IQ2_S, median aggregate throughput rose
from 225.1 to 233.4 tokens/s at four sessions, 260.6 to 275.4 at six and
283.1 to 306.4 at eight. Each `ci` build ran four times in alternating
order with the same 137-token contexts and 64 timed steps as above.
`ROWS_CHECK=1` matched all logits at 350 positions across two through
eight sessions. After 128 and 512 prompt tokens the 48 greedy IDs
and top-five log probabilities matched the prior build bit for bit.

**Batched hyper-connection reads.** Both GGUFs store the 256-input
up projections in Q8_0. The fused read now handles up to eight tokens
per tile on the same GPUs. Its eight matrix rows cover four streams
for each of two outputs. It sums the chunks and then the streams in
the same order as the one-token kernel.

The table shows median aggregate tokens/s on the M3 Ultra. Both builds
included the IQ4_XS change and ran four times with the contexts and
timing above. At two sessions throughput stayed within 1%. On each file,
all logits matched independent sessions at 350 positions. After 128 and
512 prompt tokens, the 32 greedy IDs and top-five log probabilities
matched the earlier build.

| GGUF | Sessions | Per-token reads | Batched reads |
|---|---:|---:|---:|
| GSQ-RCO IQ2_S | 4 | 236.0 | 242.3 |
| GSQ-RCO IQ2_S | 6 | 276.0 | 288.5 |
| GSQ-RCO IQ2_S | 8 | 308.3 | 325.0 |
| UD-Q4_K_M | 4 | 245.3 | 250.6 |
| UD-Q4_K_M | 6 | 305.7 | 316.2 |
| UD-Q4_K_M | 8 | 349.8 | 366.2 |

**The CPU.** `forward_batch` takes Qwen4 on the CPU too (`QwenModel::exp_forward_rows`):
the rows are the columns of the layers' matmuls (the hyper-connections' mixes, the Gated
DeltaNet and attention projections, the routers and the experts), and each row's n-gram
block, Gated DeltaNet convolution and rule, indexer key and selection and attention run on
its own session as its one-token pass runs them. Up to 15 rows a pass on quantized weights
(7 on bf16, whose kernels keep a one-token pass's bits to there); until December 17, later,
at most 7, 8 running as two passes of 4
([what was off at 8](#eight-cpu-rows-in-one-pass-december-17-later)).
Bit for bit: lib test `qwen4_batched_rows_match_one_token_steps_cpu` (the tiny Qwen4 and
its looped form, bf16, Q8 and Q4, nine sessions of 3 to 130 positions, one across an EOS)
and `OXINFER_ROWS_CPU=1 ROWS_CHECK=1 rows_bench` on UD-Q4_K_M: 0 of 28 / 42 / 56 / 98 / 112
tokens differ at 2 / 3 / 4 / 7 / 8 rows, 0 of 32 and 0 of 64 at 4 and 8 rows after 3,000
tokens, the largest logit difference 0.

What decided it (the brief was to build it only for 15% or more at 4 requests): a pass of 4
tokens of one session, the quickest stand-in for a batched step, took 84 to 90 ms on the M3
Ultra's 32 threads where four one-token steps took 124 to 134 (`pass_bench`, `rows_bench`,
`ci` profile). The step built: 1 / 2 / 4 / 8 rows 31.7 to 36.7 / 55.4 to 55.6 / 94 to 103 /
185 to 195 ms (three rounds), 4 rows 39 to 42 tok/s in all for 29.8 one after the other; of
a 4-row step 50.5 ms are matmuls, 9.0 attention and state ops, 7.9 the head. Through
`oxinfer serve` with `device=cpu` (release build, 96 tokens, two repetitions), tok/s of all
together, before (the steps one after the other within a turn) and after:

| requests | before | after | replies as alone |
|---|---|---|---|
| 1 | 25.2 to 26.1 | 25.1 to 25.7 | |
| 2 | 40.2 to 40.4 | 42.8 to 43.9 | 2 of 2 |
| 4 | 37.8 to 40.3 | 46.0 to 46.8 | 4 of 4 |
| 8 | 35.7 to 35.8 | 46.7 to 47.6 | 8 of 8 |

The server's gain at 4 is 14 to 24%, less than the benchmark's: in the release build a turn
of two one-token steps ran in 48.3 to 48.9 ms, 24 ms a step, where a request alone got 39
ms a token (25.5 tok/s). That was two things of ours, both removed since: a lone request
now gets 24.6 to 25.3 ms a token
([performance.md](performance.md#a-lone-cpu-request-through-the-server-december-17)).
On Metal, streamed weights, LookAtMyQuant packs and sessions with interventions or image
rows take turns. The CPU now batches both [streamed weights](streaming.md)
and [LookAtMyQuant packs](lookatmyquant.md#concurrent-cpu-sessions).

Not run: the GSQ-RCO builds and the looped model's release through the server on Metal (the
looped form is in the tests), an M5 (the `m5` kernels ran on the M3 Ultra in the test), more
than 8 requests.

#### Eight CPU rows in one pass (December 17, later)

As 8 columns of one pass the UD-Q4_K_M logits were 2.2e-4 off their one-token steps', and
8 requests ran as two passes of 4. The matrices that did not keep their bits were the routed
experts'. A batched step widens the decode kernels, which compute every column as a
one-token pass does, to 15 columns for its own duration (`kernels::decode_max_scope`), and
the dense matrices follow that limit; `Experts::forward` and `forward_extra` (`src/moe.rs`)
compared the number of rows with the GEMM tile instead (8), so from 8 rows on the gate / up
and down matrices of the experts ran on the prompt's grouped GEMM, whose sums are in another
order. Nothing else was off: with the experts on `decode_rows` (the decode kernels' own
limit) 8 to 15 rows have the bits of their one-token steps, and Qwen4's CPU rows now take
the wider scope (`batch_scope`) as the other Qwen models' do. The same fault was in the
Qwen3.5 / 3.8 models with experts on the CPU (`forward_hidden_batch` at 8 rows and more: a
tiny one in Q8 had other bits than its one-token steps').

Checked: lib test `expert_rows_past_seven_match_one_token_steps` (the tiny Qwen3.5 with
experts and the tiny Qwen4; Q8, Q4 and bf16; 5, 8, 9, 12 and 15 rows; it fails with the old
comparison, as the 9-row step of `qwen4_batched_rows_match_one_token_steps_cpu` then does),
and on UD-Q4_K_M on a DGX Spark `OXINFER_ROWS_CPU=1 ROWS_CHECK=1 rows_bench`: 0 of 98 / 128
/ 144 / 192 / 240 tokens differ at 7 / 8 / 9 / 12 / 15 rows, the largest logit difference
0.

Through `oxinfer serve --parallel 8` with `device=cpu` on the DGX Spark (20 cores, the
machine's cluster server idle; streaming greedy requests of 120 tokens, the first round
after the load left out), tok/s of all together:

| requests | before (8 as 4 + 4) | after (8 as one pass) |
|---|---|---|
| 4 | 26.4 | 26.9 |
| 7 | 27.3 | 27.6 |
| 8 | 26.6, 26.6 | 28.0, 28.1 |

5% at 8 requests, and 8 are no longer slower than 7. `rows_bench` on the CPU after the
change: 4 / 7 / 8 / 12 / 15 rows 132 / 243 / 234 / 373 / 423 ms a step (best 121 / 204 /
230 / 327 / 398), 30 / 29 / 34 / 32 / 35 tok/s in all. Not run: more than 8
requests through the server, the Qwen3.5 / 3.8 models with experts on real weights.

On the M3 Ultra (December 18; `oxinfer serve --parallel 8`, `device=cpu`, 8 requests of 120
tokens at once, three rounds, the build before the change against the one after): 52.3 and
52.8 tok/s in all as 4 + 4, 53.3 and 53.5 as one pass of 8 (the first round after the load
36.8 and 44.0). 1.5%: the 24 performance cores read the weights of two passes of 4 nearly
as fast as those of one pass of 8.

### A batched step per op, and as a graph (December 16, later)

`OXINFER_CUDA_DECODE_TRACE=2` (`3`: per matvec shape) now times a batched step's ops per kind
from CUDA events, as it does a one-token step's. UD-Q4_K_M on the same Spark, `rows_bench`,
the ops of one step in ms (traced steps launch op by op and wait for each):

| | 1 row | 2 | 8 |
|---|---:|---:|---:|
| dense matvecs (353 launches) | 17.8 | 14.3 | 25.4 |
| routed experts (40) | 5.2 | 6.5 | 17.5 |
| Gated DeltaNet delta rules (30) | 0.8 | 1.0 | 5.1 |
| attention (10) | 0.5 | 0.6 | 2.3 |
| norms (336), elementwise (289), GDN convolutions (31), the rest | | | 6.9 |

At 8 rows the dense matvecs by shape: the Gated DeltaNet layers' joined projections (8192 +
4096 + 32 rows of 2048, 30 launches) 5.9 ms, the routers' and gates' 4.2, the layers' outputs
(8192 x 256, 81) 4.0, the head 3.6, 2048 x 4096 (40) 3.3. Of the experts' 17.5 ms the gate /
up pairs with their int8 rows are 8.6 ms and the down sums 5.8 (each measured with the other
left out).

**What an added row costs is arithmetic, not memory.** A token is 3.2 G weight products (2.2
G dense, 1.0 G in its 320 experts). One row alone is bound by reading the weights (17.6 ms);
eight rows run at 0.6 to 0.7 G weight-products a millisecond, the same in the dense sweeps
(which read the weights once for the rows) and in the experts. So reading a shared expert
once does not help here. It was tried: `mvxqg_K`, the int8 pairs grouped by expert across the
rows as `mvxg_K` groups the float ones, each token's bits unchanged. With `rows_bench`'s
sessions (59% as many distinct experts as slots at 8 rows) the pairs took 9.7 ms against 8.6
ungrouped; and eight chat requests through the server chose 78% as many experts as they had
slots (two: 95%), so even a free read would save a fifth of the experts' reads. Not kept.

**What changed.**

- *The step is a CUDA graph* (`CudaPlan::step_rows_impl`, `OXINFER_CUDA_ROWS_GRAPH=0`: its
  launches one by one): recorded the second time the same rows come on the same device
  buffers, replayed after. What its launches read of a row is in the plan's arena (the inputs,
  the positions, the tables of the rows' caches and states, written before the launch) or one
  of the row's device buffers, which the graph's key holds. The server hands a step its rows
  in the order the requests asked, which changes from step to step, so the rows go to the
  step in the order of their sessions' slots and their results back in the caller's: before
  that no step of 8 requests replayed a graph. Not on the fast GEMM plans (a check may
  decline their step).
- *The Gated DeltaNet convolutions and delta rules take all the rows in one launch*
  (`dgdn_conv_r`, `dgdn_rule_r`: the one-token kernels' bodies over a table of the rows'
  states; `OXINFER_CUDA_ROWS_FUSED=0`: a launch per row). The delta rules of an 8-row step:
  5.1 -> 3.8 ms.

`rows_bench`, ms a step (tok/s of all rows):

| | 1 row | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| UD-Q4_K_M, before (both switches off: 27.2 / 37.8 / 59.1) | 17.9 | 27.0 (74.2) | 40.1 (99.9) | 60.1 (133.2) |
| UD-Q4_K_M, after | 17.6 | **23.0 (87.1)** | **33.8 (118.4)** | **53.4 (149.9)** |
| sessions of 3000 tokens, after | 18.2 | 24.7 | 36.0 | 67.2 (the best step 59.1) |

A row past the first now costs 5.1 ms, 29% of a step alone (5.7 before): the floor above. The
3000-token sessions' 8-row mean was 64.7 before the change; why it is not better there was not
looked into.

Through the server (the harness of [server.md](server.md#concurrent-requests-on-cuda-the-families-on-a-dgx-spark):
eight prompts, 200 tokens, greedy; tok/s each / in all):

| requests at once | before | after |
|---:|---:|---:|
| 1 | 51.6 | 55.2 |
| 2 | 35.3 / 69.6 | **40.6 / 80.0** |
| 4 | 24.7 / 96.1 | **28.1 / 108.9** |
| 8 | 15.1 / 114.4 | **16.2 / 123.4** |

Every reply is the one its request gets alone, before and after. The server's steps (the
median of `OXINFER_BATCH_TRACE=1`): 24.0 ms at 2 rows, 34.3 at 4, 58.8 at 8 (61.2 before). At
8 requests the server's step stays 5 ms over `rows_bench`'s: chat requests share fewer
experts than its sessions, which is no cost in these kernels, so the difference is not
explained.

**Each row is still its one-token step, bit for bit.** `qwen4_batched_rows_match_one_token_steps`
now also runs the same four sessions for five steps (their graph recorded at the second,
replayed after), another set, one-token steps of two of the four, the four again, and every
other step with the rows in the opposite order: 21 batched steps, 30 graphs recorded over its
six models. `cuda::tests::ggml_plans_match_single_token_steps` (eight sequences with
recurrent states for 17 batched steps) passes on the graphs and the fused kernels. On the
real weights `ROWS_CHECK=1 rows_bench`: 0 of 364 tokens differ at 2, 4 and 8 rows, 0 of 140 at
2 and 8 rows with sessions of 3000 tokens.

Left: an exact step on the tensor cores (an int8 GEMM whose per-block integer sums and float
order are the one-token kernel's) is what would take a row's cost under the arithmetic floor
(looked at again on December 17 and not built: it could take back the dense sweeps' 7.6 ms
and part of the expert pairs' 8.6 of an 8-row step, a fifth of it at most, since one plane's
dp4a sweep already costs the read of the weights:
[performance](performance.md#dgx-spark-cuda-exact-rows-december-17));
the looped model and `:IQ2_S` were not measured again; a discrete card was not run.

### Smaller CUDA tiles for lightly used experts (December 21)

For a 512-token prompt, 8 choices per token across 256 experts give 16 rows per expert
on average. The grouped int8 GEMM (`gemmqx_K`) used to process 64 rows even for an expert
with a handful of tokens. It now uses a 32-row tile for up to 32 entries, including the last
entries of a larger group. The two tile sizes read the same weights and sum each row in the
same order. For GGUF formats with 256-value superblocks, every group of eight 32-value steps
is complete. The kernels can skip checking how many steps remain.

One DGX Spark (GB10), UD-Q4_K_M, `ci` profile, `parity_bench` with
`pp=160,512,2048 tg=0 reps=5 device=cuda lookup=0 draft=none mtp=0`.
Each number is the median of five warm passes in tokens/s. Two rounds ran in opposite orders.

| Prompt tokens | Before (`65894ce3`) | Smaller tiles and whole superblocks |
|---:|---:|---:|
| 160 | 1105 / 1116 | 1167 / 1161 |
| 512 | 1965 / 1981 | 2037 / 2032 |
| 2048 | 2405 / 2410 | 2460 / 2449 |

With `pf_check` on the same corpus, 32 greedy tokens and their top 20 log probabilities
matched byte for byte after prompts of 160, 512 and 2100 tokens. The CUDA test
`ggml_experts_match_definition` also checks a group of 65 identical rows against
the same rows split into groups of 32 and 33.

### CUDA Gated DeltaNet on the DGX Spark (December 21)

The block-per-head recurrence now has a kernel for the 128 × 128 state shape
(`dgdn_seqb_128`). This lets the compiler unroll the two sums of four partial results
at each token. Other shapes keep the general kernel. The choice between a block per
head and a warp per column stays the same.

On the same Spark and UD-Q4_K_M, after the smaller expert tiles, the 30 delta rules
took 18.9–19.3 ms for 512 prompt tokens and 84.8–86.0 ms for 2048. The specialized
kernel brought those times down to 15.5–15.8 and 75.7–77.0 ms
(`OXINFER_CUDA_DECODE_TRACE=2`, three warm passes). Across the whole prompt with
tracing off, two rounds in opposite orders gave these medians of five warm passes
in tokens/s.

| Prompt tokens | General kernel | Specialized kernel |
|---:|---:|---:|
| 512 | 2036 / 2036 | 2059 / 2065 |
| 2048 | 2425 / 2448 | 2484 / 2476 |

Qwen3.8-27B UD-Q4_K_M also uses 128 × 128 states, with 48 value heads to Qwen4's 32.
One round of three warm passes gave 833 to 835 tokens/s at 512 tokens and 841 to 849
at 2048. The CUDA test `dgdn_rule_split_matches` checks the states and outputs bit
for bit. On both Qwen4 GGUFs (UD-Q4_K_M and GSQ-RCO IQ2_S) and Qwen3.8-27B,
`pf_check` matched byte for byte over 32 greedy tokens and their top 20 log probabilities
after 512 and 2100 prompt tokens.

## Images, server

The vision tower is Qwen3.5's, as in [Qwen3.8-Flash-Next](qwen-flash-next.md) (`mmproj-BF16.gguf`
from the repository's top, `clip.projector_type` `qwen3vl_merger`, fetched with the model). Given
Vermeer's "Girl with a Pearl Earring" (500 x 592 JPEG, 328 prompt tokens), the model names the
painting and the painter, from the CLI and from the server (`image_url` content part); the server
also answered a tool request with a `get_weather` call (`{"city":"Paris"}`, `finish_reason`
`tool_calls`). On the M3 Ultra, with macOS's parrot picture (512 x 512, 354 prompt tokens with
the default system prompt), Metal and the CPU both name a scarlet macaw from the CLI; `oxinfer
serve` (Metal) answered `/v1/chat/completions` with the image as an `image_url` data URL, not
streamed (289 prompt tokens, a macaw, 3.2 s) and streamed (31 chunks and `[DONE]`), a streamed
text reply, and the `get_weather` call above. From the CLI on Metal, `--think` reasoned and
then answered 25 primes below 100, and `--tools` ran its calculator (48271 x 9133, the right
product). Not compared with a reference tower (no
transformers here).

On the server a session goes back to checkpoints of its prompts (since December 17: the
recurrent layers' states and the n-gram conv state, 66 MB each for Qwen4-35B-A3B, two a
session by default, `prompt_checkpoints`; the KV caches, the indexer's keys and the n-gram
contexts are cut back). A request keeps the system prompt another conversation read, a
request sent again all but its last token, a next turn its conversation up to the last
prompt, and each reply is the one a server that held nothing gives (CUDA on a DGX Spark,
UD-Q4_K_M: next turns 2 of 2, and 6 of 6 with `mtp=1`, after 184 to 242 ms; a question after
a system prompt of 3663 tokens after 134 ms, 1.62 s before):
[the measurements](performance.md#qwen4-sessions-go-back-to-checkpoints-december-17).
A prompt pass of 2 to 31 tokens (a short message after a short reply, a question after a
system prompt the session holds) runs on the device's prompt plan as a longer one does, where
it ran on the host: 73 ms for 29 tokens against 404, a next turn of 16 to 27 tokens read
after 94 to 112 ms against 253 to 379
([the measurements](performance.md#qwen4-prompt-passes-under-32-tokens-december-17)).

### Session snapshots

Qwen4 and Qwen4-Exp can resume a [session](sessions.md) from disk. A snapshot includes
the n-gram token history and convolution state, the indexer's keys including its incomplete
last block, and the recurrent and attention states for each pass through the layers.
With MTP it also saves the draft layer's indexer and pending rows. Changing a loop adapter's
metadata or weights changes the cache key. Sessions split across machines and requests using
explicit positions cannot be saved.

On a Threadripper 9970X with 12 threads, the Qwen4-35B-A3B GSQ-RCO IQ2_S GGUF
and Q8_0 n-gram table (`--cpu --mmap`) took 80.66 s to prefill 3,016 tokens.
`examples/session_check.rs` wrote the 220.6 MB state in 171 ms and restored it in
169 ms, excluding model loading. The restored session and an independent prefill
both reproduced the original logits bit for bit for all 32 greedy steps.

The default prompt cache can write these states and input tokens to disk. Use
`--prompt-cache none` to disable automatic writes and reads. Use `--save-session FILE`
and `--load-session FILE` for explicit continuation.

Not done: CUDA on a card the weights do not
fit (16 GB: the plans are declined, decoding stays on the CPU; not run), the MLX layout, the
release's token-level anti-injection (message text tokenized with special tokens off), reasoning
efforts other than `high` / `off`, video input; on Metal, a comparison with llama.cpp (above) and
the other quants and packagings.
