# DeepSeek V4 Flash

`deepseek-ai/DeepSeek-V4-Flash` (`deepseek4.rs`; 284B parameters, 13B active, 43 layers of 4096)
follows DeepSeek's own inference code (`inference/model.py` of the checkpoint):

- Manifold-constrained hyper-connections: the residual stream is 4 copies of the hidden state.
  Before the attention and before the MoE, a projection of the RMS-scaled copies gives per-token
  weights that collapse the copies into the block's input (`pre`), spread its output back over
  them (`post`) and mix them (`comb`, a softmax made doubly stochastic by 20 Sinkhorn steps); a
  last collapse (`hc_head`) feeds the final norm.
- Attention with one shared 512-wide key-value head (the keys are the values), queries through a
  LoRA (1024) and a weightless RMS norm per head (64 heads), RoPE on the last 64 dimensions undone
  on the output at the query's position, a learned sink logit per head, and a grouped output
  projection (8 groups of 8 heads to 1024 each, then mixed). Every layer sees a window of the last
  128 raw keys; most layers add pooled keys: every 4 tokens (overlapping windows of 8, "CSA",
  with a lightning indexer of 64 heads choosing the 512 best per query) or every 128 tokens
  ("HCA", all of them), pooled by a per-channel softmax over learned gates, RMS-normed and
  rotated (YaRN, theta 160000). A pooled key becomes visible once its window is complete.
- MoE on every layer: 256 SiLU experts with clamped inputs (`swiglu_limit` 10) scored by
  `sqrt(softplus(logit))`, top 6 by score plus a selection bias, renormalized and scaled by 1.5;
  the first 3 layers take their experts from a token-id table instead (hash routing); one
  shared expert.

The reference's quantization-aware-training simulations (FP8 rounding of the cached keys, FP4 of
the indexer, the Hadamard rotation in front of them) are left out, as transformers and llama.cpp
do. Decoding keeps per layer the last 128 + 64 raw keys (the 64 for speculative rollback), the
pooled keys and the rows of the windows still pooling: about 14 KB per token of context (f32)
instead of the 88 KB a full key cache would take.

Checkpoints: llama.cpp GGUF files (`deepseek4`, split or not; unsloth's are tested, including
their two MXFP4 tensors: MXFP4 is a GGUF type here now, with NEON and Metal kernels) and float
safetensors in DeepSeek's naming (`layers.N.attn.wq_a.weight`, as the tiny test checkpoints).
The official release's FP8 / FP4 safetensors are not read (no zero-copy layout for their packed
FP4 experts yet): use a GGUF. The chat format is DeepSeek's `encoding_dsv4.py` (byte-identical
prompts, checked with tools and in both modes): `<｜begin▁of▁sentence｜>` and the system prompt,
`<｜User｜>...<｜Assistant｜>` then `</think>` (chat) or `<think>` (`--think`, the reasoning shown
dimmed), DSML tool calls (`<｜DSML｜tool_calls>` blocks, `--tools`) with results returned as
`<tool_result>` blocks of a user turn. A whole conversation (`Engine::chat`, the servers' chat
endpoints) is rendered as `encode_messages` renders it: in thinking mode the turns before the
last user message are closed (`<｜Assistant｜></think>reply`) and their reasoning dropped, the
later ones are `<think>reasoning</think>reply` with the reasoning the client sent back (empty
when it sent none), and with tools declared every turn keeps its reasoning; tool results and
consecutive user messages are one user message, a round's results in the order of its calls;
array, object and number arguments of a call are written as the encoder's `to_json` writes
them (`[1, 2]`, `{"a": 1.5}`, `1e-05`); `--reasoning-effort max` (`reasoning_effort`) puts the
encoder's instruction in front. The encoder's other inputs are taken as for V4.1
([below](#reminders-tasks-response-format-and-kept-reasoning)): `latest_reminder` messages,
a message's task, the response format in the system prompt and `drop_thinking`. Checked
against `encoding_dsv4.py`: the same text for 79 conversations
(`chat::tests::deepseek4_text_matches_encoder`; the fixture is `tools/deepseek41_tokens.py`'s).
Not rendered: the `developer` role as the encoder writes it (the servers take it as a system
message); system messages among the others are joined into the system prompt (V4 has no
token for them). V4 has no images, so a tool result with one is refused.

[Runtime interventions](interventions.md#runtime-interventions-neuron-edits-steering-abliteration-sae-features)
work on this family: neuron edits of the shared and routed experts, steering, ablation, SAE
features, capture and `--make-direction`. The residual stream is the 4 hyper-connection copies,
and "the residual at layer N" is defined as their mean (what the DSpark draft reads too): hooks
read the mean and write to every copy. That section gives the exact hook points and the
agreement with PyTorch hooks, measured on the tiny random checkpoint (the real model was not
run with interventions).

```sh
# unsloth's 97 GB UD-Q2_K_XL on a 128 GB Mac (streamed: more than 60% of RAM)
./target/release/oxinfer --model unsloth/DeepSeek-V4-Flash-GGUF:UD-Q2_K_XL -p "Why is the sky blue?"
./target/release/oxinfer --model ~/.cache/oxinfer/hub/unsloth--DeepSeek-V4-Flash-GGUF/UD-Q2_K_XL --think \
    -p "How many prime numbers are there below 100?"
./target/release/oxinfer --model ~/.cache/oxinfer/hub/unsloth--DeepSeek-V4-Flash-GGUF/UD-Q2_K_XL --tools \
    -p "Use the calculator: what is 1234.5 * 6789 - 2^20?"
```

As Mistral Large 4, a checkpoint larger than 60% of RAM streams by default with a page-cache
budget of 70% of RAM (`--no-stream` / `stream=off` for plain demand paging). For UD-Q2_K_XL the
6.5 GB of dense weights stay resident and the 90 GB of routed experts are read as they are
routed; a decoded token reads 8.6 GB (5.6 GB of it attention weights, Q8_0 in this quant). Prefill
runs the expert GEMMs on the GPU's matrix units over the experts the chunk routes to (wrapped per
call, nothing pinned).

Agreement. DeepSeek's `inference/model.py`, run in float32 with its TileLang kernels replaced by
PyTorch (`tools/ref_deepseek4.py`), on tiny random checkpoints in DeepSeek's layout with every
feature (hash layers, window-only, CSA with a top-8 indexer so most queries are sparse, HCA with
a rate of 16 so a 300-token prompt has many pooled keys, a 16-token window, YaRN, clamped experts;
`tools/deepseek4_tiny.py`, compared by `examples/deepseek4_check.rs`):

| check (bf16 weights) | prefill: max logit diff / mean KL | 16 greedy decode steps |
|---|---|---|
| 60 tokens | 5.7e-5 / 2.9e-11 (60/60 top-1) | 3.8e-5 / 1.6e-11 |
| 300 tokens | 7.7e-5 / 3.0e-11 (300/300) | 3.0e-5 / 1.2e-11 |
| 300 tokens in chunks of 7, of 64 | 6.0e-5, 7.7e-5 | 3.1e-5, 3.0e-5 |

(The reference's own prefill and token-by-token decode agree only when the indexer has no exact
ties: with 4 indexer heads, keys whose every head score is negative tie at 0 and `topk` breaks
the tie differently for different lengths, so the tiny checkpoints use 16.) transformers'
`DeepseekV4ForCausalLM` gives the same prefill logits as the reference (5e-5).

On the real UD-Q2_K_XL against llama.cpp (its master, CPU) on the same file: the same next token
on every prompt tried, top-20 overlap 18/20, 17/20 and 20/20 (a 2550-token prompt, where the
indexer chooses), log-probabilities of the top 5 within 0.31-0.39; greedy continuations identical
for 48/48 tokens (a chat answer with code), 32/32 (a 1978-token prompt) and 31/32 (2550 tokens),
and for 30 tokens of a 7-token raw prompt before a near-tie ("twin brothers who were raised" /
"twin brothers raised"). Layer 0's attention matches llama.cpp to 4 digits per head; the two
quantize the activations to int8 differently, which moves the results a little more than on
Mistral Large 4.

Speed on the M5 Max (128 GB; other jobs kept the load average at 9-20 throughout, so these vary
by +-20%), UD-Q2_K_XL, streaming with the default budget:

| | prefill | decode |
|---|---|---|
| oxinfer, Metal | 64 tok/s (2550-token prompt), 5.5 tok/s (15 tokens) | 6-10 tok/s plain, 8-10 with DSpark; 8-10 after a 16k-token prompt |
| llama.cpp master, CPU (`-ngl 0`, mmap), same file | 47 tok/s (2550 tokens, warm) | 1.6-2.2 tok/s |

Decoding skips work whose result is known (lossless, bit-identical logits): a pooled key is
computed only when a token completes its window (3 tokens in 4 add only their projected rows, as
DeepSeek's code does), and the lightning indexer's query projection and scoring run only once a
query sees more than 512 pooled keys (about 2048 tokens; before that every key is selected). The
indexer's scoring of one query is spread over all threads (it was one task per query, on one
thread), and attention takes the shared-row kernel described under
[Performance](performance.md#performance): the 64 heads share one 512-wide key-value head, so each key is read
once per phase instead of once per head. Before / after on the same file: 8.1-9.3 / 9.9-10.0
tok/s after an 857-token prompt, 6.5-7.9 / 8.3-8.8 after 4191, 5.4-6.5 / 8.2-10.3 after 16076.

## DSpark speculative decoding for DeepSeek V4

`deepseek-ai/DeepSeek-V4-Flash-DSpark` is the same model with three DSpark stages (`mtp.0..2`,
shards 46-48 of the repository, 10.9 GB). llama.cpp's converter turns them into a `dflash` GGUF
(`convert_hf_to_gguf.py DIR --dspark --target-model-dir DIR`, with a folder holding only those
shards; MXFP4 experts, Q8_0 for the FP8 weights, 10.9 GB); named `dspark*.gguf` beside the model's
folder it is used by default, as for Mistral Large 4. The draft (`dspark.rs` with
`deepseek4::Ds4Draft`):

- Context: the target's residual (mean of its 4 copies) after layers 40, 41 and 42, concatenated,
  projected and RMS-normed; each stage turns it into a key of its own 128-position window.
- Block: the last committed token and 4 noise tokens (`dspark_noise_token_id`) at the next
  positions, through three full DeepSeek V4 blocks (hyper-connections, MoE with 256 experts,
  window-only attention to the context window and to the whole block, without a mask), the
  draft's own `hc_head` and norm, the target's head; slot `i` predicts the token `i + 1` after
  the anchor. The block always holds its 5 slots (the attention has no mask), whatever the number
  of drafts used.
- A Markov head adds `markov_w2 markov_w1[previous token]` to each slot's logits, chained on the
  drafted tokens.

Agreement: `tools/ref_dspark_ds4.py` runs the stages of DeepSeek's DSpark `inference/model.py`
in float32 (FP8 / FP4 weights dequantized as used) on the target features oxinfer dumps
(`examples/dspark_check.rs`, which takes DeepSeek V4 too). A tiny random draft
(`deepseek4_tiny.py --dspark --bf16`, written as GGUF by `tools/dspark_ds4_gguf.py`) matches to 8e-7
relative on all 5 slots (KL 1e-11); the real converted draft on the real target's features to
6-10e-3 relative (Q8_0 requantization of the FP8 weights, int8 activations), KL under 2e-3, the
same 5 drafts. Greedy output with DSpark is the plain greedy output (128 tokens, checked;
verification passes are bit-identical to one-token forwards, `OXINFER_CHECK_SPEC=1`).

No repository ships this draft beside a V4 GGUF (`unsloth/DeepSeek-V4-Flash-GGUF` has none in
its December 2026 listing: the file is one's own conversion of the 10.9 GB of stages), so
nothing is fetched with a V4 model. `sakamakismile/DeepSeek-V4-Flash-DSpark-support-ds4-GGUF`
(5.99 GB) is not such a file: its header is the ds4 engine's own layout
(`general.architecture = deepseek4-dspark`, tensors named `mtp.N.*`, five `dspark.*` keys and
none of the stages' settings, the experts requantized to IQ2_XXS and Q2_K), which the loader
does not read (the header alone was fetched). The default-draft path with the real weights is
measured [on a DGX Spark](#on-a-dgx-spark-the-real-draft-with-ud-iq1_s) below.

Acceptance and speed (greedy, 128 tokens, `--no-system --threads 12`, three alternated rounds
each, under the load above; tokens per verification pass and drafts accepted in parentheses):

| prompt | plain | 3 drafts, cutoff 0.85 (default) | 3 drafts, no cutoff | 5 drafts, no cutoff |
|---|---|---|---|---|
| "why is the sky blue" | 8.0 tok/s | 8.6 (2.35, 87%) | 8.7 (2.89, 64%) | 7.7 (3.34, 49%) |
| a Python function | 7.1 | 8.3 (3.02, 96%) | 7.7 (3.53, 88%) | 8.3 (4.54, 75%) |

A draft pass takes 15-35 ms. A verification pass of 4 tokens costs about 2.5 times a plain step
(320 ms against 125): the dense attention weights are read once, but every token adds its routed
experts, and with this quant's experts only partly in the page cache (25-30% of the time is spent
waiting on storage) those reads dominate, as on Mistral Large 4. Full blocks of 5 accept more per
pass but lose. `--spec-draft-n-max` (at most 5), `--spec-draft-p-min`, `--no-draft` and the engine /
C options `draft`, `draft_tokens`, `draft_p_min` work as for Mistral Large 4.

### On a DGX Spark, the real draft with UD-IQ1_S

A DGX Spark (GB10, 20 cores, 121 GB of unified memory, aarch64 Linux) holds unsloth's
`UD-IQ1_S` (82.5 GB in three parts, checksums as listed) in its page cache. The draft was
converted there: shards 46-48 of `deepseek-ai/DeepSeek-V4-Flash-DSpark` (checksums as
listed), llama.cpp's converter at 94f3af3, 81 tensors in 10,896,058,592 bytes (9 MXFP4, 25
Q8_0, 6 BF16, 41 F32), all read by the loader (1.74 GB of weights per draft pass). The file
is over 60% of the memory, so it streams by default, which sets the 0.85 cutoff; decoding is
on the CPU with either device (CUDA takes prompt GEMMs only).

Against DeepSeek's stages (`tools/ref_dspark_ds4.py` with the release's `inference/model.py`,
the target's embeddings and head dequantized from the GGUF part by gguf-py), run on that
machine:

- The tiny draft: logits 7.9e-7 to 1.1e-6 relative on the 5 slots (KL under 2e-11),
  confidences equal to 6 digits, the same figures with CUDA installed and with `--cpu`.
- The real draft on the real target's features, two prompts (10 and 24 tokens): the same 5
  drafts as the reference in every run. With float activations everywhere (a build with a
  switch for it): 1.7e-3 to 3.8e-3 relative, KL under 1.4e-4, confidences within 2.5e-3 of
  the reference's (0.9749, 0.6666, 0.7589, 0.6861, 0.6144 against 0.9748, 0.6659, 0.7585,
  0.6855, 0.6153 on the first prompt). This is the first check of the confidence head on real
  weights since it reads the state before the final norm: read from the normed state, the
  reference's own code gives 0.982, 0.871, 0.926, 0.868, 0.749 there.
- As it runs by default: 3.4e-2 to 1.0e-1 relative, KL up to 5.3e-2, confidences up to 0.07
  away. The features of a prompt of 8 tokens or more go through the prompt GEMM, which rounds
  activations to int8 on this CPU (`PrefillGemm::Auto` inside a language model's prompt
  processing), and the context projection reads the raw residual of three layers. With
  `OXINFER_PREFILL_GEMM=f32`: 4.2e-3 to 9.9e-3, KL under 5e-4 (the figures of the earlier
  measurement, which the decode kernels' own int8 rounding leaves). The rounding moved no
  draft: 128 greedy tokens with full blocks of 5 accepted 88 of 187 and 101 of 126 drafts as
  shipped, 88 of 187 and 101 of 125 with a float context (`dspark_check --gen 128`,
  `DSPARK_FIXED=1`), so the context stays on the prompt GEMM.

Generation (`--temp 0`, 128 tokens, `--no-system --no-lookup`, the draft given by `--draft`;
two alternated rounds each; tok/s, then tokens per verification pass and drafts accepted).
Prompts: "Why is the sky blue?", a Python function, a short story, a JSON list of the
planets, a Rust function with a test, and a sentence to repeat twice (its reply ends after 48
tokens):

| prompt | plain | 3 drafts, cutoff 0.85 (default) | 3 drafts, no cutoff | 5 drafts, no cutoff |
|---|---|---|---|---|
| sky | 10.1-10.4 | 15.6-16.1 (2.42, 96%) | 14.4-15.2 (2.98, 67%) | 15.3-15.6 (3.88, 57%) |
| Python | 10.6-10.8 | 17.5-17.7 (2.98, 95%) | 17.5-17.9 (3.46, 83%) | 19.6-19.7 (4.92, 80%) |
| story | 9.9-10.4 | 12.5-12.7 (1.71, 87%) | 10.3-11.2 (2.21, 41%) | 8.5-9.2 (2.25, 25%) |
| JSON | 10.1-10.5 | 17.1-19.9 (4.00, 100%) | 17.4-19.9 (4.00, 100%) | 19.5-20.9 (5.82, 99%) |
| Rust | 10.3-10.6 | 15.9 (2.46, 93%) | 15.6-16.0 (3.05, 69%) | 12.4-12.5 (3.12, 42%) |
| repeat | 10.4-10.7 | 17.4-18.7 (3.69, 100%) | 18.0-18.6 (3.69, 92%) | 20.4-21.1 (5.33, 89%) |

That is with `--device cuda` (the default there). `--device cpu`, the same runs: plain 9.9
to 10.7, the default 13.0 (story) to 19.8 (JSON), 5 drafts without a cutoff 9.3 to 22.6, the
same tokens per pass and acceptance on five prompts of six (the prompt GEMMs differ between
the devices). So the default draft is the faster choice on this machine on every prompt, by
1.2 to 1.9 times, and the cutoff is what keeps it ahead where few drafts hold (the story:
full blocks fall below plain decoding). A round that commits 4 tokens takes 0.20 s here,
its draft pass included (the JSON prompt: 32 rounds in 6.4 s), against 0.10 s for a plain
step; a draft pass takes 19 ms (`dspark_check --gen`).

Exactness: in all 96 runs with a draft the text is that of the plain run of the same device
and round, and the 24 runs with `OXINFER_CHECK_SPEC=1` (both devices, the six prompts, the
default and 5 drafts without a cutoff) report no difference between a verification pass and
one-token steps. After a 1683-token prompt (96 tokens): plain 10.2 tok/s and 14.5 with the
default draft (2.18 tokens per pass, 91%) with CUDA, 10.4 and 13.1 on the CPU, the same text
with and without the draft on each device; the prompt itself took 52 to 56 s with CUDA (30 to
33 tok/s) and 48 s on the CPU (35 tok/s), so CUDA does not help this family's prompt there.

The default path, with the draft as `dspark-DeepSeek-V4-Flash.gguf` beside the `UD-IQ1_S`
folder in the cache and `--model unsloth/DeepSeek-V4-Flash-GGUF:UD-IQ1_S` (nothing is
fetched: the repository has no draft): the draft is used with CUDA (16.1 tok/s on the sky
prompt) and with `--device cpu` (14.7), not with `--no-draft` (10.0), and the text is the
plain one each time. A draft that does not fit the target beside the model instead (the tiny
one, 256 wide) leaves its one-line note and the model decodes plainly; a file cut short
after its header is not taken for a draft at all (no note, plain decoding).

A discrete CUDA card prefers plain decoding and uses no draft unasked
([speculative decoding](speculative-decoding.md)); that rule is about decode steps that run
on the card, and V4's run on the CPU with any backend, so V4 does not follow it
(`dspark::Steps`, the table of the families whose steps do, Mistral Large 4 among them; V4.1,
whose whole steps run on a device with Metal only, keeps its draft there too since
December 16). It did at first: with
`OXINFER_CUDA_PLAIN_DECODE=1`, which gives this machine the rule of a discrete card, the
draft beside the model was left out and the sky prompt ran at 10.6 tok/s against 16.1; it now
runs at 15.9 with that setting, drafts and text as without it (10.5 with `--no-draft`). This
was measured on the Spark alone, not on a discrete card. The download reads the same table
(by the names, else by the draft's metadata), so a repository that ships a V4 draft beside
its model would bring it on such a card too; the first fix covered the load alone, and a V4
draft would have been used there only if it was on disk already
(`hf::tests::cpu_families_fetch_their_draft_on_a_plain_device`; no repository ships one, so
nothing was fetched on real files).

The command line has two decoding loops for this family: the engine's (the default, with
the prompt cache) and its own (`--prompt-cache off`, `--dump-logits`, `--stream-trace`).
On this machine the two gave different greedy texts for one prompt, each equal to its own
run without the draft. They fed the same ids (`--show-tokens`) in different passes: the
engine cuts a prompt after the head its conversations share and before its last token, where
it takes its [checkpoints](sessions.md), and the own loop fed a single message
whole. A pass of up to 7 tokens runs on the decode kernels and a longer one on the prompt
GEMM, both on two int8 planes here, close (under 5e-5 in KL on V4.1's 35-token check below)
and not equal, so the last prompt token as a step and as the end of a pass give logits a
little apart, enough for two greedy texts to part at a near-tie. That is the difference the
code and the tiny models show; the token where the two real texts parted was not traced.
Both loops now take the cuts from one function
(`generate::prompt_cuts`; the head from `engine::shared_prefix_len`, the chunk from
`generate::default_prefill_chunk`), the engine also with `prompt_checkpoints=0` and without
a prompt cache, and so do the own loops of the other families whose sessions keep
checkpoints (Inkling-2, Qwen and GLM-5 models with recurrent layers; the tiny Inkling-2 and
Qwen3.5 are held the same way, `checkpointed_own_loops_feed_the_engines_passes`, where 380
of Inkling-2's 500 log-probabilities differed before). On the tiny V4 and
V4.1 (`tests/cli.rs`, `deepseek_own_loop_feeds_the_engines_passes`): the ids of the four
paths (each loop with and without a draft) are equal, and the own loop's logits after the
prompt are, bit for bit, those of the engine without a cache, without checkpoints, storing
the prompt, restoring it and with a draft; before, they differed in the last bits of most
entries (float weights: the tiny models have no int8 passes). The real-weights runs were not
repeated after the change.

Not done: the official FP8 / FP4 safetensors (above), the model's own MTP layer
(`num_nextn_predict_layers`; DSpark replaces it), GPU decoding (no whole-pass Metal graph for this
family; prefill only) and the vision variant (`DeepSeek-V4-Flash-Vision-Exp`). DeepSeek-V4-Pro
(1.6T, 49B active) has the same architecture and config keys and should load as GGUF, but was not
tried (its smallest GGUFs are far beyond this machine's free disk).

### The V4.1 draft

DeepSeek V4.1's checkpoints carry their draft (`mtp.0..2` of `deepseek-ai/DeepSeek-V4.1-Flash-1214`;
there is no separate `-DSpark` repository), and llama.cpp's converter writes it as a `dflash` GGUF
(`DeepseekV41DSparkModel`; AtomicChat's `DeepSeek-V4.1-Flash-1214-DSpark.gguf`, 8.5 GB: 78
tensors, MXFP4 experts, the rest BF16, no embedding or head of its own). It loads through the
same code (`deepseek4::Ds4Draft`, flagged by `dflash.hyper_connection.single_pass`), written
from DeepSeek's `inference/model.py` (`DSparkBlock`, `forward_spec`) and llama.cpp's
`graph_dsv41`, which agree. What differs from V4's draft:

- Context: the mean of the target's residual copies entering layers 37, 38 and 39 (after the
  layer's engram lookup), not leaving them.
- Stages: one-pass hyper-connections as in the V4.1 target (each sublayer reads the mixing
  weights of the sublayer before it; no `hc_head`: the last FFN's weights collapse the copies),
  no norm on the query heads, 128 experts with the top 3 renormalized, plain RoPE, norm epsilon
  1e-20.
- Markov head: `markov_w1` and `markov_w2` are the stage's own low-rank tables (rank 256).
- Confidence head: sigmoid of `conf_proj` on the collapsed state before the final norm and the
  previous token's `markov_w1` row (`--spec-draft-conf-min`). V4's draft read the normed state
  here; it reads the state before the norm now, as its reference does (confidences equal to 6
  digits on the tiny draft, logits unchanged).

The file is found by its release name too: `*-DSpark.gguf` (or `dspark*.gguf`) in the model's
folder or the folder above the folder of its parts, as AtomicChat's repository lays them out, and
is then used by default, except where decoding runs on the GPU and is bound by storage
([below](#the-v41-draft-on-the-real-weights)). Nothing has to be placed by hand: `--model org/repo:QUANT` fetches the
repository's draft with the model, to that place in the cache
(`AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF:AD-MXFP4` takes `DeepSeek-V4.1-Flash-1214-DSpark.gguf`,
`unsloth/DeepSeek-V4.1-Flash-1017-GGUF:UD-IQ1_S` takes `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf`),
unless `--no-draft` / `draft=none`, a draft of your own or a draft already beside the model says
otherwise, or the device is one where the draft is not used unasked (a discrete CUDA card, which
decodes plainly); a model given as a path fetches nothing. `--draft FILE`, `--draft auto` (the file
beside the model, fetched the same way), `--no-draft`, `--spec-draft-n-max` (at most 5), `--spec-draft-p-min`, the engine / C
options `draft`, `draft_tokens`, `draft_p_min` and the server's model options work as for V4.
Checkpoints, snapshots and the prompt cache hold the draft's state as for V4
([sessions](sessions.md)).

Agreement: `tools/ref_dspark_ds41.py` runs DeepSeek's `inference/model.py` whole (the target,
then `forward_spec`) in float32 on a tiny random checkpoint with draft stages
(`deepseek41_tiny.py --dspark`, the draft written as GGUF by `tools/dspark_ds4_gguf.py`) and
compares what `examples/dspark_check.rs` dumps: target features 2.0e-6 relative, the 5 slots'
logits 1.3e-6 to 1.7e-6 relative (KL under 4e-11), the same 5 drafts, confidences equal to 6
digits. The loader reads the 78 tensors of AtomicChat's file (`dspark_check MODEL DRAFT --load`,
headers of the model's ten parts and the draft: 2.04 GB of weights read per draft pass), and
the 78 of unsloth's `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` against the five `UD-IQ1_S`
parts (1.51 GB per draft pass); a default draft that does not load or fit is left with a note
and the model decodes plainly (see [speculative decoding](speculative-decoding.md)). Greedy
output with the draft is the plain greedy output on tiny models, on the CPU and through the engine
and the server (`OXINFER_CHECK_SPEC=1` reports no difference between a verification pass and
one-token steps).

On Metal the target decodes as a GPU command stream ([below](#deepseek-v41-flash)), and the
draft's features come from the same pass: the residual buffers of the captured layers are read
back after it (`metal_ds41::Plan::pass` with a capture, `deepseek41_gpu::pass_capture`), for
verification passes of up to 16 tokens and for one-token steps; the draft's own stages run on the
CPU. A draft whose target layers include an engram layer that is not the last one falls back to
CPU passes (the real draft's layers 37-39 hold no engram layer). On an M3 Ultra, tiny models:
the captured features are 4.2e-6 relative from the CPU's and bit-identical between a pass of 5
tokens and one-token steps, a pass with the capture has the logits of the pass without it bit for
bit (`deepseek41_gpu` `gpu_capture_matches_cpu`), and greedy decoding with the draft gives the
tokens of plain greedy GPU decoding with 1, 2 and 4 drafts per round, also after a cut back to a
checkpoint (`tests/deepseek41_dspark_metal.rs`).

#### The V4.1 draft on the real weights

DeepSeek-V4.1-Flash-1214 AD-MXFP4 with `DeepSeek-V4.1-Flash-1214-DSpark.gguf`, streamed on an M3
Ultra with 96 GB ([the model's runs](#deepseek-v41-flash-1214-ad-mxfp4-on-the-real-weights): the
part cache holds 22% of the routed experts and decoding is bound by storage). "Why is the sky
blue", no system prompt, 128 greedy tokens, three interleaved rounds (tok/s):

| | drafts accepted | tokens a target pass | Metal | CPU |
|---|---|---|---|---|
| no draft | | 1 | 5.5 / 6.3 / 6.3 | 5.5 / 5.6 / 5.5 |
| 3 drafts a round, confidence cutoff 0.85 (what a streamed target takes) | 64 of 82 (78%); CPU 62 of 82 | 2.02; CPU 1.95 | 4.8 / 6.1 / 6.1 | 5.8 / 5.8 / 5.8 |
| 3 drafts, no cutoff (`--spec-draft-p-min 0`) | 76 of 150 (51%) | 2.49 | 4.7 / 4.7 / 4.7 | 5.0 / 5.0 / 5.1 |
| 5 drafts, no cutoff (`--spec-draft-n-max 5`) | 82 of 220 (37%) | 2.82 | 4.0 / 4.0 / 4.1 | 4.3 |

(Earlier rounds under more load: Metal 5.6-6.3 without the draft, 4.7 and 4.8 with it; 3.9 and
4.9 with the cost-aware policy, `--mtp-cost`, which drafted in 3 rounds of 122.) Every drafted
run gave the tokens of the plain greedy run, and `OXINFER_CHECK_SPEC=1` reported no difference
between a verification pass and one-token steps, on Metal and on the CPU.
`examples/dspark_check ... --k 5 --gen 128` on the same prompt: 82 of 220 drafts accepted on
Metal (per position 11, 12, 9, 5, 3, 5 rounds with 0 to 5 accepted of 45), 81 of 218 on the CPU,
the same tokens as plain decoding.

Why the draft does not pay here. A draft pass is cheap once the draft's 8.5 GB are in memory
(20-30 ms; the first one reads them: 4.5-5 s, and 79 s in one run under memory pressure). The
verification pass is not: each of its tokens routes to its own 240 experts, the part cache
misses about as many of them as for a plain step, and those reads are the step. On Metal a pass
of 1 / 2 / 3 / 4 tokens took 141 / 267 / 369 / 555 ms (medians of one run), so a round that
checks 3 drafts costs four plain steps and has to yield four tokens to break even; at 78%
accepted it yields 2. The CPU path gains a little (5.8 against 5.5 tok/s) because its plain step
also reads the dense weights once per pass, which the GPU stream does not.

So the draft nobody asked for is left out when the target streams, its part cache holds less
than half of its routed experts and decoding runs on the GPU (`dspark::ds4_default_draft_pays`;
the CLI says so in a note, and so does the engine's load, the server's and the C API's, on
standard error): the Metal default is then the plain 5.5-6.3 tok/s (7.5-7.6 since the steps read while
they run, below). `--draft auto`
(engine `draft=auto`) still drafts, and the CPU path (`--device cpu`, `--stream-gpu off`) keeps
the draft; checked on each of the four. The engine's load
is tested on a tiny V4.1 model with a draft beside it
(`engine::tests::deepseek41_default_draft_follows_the_part_cache`: left at 22% and 49% cached,
used at 50% and above, with `draft=auto`, in memory and on the CPU), the gate's two inputs given
by a test hook: the library's tests load on the CPU, and a tiny checkpoint's weights are copies
in memory, so its streamer has no expert to read on demand. The server has no field that tells
whether a model drafts (`ModelInfo::speculative` is the library's), so nothing is tested there.

The other side of the rule, on the same machine after the Metal steps learned to read while
they run (which raised the plain speed): what the draft gives as the share of a step's experts
found in the part cache rises. That share cannot be set here (the part cache holds 22% of the
experts whatever the text), so the text was chosen: 128 greedy tokens without the system
prompt, plain and `--draft auto` interleaved after a warm-up run, three rounds (two for the
long reply), the same text from both every time. The first drafted run of each set also loads
the draft (4.6, 15.5 and 31.5 tok/s in the three sets where that showed).

| prompt | experts found in the part cache, plain / drafted | drafts accepted | plain, tok/s | with the draft, tok/s |
|---|---|---|---|---|
| "Write the word hello 120 times ..." | 100% / 100% | 94 of 94 | 34.0 / 38.9 / 38.8 | 43.4 / 43.7 |
| "Count from 1 to 60, one number per line ..." | 96.6-96.8% / 93.4-93.6% | 90 of 90 | 16.9 / 16.6 / 16.8 | 16.8 / 16.8 |
| "Why is the sky blue?", 48 tokens | 87.0-87.6% / 84.6% | 24 of 29 | 8.5 / 8.8 / 8.6 | 8.5 / 8.6 |
| the same, 128 tokens | 85.7% / 82.6% | 65 of 75 | 7.5 / 7.5 / 7.6 | 7.2 / 7.3 / 7.2 |
| the same, to its end (314 tokens) | 86.9% / 82.8% | 168 of 204 | 7.6 / 7.8 | 6.3 / 6.8 |

So the draft pays where no step waits for storage (+12% with every expert cached and every
draft accepted), breaks even near 97% found with every draft accepted, and loses below, more
the longer the reply. A verification pass finds a smaller share of its experts than plain
steps do (its tokens' experts are asked for at once, before any of them refreshed the cache).
Ordinary text on this machine runs at 83-90% found, on the losing side, and only text that
repeats itself reaches the other: the rule's condition (a part cache holding less than half
of the experts) keeps deciding, at load time. Deciding from the share found while decoding
instead would gain those 12% on repeated text and nothing else here, and was not built. Still
not measured: a machine whose part cache holds between 22% and all of the experts (where the
half stands unverified), and a draft's value on the first tokens after a new subject.

Other cache policies would not change this: on the part requests of a 600-token Metal decode
(163,795 requests for 8,770 distinct experts, a cache of 3,360), least-recently-used misses
10.1% after warm-up, segmented LRU 10.0%, decayed frequency 9.7%, and the clairvoyant policy
(evict the part needed last) 4.3% (`OXINFER_STREAM_PART_TRACE=FILE` records the requests).

Not done: the activation-quantization simulations of the release's FP8 / FP4 code (left out, as
for the target), and a comparison with llama.cpp's drafts.

## DeepSeek V4.1 Flash

`deepseek-ai/DeepSeek-V4.1-Flash`, `-1017` and `-1214` (`deepseek_v41`; 40 layers of 5120, 384 experts of
which 6 per token, 510 GB as FP8 with FP4 experts, 197 GB of that two engram tables) run on the
DeepSeek V4 code (`deepseek41.rs`, a submodule of `deepseek4.rs`), as DeepSeek's own
`inference/model.py` and `engram.py`. Images go through its vision tower ([below](#image-input)). It was
checked against DeepSeek's code on tiny random checkpoints, and against llama.cpp on the real
weights (ISTA-DASLab's IQ1_M build, 231 GB: [below](#on-the-real-weights)). What differs from V4:

- Hyper-connections in one pass: each sublayer computes its `pre` / `post` / `comb` weights from
  the copies entering it but collapses them with the `pre` of the sublayer before it (the first
  attention reads copy 0), and the final norm takes the copies collapsed with the last MoE's
  `pre`. There is no `hc_head`.
- No norm on the query heads; RMS norms with an epsilon of 1e-20.
- Compressed keys are shared between layers. Layers 2, 8, 14 and 20 (`kv_source_layer_ids`)
  compress their own input: at rate 2 (layers 2-19) a softmax over learned gates pools each pair
  of tokens, without V4's position bias or overlap; at rate 1 (layers 20-39) every token gets a
  second key, a projection and a norm. The layers after a key source attend to its keys.
- The lightning indexers are shared too: layers 2, 8, 14, 20, 24, 28, 32 and 36
  (`index_source_layer_ids`; 32 heads of 128, top 512) score the compressed keys, with index
  keys the key source makes from its latents, and the layers down to the next index layer reuse
  the choice. Layer 20 also keeps, per query, the 2048 best blocks of 8 compressed positions (a
  block scores as its best position; the newest block is always kept), and the index layers
  after it choose inside those blocks only.
- Engram: before layers 1 and 14, the 2-grams, 3-grams and 4-grams ending at each token (over
  compressed token ids, a table that folds case, accents and spacing: 99092 ids for the 129280
  tokens) are hashed by 8 heads each into a table of 384M rows of 256; the 24 rows, projected,
  give one key per residual copy and a value, and each copy gets the value times
  `sigmoid(sign(d) sqrt(|d|))`, `d` the normalized product of copy and key. A decoded token
  reads 48 rows of the tables (they are mapped, never loaded).
- MoE: no hash-routed layers; the weights are renormalized with `norm_topk_prob`; the tokens of
  an image span are selected with their own bias (`bias_vl`), take no engram lookup and stop the
  n-grams of the tokens after them.

As for V4, the reference's quantization simulations are left out (here: FP8 of the window keys
and of the attention output, FP4 of the compressed keys with a scale per 16, FP4 of the indexer);
whether llama.cpp leaves them out for this architecture was not checked.

Checkpoints: GGUF files (`deepseek41`), and float safetensors in DeepSeek's naming (the tiny test
checkpoints; the release's FP8 / FP4 tensors are not read, as for V4). Two GGUF layouts exist
and both are read:

- llama.cpp's (unsloth, ggml-org, ISTA-DASLab): the two engram tables as one
  `per_layer_token_embd` (IQ4_NL, 111 GB, a part of its own), the hash inputs in the header
  (`ple.layer_multipliers`, `ple.head_vocab_sizes`, `ple.head_offsets`, `engram.token_map`), the
  product of the gate's two weights as `blk.N.engram_gate`. ISTA-DASLab's builds count the
  table file among their parts without naming it as one
  (`DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`, at the repository's root): it is found beside the
  parts or one folder up, by its header, and `org/repo:QUANT` fetches it with the parts (linked
  under the missing part's name, as llama.cpp opens parts by name).
- AtomicChat's: the reference's hash buffers as tensors (`engram_token_map`, `engram_primes`,
  `engram_offsets`, `engram_multipliers`), `engram_q` / `engram_k` apart, the config's own key
  names, and the table file named by `deepseek41.engram.file` (the same ISTA-DASLab file, not in
  AtomicChat's repository): it is read from beside the model or one folder up (also with one
  table per layer, `blk.N.engram_embd`, as that file first had).

How the two correspond is taken from ISTA-DASLab's `convert_ds41_upstream.py`, which rewrites
one into the other: `engram_gate = engram_q * engram_k`, and llama.cpp's head offsets count rows
from the start of the table of all layers (the reference's from the start of each layer's).

The chat format is DeepSeek's `encoding/encoding.py` (`chat::DeepSeek41Chat`): V4's with a
`<｜System｜>` token in front of the system part, in thinking mode a first line `Reasoning Effort:
75 (range 1-100, ...)`, and DSML tags whose names start with a space (`<｜DSML｜ calls>`,
` invoke`, ` parameter`; forced tool calls included). The budget is `--reasoning-effort`
(`ChatConfig::reasoning_effort`, the C API's and a server model's `reasoning_effort`, a
request's `reasoning_effort`): a number from 1 to 100, or `low` (50), `high` (75, the default)
and `max` (100); OpenAI's other names map as the checkpoint's `chat_template.jinja` maps them
(`minimal` 50, `medium` and `xhigh` 75), and `none` turns thinking off. A whole conversation
(`Engine::chat`, the servers' chat endpoints) is rendered as `encode_messages` renders it, as
for V4 above (past turns closed in thinking mode, reasoning kept after the last user message
and everywhere with tools, results in the order of the calls, `to_json` arguments), and a
system message among the others stands where it is, after a `<｜System｜>` token (it opens a
turn as a user message does). A tool in a namespace is declared and called as
`NAMESPACE::NAME`; the servers take OpenAI tools with a `namespace` (a string, or an object
whose `description` goes in front of the tool's) and return such calls with one.

### Reminders, tasks, response format and kept reasoning

What else the V4 and V4.1 encoders take, with the encoder's own names where a request
carries it (the servers' fields are in [server.md](server.md), the flags in
[cli.md](cli.md)):

| encoder | request (both chat APIs) | engine | CLI |
|---|---|---|---|
| a message of role `latest_reminder` | the same message, where it stands | `Message::latest_reminder`; `ChatConfig::latest_reminder` puts one after the system messages that open a conversation which has none | `--latest-reminder TEXT` |
| a message's `task` (`action`, `query`, `authority`, `domain`, `title`, `read_url`) | `task` on a user or assistant message | `Message::with_task`; `ChatConfig::task` for the user messages that have none | `--task NAME` |
| `response_format` of the system message | `response_format` of the request | `ChatConfig::response_format` | |
| `drop_thinking=False` | `"drop_thinking": false` (also in `chat_template_kwargs`) | `ChatConfig::keep_reasoning` | `--keep-reasoning` |
| image blocks in a tool message (V4.1) | image parts in a `tool` message's content; `image` blocks in an Anthropic `tool_result` | `Message::tool(..).with_parts(..).with_media(..)` | |

- A reminder is `<｜latest_reminder｜>` and its text. A reply that follows one directly is
  opened before it, as the encoder does (`<｜User｜>Hi<｜Assistant｜></think><｜latest_reminder｜>...`).
- A task's token ends the prompt in place of `<｜Assistant｜>` and `<think>` / `</think>`
  (`action` comes after them: `<｜Assistant｜><think><｜action｜>`); on an assistant message it
  follows the reply's end of sentence. The reply to a task is not split into reasoning and
  text, and is written back without a reasoning part. A user message merged into the one
  before it loses its task, and a user message is not merged into one that has a task, as in
  the encoder.
- The response format is written at the end of the system message that opens the conversation
  (after the tools; an empty system message is added for it): `## Response Format:` and the
  schema as the encoder's `to_json` writes it. For `json_schema` that is the request's schema,
  and the reply is also held to it by constrained decoding, as for every other model. For
  `json_object`, which names no schema, `{"type": "object"}` is written: the encoder defines
  no such form, this is oxinfer's choice. `text` writes nothing.
- These tokens must be in the tokenizer: without `<｜latest_reminder｜>` or the task's token
  the request is an error that names it (V4 included, whose prompt is otherwise tokenized as
  one string).
- An image in a tool result is its span inside `<tool_result>`, the result's blocks joined
  by blank lines in their order.

In a stateful session (`Engine::send`, `Engine::send_tool_results`, the C API; the command
line's `--chat` sends the whole conversation each turn, `Engine::chat`) the engine keeps the
session's messages and renders the
conversation as `Engine::chat` does, so a session reads as the encoder writes it: in thinking
mode without tools the reasoning of the replies before the new message is dropped. (It used
to stay, each reply being kept as the model wrote it: the encoder's `drop_thinking` off, now
`keep_reasoning`.) What this costs in cache reuse: when the conversation's text only grows
(chat mode, tools declared, `keep_reasoning`) the cache is continued from its own tokens and
nothing is fed again; when a past reply's reasoning goes, the cache is cut back to the end of
the previous prompt, where it has a checkpoint, and the last reply's text is fed again without
its reasoning (`engine::tests::deepseek_sessions_follow_the_encoder`: the second turn's prompt
is `Engine::chat`'s for the same messages, with all of the first prompt but its last token
reused). Text chats restored with `Engine::load_session` or `Engine::load_session_bytes`
follow the same rules when the snapshot includes the messages.
With only the context (`Engine::load_session_context`, `--chat` after `--load-session`,
older snapshots or `Engine::complete`), the turn is appended as the encoder writes a
message after a `context` (`Conversation::continues`: no start of text, no system part), with
`ChatConfig::task` on the message and `ChatConfig::latest_reminder` before the first message
appended to such a context (`<｜end▁of▁sentence｜><｜latest_reminder｜>Saturday<｜User｜>Bye<｜query｜>`;
the later ones bring no reminder, and `Engine::reset` starts a conversation that opens with
it). Past reasoning stays in such a context as the model wrote it.
`Engine::prompt_text` / `prompt_ids` give the prompt `send` would feed in both cases: the
whole conversation of a session the engine holds, else the appended turn
(`engine::tests::deepseek_appended_turns_carry_reminder_and_task`, `chat::tests::deepseek_turns_after_a_context`
with the texts V4.1's encoder gives for `encode_messages(messages, context=...)`).

The command line's `--chat` gives each reply back with its reasoning, so the conversation is
the encoder's without a flag: reasoning kept with `--tools` (or `--keep-reasoning`), dropped
otherwise (`tests/cli.rs`, `deepseek_chat_keeps_reasoning_as_the_encoder`: the second turn's
ids for both models). With `--prompt-cache none` the plain decoding loop does the same without
the engine: it renders the conversation again each turn (`engine::conversation_ids_with`), goes
back to what its session shares with the new prompt (within the session's rollback of 64
positions, else to the checkpoint it takes at the end of each prompt) and feeds the rest, so
the prompt's ids are the encoder's there too (the same test). With a DSpark draft
(`--draft`) that loop does the same with its decoder: the target's session and the draft's
context go back together to what they share with the new prompt (`DsparkDecoder::reachable` /
`cut_to`, as the engine does it; a checkpoint of both at the end of each prompt) and the rest
is fed to both, the prompt lookup's context with them
(`deepseek_draft_chat_keeps_reasoning_as_the_encoder`: the second and third turns' ids for
both models, with the reasoning dropped, kept, and without thinking; the greedy replies are
those of the loop without a draft).
`--latest-reminder` and `--task` are an error for a model of another chat format, in every
loop.

Checked against the encoders (`tools/deepseek41_tokens.py`, both encoders run with
`drop_thinking` as the case says): 52 conversations with reminders (17), tasks (23), a
response format (8) and kept reasoning (7) among the 117 below. Through the servers
(`tools/deepseek41_image_tokens.py`, [below](#image-input)): 29 request bodies with these fields
and with images in tool results. On tiny models whose tokenizer has the reminder and task
tokens (`deepseek4::tiny::write_chat_tasks`), `tests/server.rs`
(`deepseek_requests_follow_the_encoder`, `deepseek41_tool_results_with_images`) checks the
prompt's length for each field through both APIs, and `tests/cli.rs`
(`deepseek_reminder_and_task_flags`) the prompt ids of the flags through both decoding loops.
None of this was run on the real weights: what the models answer to a reminder or a task is
not measured here.

Agreement with DeepSeek's code, run in float32 with its TileLang kernels replaced by PyTorch and
the engram table read as floats (`tools/ref_deepseek41.py`), on a tiny random checkpoint in the
official layout with every feature of the text model (`tools/deepseek41_tiny.py`: 8 layers at
rates 0, 2, 2, 2, 1, 1, 1, 0; key sources at both rates; four index layers, one of them on
another layer's keys; top 8 of up to 300 compressed keys; candidate blocks, 6 of 4, restricting
the last index layer; engram before two layers with 3-grams and the real tokenizer's compressed
ids; a 16-token window; YaRN; clamped experts), compared by `examples/deepseek4_check.rs`:

| check (bf16 weights) | prefill: max logit diff / mean KL | 16 greedy decode steps |
|---|---|---|
| 60 tokens | 8.5e-5 / 5.2e-11 (60/60 top-1) | 8.0e-5 / 3.2e-11 (16/16 top-1) |
| 300 tokens | 8.8e-5 / 5.0e-11 (300/300) | 5.4e-5 / 3.5e-11 (16/16) |
| 300 tokens in passes of 1, 7, 64 | 7.6e-5, 7.6e-5, 8.8e-5 (300/300) | 5.2e-5, 5.2e-5, 5.4e-5 (16/16) |
| 300 tokens, the reference itself prefilling 7 or 64 tokens then stepping | 9.0e-5, 8.3e-5 (300/300) | 4.8e-5, 4.6e-5 (16/16) |
| 300 tokens with an image span of 10 positions (the reference's vision tower embeds a 126x84 picture; oxinfer is given those embeddings) | 1.3e-4 / 5.4e-11 (300/300) | 4.7e-5 / 2.8e-11 (16/16) |
| 300 tokens with the span of a picture file, preprocessed and embedded by oxinfer's own tower (`--image-file`: `corn.jpeg`, 450x308, then `carrots.jpeg`, 1024x701; 62 positions each) | 2.3e-4 / 8.0e-11, 1.6e-4 / 7.9e-11 (300/300) | 5.1e-5 / 2.4e-11, 7.1e-5 / 3.4e-11 (16/16) |
| the same checkpoint as GGUF in each released layout (`tools/deepseek41_gguf.py`: llama.cpp's, AtomicChat's, ISTA's unnamed table part) | 8.8e-5 (300/300), all three | 5.4e-5 (16/16) |

The same top token at every step means the greedy continuations are identical. A unit test
without a reference (`deepseek4::v41::tests::tiny_model`) holds that the logits do not depend on
how the tokens are split into passes, that a rollback leaves no trace, and that the indexer's
choice, the candidate blocks, the engram lookups and an image position each change the logits.

On the released files, without their tensor data (sparse local files with the real headers,
`deepseek4_check FILE --load`): the loader maps all 1043 tensors of
unsloth/DeepSeek-V4.1-Flash-1017-GGUF UD-IQ1_S and of ISTA-DASLab's GSQ-RCO-Coder IQ2_XXS (192
of the 384 experts kept: the expert count comes from the header), and the 1008 + 1 of
AtomicChat's IQ1_M (with the 518 KB of its hash buffers fetched, which equal the other layout's
header values); the tokenizer rebuilt from the GGUF metadata gives the ids of the official
`tokenizer.json` on two test texts (special tokens, accents, CJK, code).

The tokenizer of the `-1017` GGUF builds against the official one, from their headers (the
5.8 MB first part of a split build, which holds no tensor; the first 24 MB of the other two):
unsloth's `UD-IQ1_S` and `UD-Q4_K_XL` and its `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf`,
ISTA-DASLab's GSQ-RCO `IQ1_M` and GSQ-RCO-Coder `IQ2_XXS`, AtomicChat's Uncensored `IQ1_M`
and ggml-org's `Q2_K`. All seven hold the 129280 tokens and the 127741 merges of
`tokenizer.json` in its order, `gpt2` with the `joyai-llm` split, BOS 0, EOS and padding 1,
`add_bos_token` and `add_eos_token` false, as `tokenizer_config.json` says. The token types
are the same in the seven and are not the official flags: 1278 control and 5 user-defined
tokens (`<think>`, `</think>`, `｜DSML｜`, `<dsml:`, `</dsml:`), where `tokenizer.json` has
1229 special and 54 other added tokens; the 49 between (`<｜User｜>`, `<｜Assistant｜>`,
`<｜deepseek_image｜>`, the V3 tool markers, ...) are control tokens in a GGUF. That changes no
id: a token's type only decides whether a decode that skips special tokens shows it, which
the engine, the CLI and the servers do not do (the browser build does). The tokenizer rebuilt
from a header takes the official flags for them (`gguf::deepseek41_plain_added`: ids 128799
to 128845 and 129264 to 129270 of the 129280-token vocabulary are added tokens that are not
special), so such a decode gives the same text from either source: the text with these
tokens in it, which is also what DeepSeek's `generate.py` gives (it decodes a reply with every
token, `tokenizer.decode(completion_tokens[0])`). Each of the 129280 ids decodes alike with
special tokens skipped and not, from the header of AtomicChat's AD-MXFP4 first part and from
the `tokenizer.json` of `-1214` (`gguf::tests::deepseek41_gguf_tokenizer_decodes_as_the_official_one`,
ignored without the two files; before this the 49 decoded to nothing from the header). With the tokenizer
rebuilt from each header as the loader rebuilds it, the fixture's 75 prompts give the same
16332 ids (`deepseek41_tokens_match_encoder_real_tokenizer`), and 5116 other texts (578790
tokens: the lines of five files of this repository, mixed scripts, and each of the 1283 added
tokens spelled three times in a sentence) the same ids as `tokenizer.json` whole, as literal
text and with the post-processor, and the same text back; each of the 129280 ids decodes alike.
The chat templates differ: ggml-org's is the official one of `-1017` byte for byte, unsloth's
(17564 characters), ISTA-DASLab's (18401), AtomicChat's (7387) and the one in unsloth's draft
(18390) are their own. None is read: a V4.1 prompt is `chat::DeepSeek41Chat`'s, checked against
the checkpoint's encoder (below).

`-1214` (14 December 2026) is `-1017` with new weights: the same `config.json`, `inference/`
code, tokenizer and tensor names (the index lists the vision tower elsewhere), and an encoder
that renders the same text (its five test conversations are byte-identical). What its encoder
adds is a tokenization rule, `tokenize_prompt`: the spelling of a special token inside a user
message or a tool result is encoded as ordinary text, and only the template's own tokens (and
the eight grounding tags of a past reply) keep their ids. That rule is applied here, to every
V4.1 snapshot (nothing in a checkpoint tells `-1017` from `-1214`): `chat::DeepSeek41Chat` gives
its prompts in parts (`chat::Prompt`: the template's control tokens, and literal text encoded
between them with no added token matched), and everything that tokenizes a V4.1 chat prompt
encodes those parts: the CLI, `Engine::send`, `chat` and `send_tool_results` (so the servers'
OpenAI and Anthropic chat endpoints and the C API), the prefix measured for the prompt cache and
the checkpoints, the browser build, activation capture and Heretic. `<｜User｜>` or
`<｜end▁of▁sentence｜>` typed in a message, a system prompt, a tool description or a tool result
is text; so is any special token in a past reply but the eight grounding tags. Raw prompts
(`--raw`, `Engine::complete`, `/v1/completions`) are tokenized whole, special tokens included,
as before, and so are the prompts of every other model. Checked against `tokenize_prompt` with
the checkpoint's `tokenizer.json` (`tools/deepseek41_tokens.py` writes the fixture): the same
ids for 127 prompts, 21565 tokens. 117 are conversations rendered here, whose text and control-token
ranges are the encoder's too: chat and thinking mode, tools with and without a system prompt,
rounds of tool calling, and special tokens spelled in the user message, the system prompt, a tool
description, tool results, a past reply and its call's name and arguments (21 of the 117 have
other ids than their text tokenized whole; the other 96 have the same); 52 with reminders,
tasks, a response format or kept reasoning
([above](#reminders-tasks-response-format-and-kept-reasoning)); and, of the first 65, 16
conversations with past replies and their reasoning (13 in thinking mode: with and without
tools, the reasoning sent back or not, results pending, a reply to continue, grounding tags in
the reasoning; 3 in chat mode, where reasoning sent back is not written), 2 with arguments and
schemas of every JSON kind (nested arrays and objects, non-ASCII text, escapes, floats such as
`1e-05`, `1e+16` and `1.2345678901234567e+30`, booleans, null) and one whose reply ends in
blank lines before its calls, 9 with a system
message among the others, 7 with a reasoning effort, one with a tool in a namespace, and 5
with merged user messages or results sent in another order than the calls. 27 of the 117 are
also rendered a turn at a time (the `*_prompt` methods), with the same parts, and the calls
of the past replies parse back from the rendered text (32 calls; 15 for V4). 10 are the
encoder's five test conversations in both modes, which have fields this format does not
render (tools on a system message among the others): its text and spans, tokenized here. A unit test holds this with the tokenizer cut down to 600 merges
(`deepseek41_tokens_match_encoder`), and with the real one when
`OXINFER_DS41_TOKENIZER` names the checkpoint's `tokenizer.json` or a GGUF file of the model
(`deepseek41_tokens_match_encoder_real_tokenizer`, ignored otherwise): run with the
`tokenizer.json` of `-1214` and with the tokenizer rebuilt from the header of AtomicChat's
AD-MXFP4 GGUF as the loader rebuilds it, the same 16332 ids with both for the 75 prompts the
fixture had then; and for the 127 it has now the same 21565 ids with both, the
`tokenizer.json` of `-1214` and the tokenizer rebuilt from that GGUF's header. On the tiny checkpoint,
engine and server tests check that a spelled token is fed as its bytes, that the next turn of
a thinking conversation reuses the previous prompt but its last token (the generation prompt's
`<think>`, which a closed turn replaces with `</think>`), and that `/v1/messages/count_tokens`
gives the token count of the prompt `/v1/messages` feeds. A control token the tokenizer does
not define is an error that names it, as in `tokenize_prompt` (it used to be encoded as text);
the tiny test tokenizer has `｜DSML｜` and the grounding tags for that. A reply that ends on
tool calls has the text before `\n\n<｜DSML｜` as its text (the DSML block used to be part of
it). On the GGUF run
so far, AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF AD-MXFP4 (433 GB in ten parts, llama.cpp's
layout with the table as a part of the folder, the release's MXFP4 experts), the loader maps
all 1043 tensors, and the model runs on the weights, streamed, on the CPU and on the Metal
decode stream ([below](#deepseek-v41-flash-1214-ad-mxfp4-on-the-real-weights)). Its DSpark draft
(`DeepSeek-V4.1-Flash-1214-DSpark.gguf`) runs on the weights too
([measured](#the-v41-draft-on-the-real-weights)).

unsloth/DeepSeek-V4.1-Flash-1214-GGUF has the 1214 snapshot in the layout of its `-1017`
repository: eleven builds from `UD-IQ1_S` (233.0 GB) to `BF16` (698.9 GB), each with the engram
file as its last part, `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` (7.98 GB) as the draft and
`mmproj-BF16.gguf` for images. The loader maps all 1043 tensors of the five `UD-IQ1_S` parts,
the tokenizer in the first part gives the encoder fixture's ids, and `UD-IQ1_S` runs on the
weights with its draft and its projector, on a DGX Spark
([below](#deepseek-v41-flash-1214-ud-iq1_s-on-the-real-weights-a-dgx-spark)). The larger builds
were not run (`UD-Q2_K_XL`, 335 GB in seven parts, was not fetched: that machine's link gave
5.5 MB/s, 17 hours).

AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF and
AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF are GSQ-RCO builds of the 1214
snapshot ([what they hold and what was checked](#atomicchats-gsq-rco-builds-of-1214-and-the-uncensored-ones)):
six builds each, `:IQ2_XXS-Engram-Q3_K` (222.9 GB), `:IQ1_M` (231.5), `:IQ2_XS-Engram-Q2_K`
(246.1), `:IQ2_XXS` (249.0), `:IQ2_XS` (292.2) and `:Q2_K-Fast` (303.7), in seven parts, with
the 1214 projector and DSpark draft of AtomicChat's other repository at the top level.

```sh
# every part in one folder (233 GB with the engram tables)
./target/release/oxinfer --model unsloth/DeepSeek-V4.1-Flash-1017-GGUF:UD-IQ1_S -p "Why is the sky blue?"
# ISTA-DASLab: the parts and the engram file (231 GB), as run below
./target/release/oxinfer --model ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF:IQ1_M --think -p "..."
# the 1214 snapshot in unsloth's builds (233 GB; `:UD-Q2_K_XL`, `:Q8_0`, ... for the larger ones)
./target/release/oxinfer --model unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-IQ1_S -p "Why is the sky blue?"
# the 1214 snapshot, with the release's MXFP4 experts (433 GB)
./target/release/oxinfer --model AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF:AD-MXFP4 -p "Why is the sky blue?"
# the 1214 snapshot in AtomicChat's GSQ-RCO builds (249 GB), and with the refusal direction removed
./target/release/oxinfer --model AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF:IQ2_XXS -p "Why is the sky blue?"
./target/release/oxinfer --model AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF:IQ2_XXS -p "Why is the sky blue?"
# AtomicChat's 1017 Uncensored: its parts and ISTA-DASLab's DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf beside them, then
./target/release/oxinfer --model DIR/FIRST-PART.gguf -p "..."
```

### Image input

V4.1 takes images (`deepseek41_vision.rs`, as DeepSeek's `inference/vision.py` and
`image_processor.py`): `--image FILE` on the command line, attachments in the engine API,
`image_url` / `image` parts in the server's OpenAI and Anthropic chat APIs, pictures in the web
UI. No video or audio.

- Preprocessing: an image under `min_pixels` (295936, 544 x 544) is scaled up to it; each side
  is rounded up to whole patches of 14 pixels; an image whose span would pass 1024 positions
  gets the largest size of the same aspect ratio that fits. The picture is fitted into that
  size with Pillow's bicubic resize and centered on gray (127), as `ImageOps.pad`; the pixels
  are `(x / 255 - 0.5) / 0.5`, rounded to bf16 as the reference stores them.
  `--max-soft-tokens N` lowers the 1024 (16 at least).
- Tower: a ViT of 32 layers of 1024 over the patches of one image (16 heads, RMS norms, a fused
  query / key / value projection, SwiGLU MLPs of 2816, bidirectional) with 2D rotary
  positions: of the 32 pairs of a head, 16 turn with the patch's row and 16 with its column.
  The aligner concatenates each 3 x 3 block of patches (zeros past the grid) and maps it
  through a two-layer GELU MLP to the text width.
- Prompt: an image of `h` x `w` cells is `h (w + 1) + 2` positions, start, each row of cells
  with a newline, end, all carrying the token `<｜deepseek_image｜>` (129264): the cells take
  the aligner's rows, the three delimiters learned embeddings. The text model routes these
  positions with `bias_vl` and gives them no engram lookup (above). A message's content is
  the list of blocks of DeepSeek's encoder, joined by blank lines, and a span goes where its
  image block is: the content parts of the OpenAI chat API, the content blocks of the
  Anthropic one and the engine's `Message::user_parts` keep the order given (text, image,
  text); attachments without an order (`Message::with_media`, `--image` with one `-p`) go
  first, then the text. On the command line several `-p` give the order: `-p "Look at this."
  --image a.png -p "What is it?"` is text, image, text (with one `-p` the images go first
  wherever they stand). Only an attachment's placeholder gets the image token: `<｜deepseek_image｜>` spelled
  in a message's text is tokenized as text (DeepSeek's encoder refuses such a message). A
  span can be cut across prefill passes.
- Where the tower comes from: for a GGUF model, llama.cpp's projector file (`mmproj-*.gguf`,
  projector `deepseek41v`, 0.97 GB as BF16) beside the model or one folder up, which
  `org/repo:QUANT` fetches with the model; `--mmproj FILE` names another, `--mmproj none`
  turns images off. For a checkpoint in DeepSeek's naming, its own `vision.*`, `aligner.*`,
  `image_start`, `image_end` and `image_newline` tensors. A repository without a projector
  file (AtomicChat's 1017 Uncensored build has none) is text only.

Against DeepSeek's code on the released tower of `-1214` (`tools/ref_deepseek41_vision.py`,
float32 on the CPU; `examples/deepseek41_vision_check.rs`), from both sources: the 266 tensors
of the official safetensors (BF16, 0.97 GB, fetched by byte ranges from the 34 shards that
hold them) and AtomicChat's `mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf` (298 tensors). The two
example pictures of the release as Pillow decodes them, and generated pictures of sizes that
take each branch of the resize plan:

| image (pixels) | patches, cells, positions | safetensors: max abs error / relative L2 | mmproj: max abs error / relative L2 |
|---|---|---|---|
| `carrots.jpeg`, 1024x701 | 74x51, 25x17, 444 | 3.9e-6 / 5.5e-6 | 6.9e-6 / 6.1e-6 |
| `corn.jpeg`, 450x308 | 47x33, 16x11, 189 | 4.5e-6 / 4.9e-6 | 4.0e-6 / 4.5e-6 |
| 126x84 (scaled up) | 48x32, 16x11, 189 | 1.0e-6 / 2.3e-6 | 1.9e-6 / 2.9e-6 |
| 3000x2000 (over the budget) | 112x75, 38x25, 977 | 7.7e-6 / 3.5e-6 | 8.8e-6 / 3.8e-6 |
| 200x1900 | 15x136, 5x46, 278 | 4.8e-6 / 3.7e-6 | 6.6e-6 / 5.3e-6 |
| 4000x90 | 286x7, 96x3, 293 | 2.0e-6 / 3.3e-6 | 2.7e-6 / 3.5e-6 |
| 640x480 | 46x35, 16x12, 206 | 1.3e-6 / 2.4e-6 | 1.3e-6 / 2.4e-6 |
| 37x41 (scaled up) | 37x41, 13x14, 198 | 4.6e-6 / 3.7e-6 | 2.2e-6 / 3.4e-6 |

The embeddings' largest value is 0.71 to 0.78; the cosine with the reference is 1 to eight
digits for every image and for every position of each. The preprocessed patches are the
reference's bit for bit (0 of 0.9M to 4.9M values differ), and the grids and span lengths are
its own. A unit test holds `plan_image_grid` on 23 sizes, and the tiny tower against the
reference on three pictures (`deepseek41_vision::tests`). The tower took 0.8 to 2.8 s an image
on the CPU (32-core Threadripper 9970X), 9.8 s for the 8400 patches of the 3000x2000 one; with
its attention on the GPU (RTX 5080) 5.8 s for that one, max abs error 4.1e-5.

On Metal (Mac Studio M3 Ultra, the projector file, the two example pictures and the six
generated ones of the `-1017` table below): the tower's products run exact on the GPU
(`gpu::exact_here` around the tower, for the thread that runs it): max abs error 1.5e-6 to
7.1e-5, relative L2 2.7e-6 to 2.3e-5, a position's cosine 0.99999991 at least; 0.31 to 0.84 s
an image, 1.88 s for the 3000x2000 one. With the GPU's default products, half-precision
operands with float32 sums, which the tower used before: max abs error 5.0e-4 to 5.1e-2,
relative L2 7.8e-4 to 2.1e-2, cosine 0.99978 at least for an image and 0.987 for its worst
position (the 4000x90 picture; 0.9943 on the 3000x2000 one); 0.28 to 0.75 s, 1.73 s for the
largest, so exact products cost 9% there and under 0.1 s elsewhere. No single product loses
it: with the 3000x2000 picture's relative L2 at 4.2e-3, exact query / key / value projections
alone leave 2.5e-3, exact attention outputs 1.8e-3, exact gate / up projections 3.9e-3, exact
down projections 3.1e-3, the four together 1.6e-4, and the aligner's two the rest. The
attention itself (64-wide heads) is float32 either way. The tiny checkpoint with a picture
file there, default device, before this change: prefill 5.1e-3 / 3.2e-7 (300/300), decode
6.3e-5 / 2.8e-11 (16/16).

The projector files of `-1017` load too: ggml-org's
`mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf` and `-Q8_0.gguf`, unsloth's `mmproj-BF16.gguf`
and `mmproj-F16.gguf`, ISTA-DASLab's BF16 one (298 tensors each, the same settings), and run
against the reference (the two tables below).

The tower of `-1017` is other weights than the one of `-1214` (the same 266 tensors and
`vision.py`; the bytes differ). Against DeepSeek's code on the official `-1017` tensors, the
two example pictures and six generated ones (126x84, 3000x2000, 200x1900, 4000x90, 640x480,
37x41), on the CPU:

| tower | max abs error | relative L2 | cosine: an image, its worst position |
|---|---|---|---|
| official safetensors (BF16) | 4.7e-6 to 2.4e-4 | 3.0e-6 to 6.6e-5 | 1.00000000, 0.9999986 |
| ISTA-DASLab's `mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf` | 2.4e-6 to 2.8e-4 | 3.0e-6 to 7.8e-5 | 1.00000000, 0.9999980 |
| ggml-org's `mmproj-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` (162 tensors Q8_0, 136 F32; 0.52 GB) | 6.2e-3 to 6.5e-2 | 1.0e-2 to 7.9e-2 | 0.99688 to 0.99995, 0.925 |
| the same file against DeepSeek's code on its dequantized weights | 1.3e-6 to 1.9e-4 | 2.8e-6 to 5.6e-5 | 1.00000000, 0.9999991 |

The Q8_0 file's error is its quantization (a tensor is at most 5.7e-3 relative L2 from the
official one), not the tower's arithmetic: the last row. Its worst picture is the 200x1900
one (relative L2 7.9e-2); the two photographs are at 1.0e-2. The largest errors of the first
two rows (2.4e-4, 2.8e-4, on `carrots.jpeg`) are float32 rounding that some positions
amplify: on `-1214`, PyTorch's own float32 and float64 runs differ by up to 6.5e-5 on a
generated 3000x2000 picture, where oxinfer is 2.9e-4 from the float32 run and 2.5e-4 from the
float64 one (relative L2 5.9e-5; 1.8e-5 at most on the other seven pictures).

On a DGX Spark (GB10, aarch64 Linux), the CPU and CUDA (`device: cuda (sm_121)`; the tower's
products exact there too, `gpu::exact_here`), against DeepSeek's code run on that machine
(PyTorch 2.15 float32 on its CPU, the official tensors of each snapshot fetched by byte
ranges), the same eight pictures; the patches are the reference's bit for bit in every run:

| tower | device | max abs error | relative L2 | a position's cosine, at least |
|---|---|---|---|---|
| `-1017` official safetensors | CPU | 5.5e-6 to 3.2e-4 | 4.0e-6 to 9.0e-5 | 0.9999973 |
| | CUDA | 4.8e-6 to 3.8e-4 | 4.4e-6 to 1.1e-4 | 0.9999964 |
| ggml-org's `mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf` and unsloth's `mmproj-BF16.gguf` (the same errors to the digit) | CPU | 4.2e-6 to 3.7e-4 | 3.8e-6 to 1.0e-4 | 0.9999966 |
| | CUDA | 6.4e-6 to 3.7e-4 | 4.8e-6 to 1.1e-4 | 0.9999966 |
| unsloth's `mmproj-F16.gguf` | CPU | 5.1e-6 to 3.6e-4 | 4.0e-6 to 9.9e-5 | 0.9999968 |
| | CUDA | 3.3e-6 to 3.4e-4 | 4.2e-6 to 1.0e-4 | 0.9999970 |
| `-1214` official safetensors | CPU | 3.5e-6 to 3.1e-4 | 3.9e-6 to 7.2e-5 | 0.9999984 |
| | CUDA | 3.5e-6 to 4.4e-4 | 4.2e-6 to 1.0e-4 | 0.9999967 |
| AtomicChat's `mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf` | CPU | 3.6e-6 to 3.3e-4 | 3.4e-6 to 7.7e-5 | 0.9999981 |
| | CUDA | 3.7e-6 to 4.2e-4 | 4.3e-6 to 9.8e-5 | 0.9999970 |
| unsloth's 1214 `mmproj-BF16.gguf` (another run of the reference: the official tensors gave 3.7e-6 to 3.2e-4 / 0.9999983 on the CPU there) | CPU | 3.2e-6 to 3.4e-4 | 3.7e-6 to 8.0e-5 | 0.9999980 |
| | CUDA | 3.5e-6 to 4.3e-4 | 3.9e-6 to 1.0e-4 | 0.9999969 |
| unsloth's 1214 `mmproj-F16.gguf` | CPU | 3.9e-6 to 3.0e-4 | 3.9e-6 to 6.9e-5 | 0.9999985 |
| | CUDA | 3.8e-6 to 2.1e-4 | 4.3e-6 to 5.6e-5 | 0.9999992 |

An image's cosine with the reference is 0.99999999 at least in all of them. The largest
errors are again one picture's (`carrots.jpeg` on `-1017`, the 3000x2000 one on `-1214`); the
others stay under 1.5e-4. An image took 1.4 to 5.7 s on the CPU's 20 cores (17.7 to 18.9 s
for the 3000x2000 one) and 0.5 to 4.7 s with CUDA (13.2 to 13.6 s).

CUDA has no other products to choose for the tower: `gpu::exact_here` changes nothing there.
The CUDA backend has one GEMM per weight format and does not read the setting for it (it
selects among the matrix-vector kernels of decode steps only), so the eight pictures'
embeddings are the same bits with the wrapper and with it taken out (ggml-org's BF16
projector, a build with a switch for this; max abs error 5.5e-6 to 3.9e-4 either way), and
take the same time (0.51 to 2.96 s, 13.15 to 13.27 s for the 3000x2000 one, two runs each).
The half-precision operands that the wrapper keeps away from the tower are Metal's.

ggml-org's `mmproj-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` on the same machine, a second run of
the reference there on that file's weights dequantized by gguf-py (162 tensors; a tensor at
most 5.7e-3 relative L2 from the official one, as above):

| reference | device | max abs error | relative L2 | cosine: an image, its worst position |
|---|---|---|---|---|
| the official tensors | CPU | 6.2e-3 to 6.5e-2 | 1.0e-2 to 7.9e-2 | 0.99688, 0.92536 |
| | CUDA | 6.2e-3 to 6.5e-2 | 1.0e-2 to 7.9e-2 | 0.99688, 0.92535 |
| the file's dequantized weights | CPU | 3.6e-6 to 5.2e-4 | 3.1e-6 to 1.5e-4 | 0.99999999, 0.9999931 |
| | CUDA | 3.7e-6 to 1.0e-3 | 3.1e-6 to 3.0e-4 | 0.99999996, 0.9999725 |

So CUDA runs the quantized file as the CPU does: the error against the official tower is the
quantization's on both (the same figures to three digits, picture by picture), and against
the file's own weights the largest errors are `carrots.jpeg`'s on both (the others: max abs
2.7e-5 and relative L2 1.4e-5 at most with CUDA, 1.8e-5 and 9.2e-6 on the CPU). An image took
1.5 to 5.3 s on the CPU (18.2 s for the 3000x2000 one) and 0.5 to 2.8 s with CUDA (12.7 to
13.0 s).
The tiny tower there, against DeepSeek's code on the folder the unit test writes
(`OXINFER_DS41_VISION_DUMP`, three pictures): max abs error 4.9e-6 to 1.4e-5 (relative L2
5.4e-7 to 1.5e-6) with the CPU and the same figures with CUDA installed, so products of its
size (16 wide) gave the CPU's values; the tower's five unit tests pass on that machine, and
the tiny checkpoint with a picture (`--image`, 34 positions) gives the same 269 prompt ids and
the same 24 greedy tokens with `--device cpu` and `--device cuda`.

File decoding is oxinfer's own, not Pillow's. JPEG files are decoded as libjpeg does by
default (`media.rs`, oxideav-mjpeg's `DecodeOptions::libjpeg_compatible`: the accurate integer
inverse DCT, triangular chroma upsampling, 16-bit fixed-point YCbCr), which gives Pillow's
pixels: 0 of 255 away on the two example pictures and on 45 generated files (4:4:4, 4:2:2,
4:2:0 sampling, baseline and progressive, optimized tables with restart markers, quality 30,
grayscale, CMYK, RGB without a color transform, sizes of 17x9, 3x33 and 1x1, an EXIF
orientation, which Pillow does not apply either; Pillow 13.0 with libjpeg-turbo). The embeddings of the two example
files as oxinfer decodes them are then the table's (max abs error 6.9e-6 and 4.0e-6). With
oxideav's default decoding (a float inverse DCT, luma-guided chroma) the pixels were up to 18
and 32 of 255 away (0.22 and 0.58 on average; up to 133 on a generated 4:2:0 file) and the
embeddings had a cosine of 0.9979 and 0.9922 with the reference's. PNG and BMP files decode
exactly.

End to end on the tiny checkpoint with a tiny tower (`deepseek41_tiny.py --vision`,
`ref_deepseek41.py --image-file`): the rows of the table above with a picture file. The same
checkpoint as GGUF with its tower as a projector file beside it (`deepseek41_gguf.py --mmproj`;
a span of 98 positions, the budget of 1024 a projector file implies): prefill 2.3e-4 /
1.1e-10 (300/300), decode 6.8e-5 / 3.4e-11 (16/16). The prompt of a chat with two images, each
placeholder written once per position, gets the ids of DeepSeek's `encode_case` and
`prepare_vl_inputs` (143 of 143, the official tokenizer). The prompts of 51 chat requests, 41
in the OpenAI form and 10 in the Anthropic one, rendered as `Engine::chat` renders a
conversation (`engine::render_conversation`), are those of DeepSeek's `encode_messages` on
the same blocks, with one position an image (`tools/deepseek41_image_tokens.py`,
`tests/data/deepseek41_image_tokens.json`): images before, after and between texts, two
images, an image alone, text parts only, a text that starts with newlines, two turns,
consecutive user messages, a system message at the start and one among the other messages,
thinking with a past reply's reasoning sent back, and tool results followed by a message
with images, which the encoder merges into one user message (with tools declared and
without, and as an Anthropic `tool_result` block beside an image), images inside tool
results (text and image blocks in both orders, an image alone, two results sent in another
order than their calls, Anthropic `tool_result` blocks with images), and reminders, tasks,
a response format and `drop_thinking`
([above](#reminders-tasks-response-format-and-kept-reasoning)); 10475 tokens with the
tests' small tokenizer, 4931 with the official one and with the one rebuilt from the header of
AtomicChat's AD-MXFP4 GGUF (a test that needs `OXINFER_DS41_TOKENIZER`, a `tokenizer.json` or
a GGUF file). Two more requests spell the placeholder in a message's text: the
encoder refuses them, and here the spelled one is text. Through the engine and the server on
a tiny model written in Rust (`deepseek4::tiny::write_chat_vision`): unit and server tests
hold the rendered prompt, that the reply depends on the picture and not on how the prompt is
cut into passes, that both chat APIs give the same prompt and reply, and that a next turn
reuses the cache past the picture, with the server's default of four sessions. The same tiny
model as a GGUF in llama.cpp's `deepseek41` layout with its tokenizer in the header
(`deepseek4::tiny::write_gguf`) and the tower as a projector file beside it: an engine test
and a command-line test (`--image`, and several `-p` around it) load it and get the
checkpoint's prompt ids and reply; the image token's id is then the placeholder's place in
the GGUF's vocabulary. `tools/deepseek41_gguf.py` writes the checkpoint's tokenizer into the
header too: its file of the Python tiny checkpoint (the official tokenizer)
chats from the command line with the checkpoint's prompt ids and reply tokens, with a
picture (one `-p`, and text, image, text) and without. The web UI's
chat view sends a picture as a data URL in an `image_url` part before the text, streamed with
usage and progress events: a server test sends that request and the next turn's (the same
prompt, reply and token counts as without streaming; the second turn reuses the first's
cache). The page itself in a browser (headless Chromium 1243 driven with Playwright, a server
on the tiny checkpoint with its tower, CPU): a message, a message with thinking on, one with
a PNG chosen in the file input and one with two of them in a new conversation. The four
requests are the ones described (`image_url` data URLs before the text, `reasoning_effort`
`none` or `medium`, the tools, `stream_options` with usage and progress), the server decodes
the pictures (48x32 and 40x40: 30 and 32 positions), each reply renders with the picture's
thumbnail in the user's message and the reasoning in its folded block, and the page logs no
error (the stream's request ends as cancelled once `[DONE]` is read). Two things were wrong
and are fixed: the page sent a past reply back without its `reasoning_content`, which V4.1
keeps in the prompt after the last user message and everywhere with tools (so the reasoning
before a tool call was missing from the next request); and a reply
that ended inside its reasoning kept the label "Thinking…". The tool round was driven with
mocked streams (reasoning, a `get_datetime` call, then a reply): the second request carries
the first reply's `reasoning_content` and `tool_calls` and the tool's result, and the server
takes that request for the tiny checkpoint. The same round with a call the model writes itself
runs through the server without the page (`tests/server.rs`,
`deepseek41_tool_round_with_reasoning_sent_back`): `tool_choice: "required"` holds the tiny
random model to a DSML call of the declared tool (in thinking mode after its reasoning, which
such a model closes by chance: the test takes the first seed with which it does), the reply
goes back with its `reasoning_content` and `tool_calls` and the result in a `tool` message,
and the second prompt (`return_token_ids`) is the first one, then
`reasoning</think>`, the reply's text, the call as the model wrote it,
`<｜end▁of▁sentence｜><｜User｜><tool_result>...</tool_result>` and the generation prompt,
with the first prompt reused from the cache; in chat mode the same without the reasoning.

With the real language model (DeepSeek-V4.1-Flash-1214 AD-MXFP4 and its `mmproj` file, M3 Ultra
with 96 GB, `--model AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF:AD-MXFP4 --temp 0`, Metal and
`--device cpu`, eight runs): the replies describe the pictures. Drawn test pictures of 448 x 448:
a red circle, a blue square and the text "HELLO 42" as PNG ("a red circle on the left, a blue
square on the right, and the text HELLO 42 below them"); a house under a sun as JPEG (sky, sun,
grass, a brown house with a red roof, door and window); two pictures in one prompt (the house,
then a yellow triangle with "STOP": both described, in order); and the ordered form
(`-p "Look at this." --image shapes.jpg -p "What is it?"`). An image is 256 prompt tokens; the
270-token prompt prefilled in 27 s on the CPU and in 46-137 s on Metal in these runs; without
the system prompt (217 tokens) Metal took 48-75 s and takes 21 s since the decode plan lets go
of its wired experts for the pass (see prefill under
[the model's runs](#deepseek-v41-flash-1214-ad-mxfp4-on-the-real-weights)). The expert reads
bound it.

Photographs, the same model and machine: four public-domain pictures from Wikimedia Commons,
"Describe this picture in two or three sentences." (for the plaque: "Read the text in this
picture and say what the object is."), `--temp 0`, with the system prompt:

| picture | size, format | preprocessed to, cells, positions | prompt tokens | the reply |
|---|---|---|---|---|
| Earthrise (Apollo 8) | 2400x2400 JPEG | 1302x1302, 31x31, 994 | 1061 | "the iconic "Earthrise" photograph, showing the blue-and-white Earth suspended in the blackness of space above the gray, cratered surface of the Moon" |
| the Apollo 11 lunar plaque | 873x822 JPEG | 882x826, 21x20, 442 | 513 | the four lines of the inscription word for word, the three astronauts' names and Nixon's |
| an American bison | 2700x1761 JPEG | 1596x1050, 38x25, 977 | 1044 | "A large American bison stands in a grassy field, facing toward the camera with its head slightly lowered", its dark head and lighter hindquarters, the dry weeds around it |
| a portrait of Lincoln | 1086x1400 PNG | 1092x1400, 26x34, 920 | 987 | "a black-and-white portrait photograph of Abraham Lincoln", his beard without a mustache, dark coat and bow tie |

Right on Metal (the tower 0.9-2.3 s an image, prefill 28-33 s, the reply at 5.7-8.1 tok/s) and
on the CPU (the tower 3.3-11.2 s, prefill 24-30 s). On the CPU they were wrong at first: every
reply said that no picture was attached ("only a long string of repeated text"). The prefill
pass of a model with a DSpark draft dropped the image rows, so the image positions were plain
image tokens; the CPU path takes the draft beside the model by default, and `--draft auto` on
Metal did the same. Fixed (`Target::forward_feats` of the model passes the rows on;
`deepseek41::tests::tiny_model` holds the draft's prefill pass against the plain one), and
with the draft the CPU gives the four descriptions above (drafts accepted 29 of 30, 67 of 82,
40 of 41, 39 of 41) and Metal with `--draft auto` the plaque's and the bison's. The drawn
pictures above were run before the CPU path took the draft by default.

The four again on the build with the batched steps and the exact short passes (the Lincoln
portrait this time a 1248x1522 PNG of the same sitting, 1055 prompt tokens), 120 tokens at
most, on Metal and on the CPU, each with the default settings and with `--draft auto`
(sixteen runs; the CPU's default is already the draft, 30 of 31, 73 of 84, 45 of 47 and 39 of
42 drafts accepted; Metal with `--draft auto` 30 of 32, 74 of 83, 34 of 38 and 38 of 43):

- Earthrise: "This is the iconic "Earthrise" photograph, showing the blue-and-white Earth
  suspended in the blackness of space above the gray, cratered surface of the Moon. ..." The
  same text four times.
- The plaque: "HERE MEN FROM THE PLANET EARTH / FIRST SET FOOT UPON THE MOON / JULY 1969, A. D.
  / WE CAME IN PEACE FOR ALL MANKIND", then the astronauts' names with "Astronaut" under each.
  The same text four times.
- Lincoln: "This sepia-toned, oval-framed portrait shows Abraham Lincoln from the chest up,
  turned slightly to his left with a solemn expression. He has dark hair, a full chin-curtain
  beard without a mustache, and wears a dark suit jacket over a white shirt with a dark bow
  tie. ..." The same text four times.
- The bison: "A large American bison stands in a grassy field, facing toward the camera with
  its head slightly lowered. It has a massive, shaggy dark brown head and shoulders that
  contrast with its smoother, lighter brown hindquarters, and short curved horns", and there
  the devices part: Metal (with and without the draft) ends the sentence, the CPU (both runs)
  goes on "are visible on either side of its head." before the same closing sentence about
  the meadow. Both are right. At that token the
  two candidates are 0.055 apart on Metal ("." at log-probability -1.200, " are" at -1.254,
  " visible" at -1.537: the same request to the server with the command line's system prompt
  and `logprobs`, which gives the command line's Metal text); the 1,044-token prompt is read
  with the half-precision products, being longer than 256. Without the system prompt (991
  prompt tokens) Metal, the CPU and the server give one text.

Prefill of the 1,044 to 1,061 tokens took 31.6-33.9 s on Metal and 38.9-40.8 s on the CPU, of
the plaque's 513 tokens 28.2-28.8 s and 30.9-31.0 s; the replies came at 7.3-8.0 tok/s on Metal
(5.6 the plaque's), 6.0-7.0 with the draft there, and 5.2-6.5 tok/s on the CPU.

Through the server (the same instance as below, Metal, no system prompt, so other prompts than
the command line's: 1008, 460, 991 and 1002 prompt tokens), each photograph as an OpenAI
`image_url` data URL to `/v1/chat/completions` and as an Anthropic `image` block to
`/v1/messages`: the two shapes give the same text for each of the four (the second request
found all but its last token cached: 3.8-20 s against 43-51 s), and the four are right: "This
iconic photograph, known as "Earthrise," ...", the plaque's four lines word for word, "A large
American bison stands in a grassy field, facing forward with a thick, dark, curly mane
covering its head and shoulders. ..." and "This sepia-toned, oval-framed historical portrait
depicts Abraham Lincoln from the chest up ...". The process's peak footprint was 7.2 GB, and
swap did not move.

The server on these weights, an instance of its own on the same machine (`oxinfer serve
--listen 127.0.0.1:PORT --no-cluster --model ds=<the AD-MXFP4 folder>`, its state directories
elsewhere, Metal), one request at a time:

- `/v1/chat/completions`, "Why is the sky blue? Answer in two sentences." at temperature 0:
  two right sentences, 15 prompt tokens and 43 of the reply in 10.1 s. With
  `"return_token_ids": true` the 15 `prompt_token_ids` are the ids the command line prints for
  the same message without a system prompt (`--no-system --show-tokens`), and the reply's
  `token_ids` are its text's, the end-of-sentence token last. The command line's reply is the
  same but for one letter, "from the Sun" where the server wrote "from the sun" (twice
  each, and the command line on Metal, on the CPU, with and without the draft and from the
  build before): there the two tokens are near even, 51.905 against 51.765 on Metal steps and
  51.435 against 51.398 on the CPU's (p 0.53 and 0.47, 0.51 and 0.49). What turned it is how
  the prompt was cut into passes: the command line feeds a single message whole (one pass of
  15 tokens), the server feeds a prompt up to its last token and takes a checkpoint there
  (`prompt_checkpoints`, to come back to when the request is sent again), then the last token
  as a step, and the two shapes rounded their activations differently. With the kernels of
  then (`OXINFER_DS4_ACT_PLANES=1 OXINFER_DS4_EXACT_PREFILL=0`): "sun" from the server as it
  starts by default, twice; "Sun", the command line's token, from a new server process with
  `prompt_checkpoints=0` and `--prompt-cache none`, and "sun" again from that process when the
  request is repeated (14 of its 15 tokens cached, the last one a step). Since the passes of
  this family [round to two planes](#deepseek-v41-flash-1214-ad-mxfp4-on-the-real-weights),
  the cut makes no difference: "Sun" from the server in both settings, first request and
  repeat, and from the command line on both devices. (On that prompt: two planes bring the
  two shapes close, not to the same bits, and the command line's own loop now cuts a prompt
  where the engine does, see [the V4 runs](#on-a-dgx-spark-the-real-draft-with-ud-iq1_s).)
- A second turn (the reply sent back, a new question): 72 prompt tokens, 58 of them
  `cached_tokens`, in 9.1 s.
- Streamed with `"reasoning_effort": "medium"` (17 sheep, 5 bought, 9 sold): 47 events, the
  thinking in `reasoning_content` deltas ("17+5=22, -9=13"), then "13 sheep are left." as
  content, a `stop`, and the usage chunk (53 + 45 tokens).
- A tool round: one `get_weather` function, "What is the weather in Paris and in Tokyo right
  now? Call the tool once for each city.": `finish_reason` `tool_calls` with two calls,
  `{"city":"Paris"}` and `{"city":"Tokyo"}` (286 + 67 tokens, 40.8 s); with both results
  sent back as `tool` messages the reply gives both (406 prompt tokens, 353 cached, 12.2 s).
- Pictures: the plaque as an OpenAI `image_url` data URL (456 prompt tokens, 442 of them the
  picture's positions as on the command line; the inscription read word for word), the bison
  as an Anthropic `image` block (base64 JPEG; described rightly).
- `/v1/messages/count_tokens` gives 989 for the bison request and `/v1/messages` 987
  `input_tokens` with 2 `cache_read_input_tokens`, the same prompt; 15 and 15 for the text
  request.
- The draft beside the model is not used (Metal, 22% of the experts cached), and the server's
  log says so with the command line's note; the engine made that choice without a word
  before.

Requests in parallel, the same instance (Metal, `--parallel` at its default of 4, a new
process without the prompt cache for each row, temperature 0, 96 tokens at most): three text
prompts and a drawn picture (384x384, 184 positions, 196 prompt tokens).

| | each request | all |
|---|---|---|
| one after the other | 8.5 s (15 + 43 tokens), 13.2 s (19 + 59), 21.8 s (21 + 96), 25.5 s (196 + 41, the picture) | 69.0 s |
| the first two at once | 23.5 s and 25.3 s | 25.3 s: 102 tokens at 4.0 tok/s, against 21.7 s alone |
| the four at once | 66.0, 71.5, 76.5 and 65.8 s | 76.5 s: 239 tokens at 3.1 tok/s |

Every reply is the reply the request gets alone, the picture's too ("a solid red circle on the
left and a solid blue square on the right ... A solid green horizontal band runs across the
entire bottom edge"). Nothing is gained by running them together here: each conversation runs
its own passes, and they read their experts through the one part cache. The process's own
memory (peak footprint) was 2.1-2.9 GB, its resident set 12-34 GB, and swap did not move. A
streamed reply whose client hangs up (after 10 deltas, 8.1 s in, of 400 tokens asked for)
stops: the same server answered the next request 3 s later in 9.9 s, with the reply it gives
alone.

**With batched steps** (`Plan::pass_each`: the next tokens of the conversations decoding at a
moment as one pass on Metal, each row its conversation's one-token step bit for bit), the same
four requests, three rounds of each row, a new process each, the machine's load average 4 to
12 from its other work; "off" is `OXINFER_DS41_BATCH=0`, the steps one after the other as
before:

| | wall, three rounds | tokens a second in all | what each request saw |
|---|---|---|---|
| one after the other | 66.5 / 67.4 / 67.0 s | 3.5 (236 tokens) | 12.2-12.5 s, 12.4-12.5 s, 15.6-16.9 s, 25.7-26.0 s; decoding at 6.3, 8.1-8.3, 8.7-8.9 and 5.6-5.8 tok/s |
| two at once, off | 23.5 / 22.6 / 22.7 s | 4.56 / 4.72 / 4.71 (107 tokens) | decoding at 6.9-7.3 tok/s together |
| two at once, batched | 21.8 / 21.2 / 21.9 s | 4.90 / 5.04 / 4.87 | 7.7-7.9 tok/s together |
| four at once, off | 69.3 / 68.7 / 68.2 s | 3.40 / 3.44 / 3.46 (236 tokens) | first tokens after 5.3-8.9, 5.7-9.1, 12.4-13.1 and 31.5-33.0 s |
| four at once, batched | 67.8 / 69.5 / 69.9 s | 3.48 / 3.40 / 3.37 | first tokens after 9.2, 5.8-5.9, 12.9-13.2 and 34.1-37.4 s |

Every reply of the twelve runs at once is the reply its request gets alone, the picture's
too. Two conversations gain 6% (4.7 to 4.9 tok/s in all); four gain nothing, and four at once
are no faster than one after the other. What bounds
it is the experts read from storage, which a batch does not spare: each conversation routes
to its own, and the 63 GB cache holds 22% of them. A traced run of the four
(`OXINFER_DS41_TRACE=1`): one after the other, a step takes 177 ms (61 ms of GPU, 94 ms reading
49 missing experts of the 240 it routes to); batched, a step of four takes 673 ms, 168 ms a
token (200 ms of GPU, 50 a token; 440 ms reading 220 missing experts of 863), a step of two 242
ms, 121 a token. The GPU's share falls as it should and the reads take its place, at about 2
ms an expert either way. The process's peak footprint was 2.2 GB with
two requests and 3.4-3.9 GB with four or one after the other, its resident set 12.8-39 GB
(58-82 GB at its largest, the mapped weights), and swap did not move (3,142 MB used
throughout).

The server's log now says what it loads: `[loading ds (chat, 433.0 GB of weights)]`, then
`[loaded ds in 0.2s: streamed, 8.0 GB resident, 289.5 GB of experts read on demand through a
63.3 GB cache]` (it said `~0.0 GB`: the size of a split GGUF's first file, which holds the
header). The loaded model counts in the memory budget for what it keeps, 8.0 GB (`memory` in
`/api/web/status`; the page said "Loaded, 6 MB of memory").

The web page on that instance, driven by a headless Chromium (on another machine, through a
forwarded port; temperature 0, 160 tokens at most, 400 for the tool round): a question (the
page's system prompt makes it 607 prompt tokens; a two-sentence answer of 73 tokens), the
drawn picture attached to a new conversation (793 prompt tokens; "The picture shows a red
circle on the left and a blue square on the right, both on a white background with a green
horizontal band along the bottom."), "Let the model think first" (the folded Thought block
holds "Simple: 17 + 5 - 9 = 13.", the reply "17 + 5 = 22, then 22 − 9 = **13 sheep** left.")
and "Let the model use tools" (the model called `run_javascript` with `return (123456789n *
987654321n).toString();`, the page ran it and showed the call and its result, and the second
request answered 121,932,631,112,635,269: two requests, 62 s). The page showed 11-15 prompt
tokens a second for a prompt read whole and 5.6-6.2 reply tokens a second (figures taken
where the browser's machine, under other load, kept up with the stream). No page error and
no console error in that run; the browser reports two of the five streams as aborted, which is
the page closing a stream at its `[DONE]`. In an earlier run of the same steps one poll of
`/api/web/status` ended in a connection reset (a console error); 300 requests of it on the
machine and 300 through the forwarded port, during a generation, did not show it again. The
page's system prompt carried the time the page was opened, so a question asked again from a
page opened anew was another prompt: at temperature 0 the first question's second sentence
ended differently in two such runs, and so did the thinking reply. Within one page the
conversations share that prompt, and the picture's conversation, coming after the first
question's, had its first token after 20 s (58 s when the question had not come first).

The page's prompt now ends with the date and carries no time of day (`dateLine` of
`web/src/lib/tools.js`; `get_datetime` gives the time). The time stood in the third line of
the environment list, before the tools note and the tool declarations. Measured with the
page's request rebuilt by a script (its system prompt for this machine, its two tools, "Why
is the sky blue? Answer in two sentences.", temperature 0, 48 tokens, one server process per
style):

| the prompt | request | prompt tokens, cached | first token | reply |
|---|---|---|---|---|
| with the time | the page opened at 10:00:00 | 580, 0 | 37.1 s | "The sky is blue because air molecules scatter sunlight much more strongly at short wavelengths ..." |
| | opened again at 10:07:31, the same question | 580, 0 | 38.1 s | "Sunlight is a mix of all colors, and when it enters the atmosphere ...": another reply |
| | the same page, another question | 582, 567 | 4.2 s | |
| with the date | the page opened | 572, 0 | 36.4 s | "The sky is blue because air molecules scatter sunlight ..." |
| | opened again the same day, the same question | 572, 571 | under 0.1 s (1.3 s in all) | the same reply |
| | another question | 574, 559 | 4.6 s | |

So a page opened anew read its whole prompt again (nothing of it was cached) and could answer differently; it
now costs what a new question in an open page costs, until the date changes.

```sh
./target/release/oxinfer --model AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF:AD-MXFP4 \
    --image photo.jpg -p "What is in the picture?"
```

### On the real weights

ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF IQ1_M (120.7 GB of backbone in five parts and
the 110.6 GB engram file), on an M5 Max with 137 GB of memory, Metal, against llama.cpp master
(`deepseek41`, CPU) on the same file. The checkpoint does not fit in memory, so it is streamed:
5.4 GB stays resident, the 115 GB of routed experts are read on demand through a 90 GB page
cache, and the engram rows are mapped. The process's resident set is about 100 GB (mapped page
cache); its own memory (peak footprint) is 6.7 GB at 8k tokens and 9.7 GB at 128k.

- Greedy decoding: on six prompts (chat, thinking, French, code, a 560-token wikitext excerpt),
  the same 33 tokens as llama.cpp at every step (mean KL 0.0002-0.0045, top-20 overlap 19 of
  20). The chat template renders the same bytes as llama.cpp's Jinja template.
- Perplexity, wikitext-2 test, 16 chunks of 512 (llama-perplexity's chunking and scoring,
  `deepseek4_check --ppl`): 2.9751 against llama.cpp's 2.9774, the running value within 0.9% after every chunk;
  the 287,597 token ids of the whole file are identical. (A first run gave 2.6747: the check
  put a BOS in front of each chunk while this GGUF says `add_bos_token = false`, which
  llama-perplexity follows. With a BOS the model predicts this text better; the tool now follows
  the header.)

Long prompts: a passphrase hidden 2% into wikitext (`Read the following text carefully` ... the
text ... `What is the secret passphrase?`), chat template, greedy. "Load" is the machine's load
average at start and end (other jobs shared the machine).

| prompt | prefill | decode | passphrase | peak footprint | load |
|---|---|---|---|---|---|
| 7,666 tokens | 86.6 tok/s (89 s) | 13.9 tok/s | found | 6.8 GB | 10.0 / 8.5 |
| 32,287 | 73.4 tok/s (7.3 min) | 8.7 tok/s | found | 8.2 GB | 3.2 / 16.3 |
| 126,134 | 65.6 tok/s (32 min) | 8.5 tok/s | found | 9.7 GB | 3.0 / 15.7 |
| 1,004,522 | 44 tok/s average over the first 546,816 (3.4 h), then stopped | not reached | not reached | 20.3 GB | 7.2 / 15.9 |

(Before the cache change below; with it, the 32k prompt reads at 79.4 tok/s. The 126k prompt on
the code before the GPU attention and the indexer changes: 37.9 tok/s, 55 min.)

(Decode is that of the 9 tokens of the answer, with prompt-lookup drafting; a short prompt on a
cold page cache decodes at 2.4-5 tok/s, the experts coming from storage. Those figures predate the
round [below](#decode-and-prefill-against-llamacpp).)

Context memory: per position, the window keys of the last 128 positions (a constant), the
compressed keys of the four key-source layers (512 floats; layers 2, 8 and 14 at rate 2, layer
20 at rate 1: 5 KiB per position in f32) and their index keys (128 floats: 1.25 KiB), and the
engram id (4 bytes): **6.25 KiB per position, 6.4 GB at 1,048,576 tokens**, f32 throughout.
llama.cpp allocates a 40 KiB-per-position window cache (f16, 40 layers) for the whole context
plus its compressed caches: about 45 GB at 1M.

So a 1M-token context fits beside the streamed weights (5.4 GB resident + 6.4 GB of context +
the prefill's scratch). Time is the limit: the cost of a prompt token grows slowly with the
context (the indexers score every compressed key; attention itself reads a fixed 512 chosen
keys and the window).

A 1,004,522-token passphrase prompt (the same test, the passphrase 2% in) was started and
stopped by hand after 3.4 hours, at 546,816 tokens (54%), when the machine had to stop: no
crash, but **no recall result at 1M**. Measured on the way (load average 7 at start, 13-23
during the run from other jobs):

| tokens read | time | rate of the last 2048 | peak footprint |
|---|---|---|---|
| 32,768 | 7.1 min | 73 tok/s | |
| 131,072 | 33 min | 57 tok/s | |
| 262,144 | 78 min | 43 tok/s | 12 GB |
| 393,216 | 2.25 h | 34-37 tok/s | 15 GB |
| 524,288 | 3.25 h | 35-39 tok/s | 16 GB |
| 546,816 | 3.42 h | 35.5 tok/s | 20.3 GB (process peak) |

The resident set stayed at ~100 GB (mapped page cache; 101 GB at most). The process's own
memory grew faster than the 6.25 KiB of context per token (about 20 KB per token: growing
buffers and the allocator's free memory; not chased). A straight-line fit of the time per token
against the position (14.1 ms + 0.031 ms per thousand positions over this run; the rate held at
~35-39 tok/s past 350k) puts the whole 1M prompt at about 8.3 hours, the last chunks near
22 tok/s; the 126k run's fit (12.7 + 0.041) gave 10 hours. Decode at 1M was not reached; at 126k
it is 8.5 tok/s.

So: a 1M context allocates and runs on this machine, and its first 547k tokens were read
without trouble, but finding a fact across the full 1M was not measured; the deepest recall
measured is 126k.

Prefill speed, the changes behind those figures:

- The prefill attention reads, per query, its window and the 512 compressed keys its indexer
  chose. On the CPU the scores and outputs of 32 queries are GEMMs over the union of their keys
  (it used to be every compressed key); on Metal (`metal_ds4.rs`), blocks of 256 queries share a
  table of their keys and each head reads only its query's rows (`OXINFER_DS4_GPU_ATTN=0`: CPU).
  Same greedy tokens as the CPU path, mean KL < 1e-4. 32k prompt: 41.6 -> 68.6 tok/s.
- The indexers score blocks of 64 queries against tiles of 8192 keys (the scores held stay
  bounded at any context), and after V4.1's candidate layer a query scores only the keys of its
  2048 candidate blocks instead of all of them.
- Streamed, a prefill chunk of 256 tokens routes to nearly every expert of every layer and reads
  them again (about 50 GB a chunk): a streamed DeepSeek V4 / V4.1 prefills in chunks of at least
  2048 tokens (`deepseek4::STREAM_PREFILL_CHUNK`; `--prefill-chunk` / `prefill_chunk` above it
  are kept). 8k prompt: as fast as 8192-token chunks, with 6.6 GB of peak memory instead of 17.
- Streamed experts are cached in the page cache up to a budget (90 GB here), least recently used
  first. A prefill chunk uses nearly every expert of every layer, chunk after chunk: a cycle
  over 115 GB, in which least-recently-used evicts each expert just before its next use. A pass
  that uses at least half of a layer's experts now only fills free room in the cache (decode
  steps keep least-recently-used). 32k prompt, back to back: 79.4 tok/s against 74.6, 82% of the
  experts needed found cached instead of 51%, 300 GB read from the SSD instead of 717.

Tried and not kept (32k prompt unless said): reading the next layer's 384 experts ahead whole
during a big pass (8k: 82.9 tok/s against 86.6; 32k: 76.4 against 73.4, but 1840 GB read from the
SSD instead of 717: the read-ahead defeats the page cache); 8192-token chunks (75.7 tok/s against
73.4, 441 GB read instead of 717, but 21.6 GB of peak memory instead of 8.2 and a colder cache
after the prefill).

#### DeepSeek-V4.1-Flash-1214 UD-IQ1_S on the real weights, a DGX Spark

unsloth/DeepSeek-V4.1-Flash-1214-GGUF `UD-IQ1_S` (233.0 GB in five parts: 115.4 GB of routed
experts, the 110.6 GB engram file as the last part) on a DGX Spark (GB10, 20 cores, 124 GB of
unified memory, aarch64 Linux, an NVMe disk that reads 8.5 GB/s), on the CPU (`--device cpu`)
and with CUDA, against llama.cpp `a10292098` (CPU build, mmap, `--no-repack`) on the same
files. Other jobs ran on the machine (load average 8-17 through the runs).

- `--model unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-IQ1_S --download-only` fetched seven files
  and nothing else of the repository: the five parts, `mmproj-BF16.gguf` (0.97 GB) and
  `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` (7.98 GB), each with its SHA-256 checked before
  it takes its name (the 49.1 GB part: 31 s of `sha256sum` from the page cache, the hub's
  digest). `mmproj-F16.gguf` is not fetched by the spec. A second `--download-only` started
  beside the first waited for each file ("waiting for another download of ...") and wrote
  nothing of its own. The link gave 6-10 MB/s (29,000 s for the whole).
- Streamed with the default budget (91 GB): 6.1 GB resident, 7.93 GB read per token, the
  experts read on demand through an 84.5 GB part cache (73% of them). The process's own memory
  (anonymous) is 0.6-1.3 GB on chat prompts, 1.8 GB with two images and 2.8-3.0 GB on the 7k
  and 16k prompts; its resident set with the mapped page cache 47-95 GB. With CUDA a pass of
  2,044 tokens holds 7.5 GB more of the unified memory while it runs (the experts' copies).
- Chat with the default settings, each on the CPU and with CUDA: plain, `--think` (17 x 23 =
  391 after its reasoning), `--tools` (one `calculate` call, 1234 x 5678 = 7,006,652), two
  calls in one reply (`calculate` with `get_current_datetime`; two `calculate` calls with
  `--think`), both run and both results in the next turn; `--image` with a PNG and a JPEG
  photograph (corn, carrots), the two in one prompt (each described, in order), and a drawn
  JPEG after a first `-p` (a red circle, a blue square, the text "HELLO 42" read). The
  passphrase is found in a 7,079-token and in a 16,052-token prompt.
- CPU and CUDA give the same text on six of the eleven prompts (thinking, the three tool
  prompts, the PNG, both long prompts) and texts that part within the reply on five. No
  product is less precise on either: the residual stream of a 68-token prompt stays within
  1e-4 of the float pass's (`OXINFER_PREFILL_GEMM=f32`, `deepseek4_check --layers`) on both
  until one router picks another expert, at layer 25 on the CPU and at layer 4 with CUDA
  (7e-2 to 9e-2 from there on at the positions it touches); with float activations CUDA
  stays within 4e-5 through the 40 layers. On the four short prompts below the two give the
  same 34 tokens. (Which choices turn, on what margins, and what the exact prompt gives:
  [CUDA against the CPU](#cuda-against-the-cpu-two-int8-planes-and-the-routers-ties-december-16),
  below.)
- Greedy decoding against llama.cpp, 33 steps a prompt, the same ids fed to both (the chat
  template's, which starts with the BOS; raw text with a BOS in front). Code: 34 of 34 steps
  the same token (mean KL 1.8e-4). French: 24, then llama.cpp's two candidates are 0.028
  apart in logit (mean KL 1.4e-2 until there). Chat: 21, parting at a margin of 0.011 (mean
  KL 2.3e-3). Thinking: 17, at a margin of 0.012 (4e-3). The distance is the rounding of
  activations to one int8 plane, which llama.cpp does and this family's CPU path no longer
  does: the default path is within 3e-9 (mean KL) of float activations
  (`OXINFER_DS4_ACT_PLANES=3 OXINFER_PREFILL_GEMM=f32`) on the French and the chat prompt, and
  one plane (`OXINFER_DS4_ACT_PLANES=1 OXINFER_DS4_EXACT_PREFILL=0`) is 9.4e-3 and 2.8e-2 from
  them, as far as llama.cpp is (1.4e-2 and 2.3e-3). llama.cpp decodes these at 1.4-2.9 tok/s.
- Perplexity, wikitext-2 test, chunks of 512 with a BOS as each chunk's first token
  (`deepseek4_check --ppl ... --bos`; llama-perplexity with `--override-kv
  tokenizer.ggml.add_bos_token=bool:true`; the first 14,045 ids of the text are the same in
  both, `llama-tokenize`), 32 chunks: **3.1371 against llama.cpp's 3.1582** (-0.67%, standard
  error 0.38%; the chunks differ by -5.6% to +3.0%, ours the lower one on 20 of 32). CPU
  against CUDA, 16 chunks: 2.7786 and 2.7781 (chunks within 0.6%). The 32 chunks take 796 s
  here and 1,065 s with llama.cpp.
- The server (`oxinfer serve` on a loopback port with its own state directories): a chat
  completion and its second turn (25 of 39 prompt tokens from the cache), streamed thinking
  (`reasoning_content` deltas, then the content), a tool round with two calls in one reply and
  their results used (349 of 407 tokens cached), `count_tokens` equal to `/v1/messages`'
  `input_tokens` (15), two images in one request and a second turn (691 of 702 cached).

Speed, the final build (tok/s; the prompt's tokens include the system prompt):

| prompt | CPU prefill | CUDA prefill | decode, CPU / CUDA |
|---|---|---|---|
| 68 tokens (after another prompt: 0.6-4.9 GB read) | 13.0 | 11.4 | 7.0 / 6.6 with the draft |
| 443-479 tokens (three tool prompts, 11-14 GB read) | 18.1-18.5 | 19.1-19.4 | 6.7-7.7 / 6.8-7.5 without (`--tools`) |
| 253-702 tokens with one or two images (6-15 GB read) | 14.9-20.6 | 16.3-21.9 | 7.2-9.2 / 7.6-8.5 with the draft |
| 7,079 tokens (70-73 GB read) | 17.7 (401 s) | 19.4 (366 s) | |
| 16,052 tokens (140-143 GB read) | 15.6 (1,030 s) | 17.8 (900 s) | |
| 128 tokens after a 10- to 24-token prompt, warm, no draft | | | 8.7-8.9 / 8.7-8.9 |

Decode steps run on the CPU with either device (116 ms a warm step: the experts 52, the
attention's output projection 29, `wq_b` 12; 240 experts a token, 1.8 GB of them), so the two
columns agree; llama.cpp on the CPU gives 1.4-2.9 tok/s. With CUDA the dense products of a
prompt pass and, from 24 rows an expert on, the routed experts run on the device. Two changes
came out of these runs:

- The parts a pass waits for are read by up to 16 threads off Apple (two before, each a
  `pread` filling the page cache at about 1 GB/s whatever the disk gives): a 519-token prompt
  on a cold cache (`--cold-start`, 70 GB read) 94.9 s -> 38.6 s (stalled 68.5 s -> 12.2 s; 8
  readers 47.6 s, `--stream-io advise` 94.5 s); on the CPU the 7,079-token prompt 456 s ->
  401 s and the 16,052-token one 1,147 s -> 1,030 s (with CUDA and the experts on the CPU,
  476 s -> 389 s).
- GGUF experts had no GEMM on CUDA (a prompt's experts ran on the CPU). They take the exact
  ggml GEMM as the copies of one pass (2.9 GB a layer here) when the pass gives each routed
  expert 24 rows or more: 2,044 tokens 94-99 s -> 84-85 s, 7,079 tokens 389 s -> 361 s; at 519
  tokens (8 rows an expert) the copies cost 30% and the experts stay on the CPU.

What a warm 2,044-token CUDA pass spends is still mostly the experts (17 of 45 ms a token),
the attention's output projection (10) and attention (9); the dense products' results came
back at about 1 GB/s (9.4 s of the 92), which is why CUDA with the experts on the CPU was no
faster than the CPU alone (94 s against 95-96 s). That was not the driver's copy
([the prompt's page faults](#the-prompts-page-faults-huge-pages-december-16), below).

The draft (`dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`, used by default: the steps run on the
CPU). 128 greedy tokens without the system prompt or prompt-lookup drafting, three
interleaved rounds, the same text from every run of a prompt (21 of 21), tok/s warm (rounds
2 and 3; the first run after another prompt reads 7.3-7.7 GB of experts and gives 6.9-7.0):

| | "Why is the sky blue?" | a Python function | a short story |
|---|---|---|---|
| drafts accepted; tokens a target pass | 62 of 69 (90%); 1.95 | 87 of 91 (96%); 3.17 | 38 of 49 (78%); 1.43 |
| CUDA, `--no-draft` | 8.7-8.8 | 8.8 | 8.8-8.9 |
| CUDA, default (the draft) | 9.9-10.7 | 12.2-12.7 | 8.3-8.9 |
| CUDA, `OXINFER_CUDA_PLAIN_DECODE=1` (a discrete card's rule: no draft) | 8.7-8.8 | 8.8 | 8.8-8.9 |
| CUDA, `OXINFER_CUDA_PLAIN_DECODE=1 --draft auto` | 10.3-10.4 | 12.2-12.4 | 8.6-8.7 |
| CPU, `--no-draft` | 8.8 | 8.8 | 8.8-8.9 |
| CPU, default (the draft) | 10.3 | 12.3-12.5 | 8.7 |

So the default is the faster choice on two of the three texts (+17% and +40%) and even on
prose, where a verification pass yields 1.43 tokens and costs 1.6 plain steps. A device that
prefers plain decoding lost those 17% and 40% by dropping the draft, since V4.1's steps run
on the CPU there too; so V4.1 now keeps its default draft on such a device, and fetches it
(`dspark::Steps::Metal`: the device's rule with Metal, the CPU's elsewhere; the table's row
above with `OXINFER_CUDA_PLAIN_DECODE=1` is from before that change). With the part cache holding 20% of the experts (`--cache-budget-gb 30`,
23 GB of 115) plain decoding gives 3.8-3.9 tok/s and the draft 4.9 (sky) and 6.2 (Python),
two rounds, the same text: on CPU steps the draft also pays when storage bounds the step.
`OXINFER_CHECK_SPEC=1` reported no difference between a verification pass and one-token
steps on either device (40 and 65 rounds), and `dspark_check --k 5 --gen 128` gives the plain
tokens with 79 of 231 drafts accepted at five drafts a round without the cutoff (6.7 against
8.8 tok/s: the default's three drafts with the 0.85 cutoff are the better setting).

Not run: the larger builds, a discrete CUDA card (its rule was emulated), and a GGUF
checkpoint small enough to be resident (its experts stay on the CPU with CUDA: the mapped
run below).

##### The device self-check on these files (December 19)

The checkpoint streams, so its load leaves the device self-check out and says so
([platforms](platforms.md#on-cuda)); `OXINFER_GPU_CHECK_STREAMED=1` runs it. Measured on the
same Spark with the DSpark draft, `-p "Name three colors." --max-tokens 16 --temp 0
--prompt-cache none`, three runs each, the files in the page cache as far as they fit: 6.11
to 6.41 s without the check and 11.08 to 11.76 s with it (80% more), the check itself 5.33
to 5.36 s (one pass of 32 tokens: 2.65 to 2.68 s on the device, 2.47 to 2.49 s on the CPU;
14.5 s and a run of 40 s the first time, from storage). A sound device is 0.00000 nats from
the CPU there and its logits 0.00001 of their spread apart; with `OXINFER_CUDA_WRONG=1`
15.09 nats and 1.66, the device taken out of use and the reply ("Red, blue, and green.")
that of the sound run and of `--device cpu` (6.22 s). `oxinfer doctor --model` takes 67 s
and reads 0.00000 on that pass. At 80% of a short run the check stays a switch for this
family.

##### The prompt's page faults: huge pages (December 16)

The copy-back timed apart (`dtoh` in `cuda.rs`, a 463-token prompt, the 3.0 GB of results of
its dense products): 1.29 to 1.33 s writing the destination's pages before the copy (the
driver fills pages that are not in the page table yet slowly, so they are written first) and
0.19 s copying. Every result is a buffer the allocator just mapped, and its first write
faults 4 kB at a time. This machine gives transparent huge pages to the memory that asks
(`/sys/kernel/mm/transparent_hugepage/enabled`: `madvise`; kernel 6.17, glibc 2.39): with
`madvise(MADV_HUGEPAGE)` on the destination the same writes take 0.14 s (the copy-back
1.57 to 1.74 s -> 0.38 s, the prompt 23.8 to 24.0 s -> 22.2 s). The copy-back is one buffer
of many, on the CPU too: with glibc's switch for all of them
(`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`) a 2,496-token prompt went from 127 s to 89 s on the
CPU and from 103 s to 73 s with CUDA (one round each; the attention's output projection 9.2
-> 3.0 ms a token, attention 10.4 -> 7.7).

So the CLI's allocator asks for huge pages itself (`oxinfer::huge_alloc::HugeAlloc`: the
system allocator with that `madvise` on allocations of 4 MB or more; Linux;
`OXINFER_HUGE_PAGES=0` turns it off), and CUDA's copy-back destinations take the hint
whatever the allocator. One prompt, one new token, `--no-system --no-draft --no-lookup
--prompt-cache none`, the part cache warm (a 7,079-token pass first), three rounds in turn,
load 10 to 19 from the job itself, seconds for the prompt:

| prompt | CPU before | CUDA before | CPU now | CUDA now |
|---|---|---|---|---|
| 519 tokens | 27.5 to 27.6 | 26.6 to 26.8 | 20.5 to 20.7 | 18.6 to 18.7 (27.8 tok/s) |
| 2,042 tokens | 97.1 to 97.7 | 84.9 to 85.3 | 68.2 to 68.4 | 55.0 to 55.4 (36.9 to 37.2 tok/s) |
| 7,078 tokens | 410 to 415 | 370 to 380 | 291 to 297 | 243 to 247 (28.7 to 29.1 tok/s) |

Both lose a quarter to a third of their time, and CUDA is now 9%, 19% and 17% under the CPU
alone (3%, 12% and 9% before). Other families keep their results and speed: on the other
Spark the logits of 48 greedy steps are byte-identical before and after on Qwen4-35B-A3B
UD-Q4_K_M, Qwen3.5-0.8B and Qwen3.8-27B UD-Q4_K_M, on the CPU and on CUDA, and
`parity_bench` on Qwen4-35B-A3B UD-Q4_K_M (resident, device plans; best of 3, three rounds,
load 6 to 20) gives pp512 1968 to 1991 -> 1976 to 1994, pp4096 2341 to 2357 -> 2344 to 2365
and tg128 59.3 to 59.5 -> 59.4 on CUDA, pp512 139.5 to 144.0 -> 144.5 to 144.9, pp4096 96.0
to 103.1 -> 102.1 to 104.7 and tg128 23.0 to 23.3 -> 22.7 to 23.6 on the CPU.

##### CUDA against the CPU: two int8 planes and the routers' ties (December 16)

Eleven prompts through the chat template (the sky, a Python function, a story, French, two
with `--think`, three with `--tools`, and the 519- and 2,042-token texts above), 200 greedy
tokens each (`deepseek4_check --greedy --all`), run four ways: on the CPU and with CUDA, each
with the default prompt kernels and with `OXINFER_PREFILL_GEMM=exact`. Every run against the
CPU's float pass (`OXINFER_PREFILL_GEMM=f32`) over the prompt and the run's own tokens: the
mean KL over the prompt's positions, and the step at which the text leaves the CPU's exact
one. Same Spark, one job at a time, load 15 to 19 from the job.

| prompt (tokens) | CPU | CPU exact | CUDA | CUDA exact | text against the CPU's exact: CPU, CUDA, CUDA exact |
|---|---|---|---|---|---|
| sky (63) | 1.9e-2 | 1.3e-10 | 1.3e-8 | 1.9e-2 | 28, same, 28 |
| code (75) | 2.5e-6 | 0 | 2.0e-2 | 2.0e-10 | same, 86, same |
| story (73) | 2.5e-6 | 0 | 1.7e-2 | 1.9e-10 | same, 178, same |
| French (72) | 3.1e-7 | 0 | 2.8e-2 | 1.8e-10 | same, 129, same |
| thinking (90) | 7.2e-8 | 0 | 4.9e-8 | 4.7e-10 | same, same, same |
| thinking (104) | 6.3e-8 | 0 | 4.3e-8 | 2.1e-10 | same, same, same |
| tools (439) | 4.1e-2 | 0 | 6.4e-2 | 2.3e-10 | same, 47, same |
| tools (444) | 4.0e-2 | 0 | 6.4e-2 | 3.0e-10 | 55, 57, same |
| tools (445) | 4.0e-2 | 0 | 6.4e-2 | 3.3e-10 | 46, 46, 91 |
| 519-token text (572) | 1.8e-1 | 0 | 1.2e-1 | 6.6e-10 | 74, 71, 77 |
| 2,042-token text (2,095) | 1.1e-1 | 4.4e-8 | 5.8e-2 | 3.1e-4 | 0, 0, same |

A prompt of up to 572 tokens is either within 3e-6 of the float pass or 1.7e-2 and more from
it, with another top token at 2 to 97 of its positions (float margins of 0.03 to 0.37 at the
first of them): one router's choice between two experts whose scores are equal to the fifth
decimal, and every choice after it. `OXINFER_DS4_ROUTE_TRACE` on the prompts of 75, 439 and
63 tokens, each run's routes against the float pass's (3,080, 17,640 and 2,600 choices; 232,
1,103 and 207 of them with a margin under 0.001):

| | 75 tokens | 439 | 63 |
|---|---|---|---|
| CPU, two planes (the default) | 3 choices other than the float pass's | 3,441 | 343 |
| CPU, three planes (`int8x3`) | 0 | 0 | 0 |
| CPU, `exact` | 0 | 0 | 0 |
| CUDA, default | 410 | 5,305 | 0 |
| CUDA, three planes | 0 | 0 | 0 |
| CUDA, `exact` | 0 | 0 | 343 |
| CUDA, `OXINFER_DS4_GPU_EXACT=255`, and `OXINFER_METAL_MMA=0` | 410 | 5,305 | 0 |

The first choice to turn is at layer 3, position 16 (CUDA at 75 and 439 tokens, the CPU and
the exact CUDA pass at 63: it is in the default system prompt, so in every prompt with it),
at layer 1, position 210 of the tools' prompt (both) and at layer 24, position 51 (the CPU at
75 tokens): each prints a margin of 0.00000 in the float pass (under 5e-6; the next ones
0.0007 to 0.003, after the residual has moved). A run is the same when repeated. So CUDA's
products are exact here (its precision switches change no choice), and what parts CUDA from
the CPU is the CPU's two int8 planes on the products a CUDA pass leaves to it (the
attention's output projection, the experts of a pass that gives them under 24 rows each),
which round other operands than a pass on the CPU alone and turn another of the ties.
`--prefill-gemm exact` reaches them: the CUDA prompt is then 2e-10 to 7e-10 from the float
pass (3e-4 at 2,095 tokens, 6 positions of 2,094 with another top token), and its text is the
CPU's exact one on 8 of the 11 prompts (3 by default) and the CPU's default one on 7 (2 by
default). The three that still part: the sky's 63 tokens, where the exact CUDA pass and the
CPU's default take one side of the layer-3 tie and the two others the other (the one pass
here under 64 tokens, which take the routers' logits as row dot products instead of one
GEMM); a tools prompt at step 91, where the float pass's two candidates are 0.009 apart in
logit; and the 519-token text at step 77, where they are 0.0000 apart. Near ties, then, in a
router or in the logits. The default CUDA prompt's eight follow from a tie turned in the
prompt: the float pass over each text has 0.015 to 0.78 between its two candidates at the
step where the text first takes the other.

Three planes (`--prefill-gemm int8x3`) over the same eleven: the prompts of up to 572 tokens
are 2e-10 to 1.5e-9 from the float pass on the CPU and with CUDA, the 2,095-token one 1.2e-3
and 1.3e-2 (21 and 58 positions with another top token, 6 on CUDA's exact kernels), and the
text is the CPU's exact one on 10 of the 11 either way (the CPU's parts on the 519-token text
at step 74, CUDA's on a tools prompt at step 176).

What the kernels cost, the prompt's seconds, three rounds in turn (one new token, as above):

| | 519 tokens, CUDA | 519, CPU | 2,042, CUDA | 2,042, CPU |
|---|---|---|---|---|
| default (two planes) | 18.9 to 19.1 | 20.6 | 55.5 to 55.8 | 68.5 to 69.1 |
| `int8x3` | 22.3 to 22.4 | 25.8 | 56.3 to 57.0 | 86.1 to 86.3 |
| `exact` | 23.9 to 24.0 | 27.4 to 27.5 | 55.6 to 55.8 | 87.5 to 87.6 |

The exact kernels take 21% of the prompt speed at 519 tokens with CUDA and three planes 15%
(18% at 439 tokens and 20% at 75 in one run of the check tool each, where the exact ones take
24% and 38%; on the CPU 25% and 20% at 519 tokens, 22% and 20% at 2,042), so both stay a
choice there (`--prefill-gemm exact` or `int8x3`). At 2,042 tokens with CUDA they cost
nothing: the pass's experts run on the device (32 rows each), and the CPU keeps only products
whose exact kernels are as fast. So a prompt with such a pass takes the exact kernels by
default, from that pass to its end (`DeepSeek4Model::device_experts`: the passes of 1,536
tokens and more with CUDA and GGUF experts, and the shorter last pass of the same prompt,
which would otherwise turn ties of its own: 23 choices of the 47 tokens after the first 2,048
here). The 2,095-token prompt's default pass then routes as the one under `--prefill-gemm
exact` (0 of 83,840 choices apart; 22,352 of them were not the CPU's exact pass's before, 177
now, the first at layer 22), is 3.1e-4 from the float pass and gives the CPU's exact text.
The prompt's seconds, before and now, three rounds in turn (two at 7,078 tokens):

| prompt | passes | before | now | `--prefill-gemm exact` before |
|---|---|---|---|---|
| 519 tokens | 519 | 18.7 | 18.6 (unchanged: two planes) | 23.9 to 24.0 |
| 2,042 | 2,042 | 55.1 to 56.0 | 55.3 to 55.8 | 55.6 to 55.8 |
| 3,138 | 2,048, 1,090 | 97.0 to 98.4 | 99.1 to 101.2 | 99.4 to 100.7 |
| 4,716 | 2,048, 2,048, 620 | 150.5 to 155.1 | 155.8 to 157.5 | 155.1 to 157.5 |
| 7,078 | 2,048, 2,048, 2,048, 934 | 242.5 to 246.2 | 246.7 to 248.9 | |

The last pass of a long prompt, whose experts are the CPU's, is what the default now pays:
1% to 3% of the prompt. On the CPU alone nothing changed (68.3 s at 2,042 tokens, the same
text as before), and neither did a CUDA prompt whose passes are all under 1,536 tokens:
those keep the two planes, and seven of the ten such prompts above still leave the CPU's
exact text by default (the 519-token one and the Python function were run again: the same
tokens as before). (Since December 17 such a pass takes the output projection on the exact
kernels, and all of them from 1,024 tokens:
[below](#cuda-passes-under-1536-tokens-which-of-the-cpus-products-december-17).)

##### CUDA passes under 1,536 tokens: which of the CPU's products (December 17)

A CUDA pass under 1,536 tokens leaves two products to the CPU, the attention's output
projection and the experts, and both ran on the two int8 planes. Which of the two turns the
routers was measured with two masks that name the products the CPU takes on other kernels
while the rest of the pass keeps its own (`OXINFER_DS4_CPU_EXACT` for the exact kernels,
`OXINFER_DS4_CPU_X3` for three planes; bits as `OXINFER_DS4_GPU_EXACT`: 16 the output
projection, 64 the experts). Same file and Spark, raw prompts (a French question, cuts of
this repository's documents), `deepseek4_check --greedy TEXT 1 OUT --all`: the mean KL of the
prompt's positions from the CPU's float pass, and in brackets the positions with another top
token. One job at a time, load 9 to 19 from the job.

| prompt tokens | CUDA before | projection exact | experts exact | projection exact, experts on three planes | `--prefill-gemm exact` | CPU alone (unchanged) |
|---:|---|---|---|---|---|---|
| 75 | 2.1e-1 (13) | 5.0e-8 (0) | 2.1e-1 (14) | 9.9e-9 (0) | 2.2e-10 (0) | 2.1e-1 (13) |
| 306 | 3.9e-5 (0) | 1.8e-4 (0) | 1.3e-6 (0) | 2.0e-10 (0) | 2.0e-10 (0) | 3.8e-5 (0) |
| 498 | 2.9e-3 (17) | 7.9e-4 (9) | 6.3e-4 (9) | 2.8e-3 (14) | 2.8e-3 (14) | 8.6e-4 (8) |
| 602 | 2.8e-3 (8) | 1.7e-3 (13) | | 3.8e-10 (0) | 3.9e-10 (0) | 1.2e-3 (6) |
| 634 | 1.1e-3 (8) | 4.3e-5 (1) | 4.4e-7 (0) | 4.3e-5 (1) | 4.3e-5 (1) | 5.8e-6 (1) |
| 809 | 2.1e-5 (2) | 1.4e-4 (5) | | 2.7e-10 (0) | 2.7e-10 (0) | |
| 999 | 1.8e-6 (0) | 4.2e-5 (1) | | 3.0e-10 (0) | 3.7e-10 (0) | 5.5e-3 (40) |
| 1,042 | 1.4e-3 (14) | 2.1e-5 (0) | | 2.2e-10 (0) | 2.2e-10 (0) | 3.0e-4 (2) |
| 1,302 | 3.8e-3 (34) | 2.9e-10 (0) | | 1.6e-4 (2) | 3.7e-10 (0) | |

Neither product alone is the one. At 75 tokens the projection's two planes are the whole
difference and the experts' none of it; at 306 and 634 the experts' are most of it; at 1,302
the device already has most blocks' experts (it takes a block's from 24 rows an expert,
whatever the pass's length) and the projection is all that is left. Each rounding turns
router choices the other leaves, and a pass is the float pass's only with both precise: 2e-10
to 4e-10 then, at seven of the nine lengths. At the two others a router's tie turns whatever
the kernels: the 498-token prompt's first choice to differ (layer 10, position 3) has a
margin that prints as 0.00000 in the float pass, the 634-token one's too (layer 13, position
354), and the CUDA pass and the CPU's float pass round such a tie to different sides with
exact kernels on both (`OXINFER_DS4_GPU_EXACT=255` changes no figure of the exact pass). Of a
prompt's choices, 0.02 to 0.04% have a margin under 5e-6 and 0.5% one under 1e-4 (5 and 95 of
19,920 at 498 tokens, 10 and 119 of 25,360 at 634), so a prompt of some hundred tokens holds
a few choices that no two float paths need agree on. The three planes are not exact either,
and at 1,302 tokens it is they that turn one (1.6e-4 where the exact pass is 3.7e-10).

What each costs, the prompt's seconds, three rounds in turn (one new token):

| prompt tokens | before | projection exact | and experts on three planes | `int8x3` | `exact` |
|---:|---|---|---|---|---|
| 57 | 4.8 (the first run after another prompt each round) | 3.7 to 3.8 | 4.5 to 4.8 (+24%) | 4.5 to 4.8 | 5.9 to 6.2 (+60%) |
| 306 | 13.0 to 13.6 | 12.5 to 13.4 | 14.6 to 15.5 (+17%) | 15.0 to 15.7 | 16.6 (+30%) |
| 634 | 21.4 to 21.7 | 21.1 to 21.4 | 25.1 to 25.2 (+19%) | 25.7 to 25.9 | 26.9 to 27.2 (+27%) |
| 809 | 26.4 to 27.6 | 25.8 to 26.5 | 30.0 to 30.2 (+15%) | | 30.9 to 31.5 (+19%) |
| 999 | 31.8 to 32.2 | 31.7 to 32.4 | 34.7 to 35.3 (+10%) | 35.5 to 35.6 | 36.1 to 36.4 (+14%) |
| 1,302 | 39.5 to 40.7 | 39.6 to 40.0 | 40.0 to 40.4 (+1%) | | 40.4 to 40.9 (+2%) |

The exact projection costs nothing at any length. Precise experts add 3 to 4 s on three
planes and 4 to 6 s on the exact kernels to a prompt of 300 to 1,000 tokens (1 and 2 s at 57,
0.4 and 0.9 s at 1,302, where few are left to the CPU), so their share falls with the length.

And the texts: 100 greedy tokens after each prompt against those after the CPU's exact
prompt (in brackets the steps at which the others part), before, with the rule below, and
under `--prefill-gemm exact`.

| prompts | CUDA before | now | `--prefill-gemm exact` |
|---|---|---|---|
| ten of 39 to 634 tokens (a question, code, a story, French, SQL, a proof, four cuts of a README) | 6 of 10 the same (36, 69, 2, 18) | **10 of 10** | 9 of 10 (2) |
| 431, 602, 809, 837 and 999 tokens (cuts of this repository's documents) | 3 of 5 (16, 76) | 2 of 5 (16, 56, 76) | 5 of 5 |
| 1,042 and 1,302 tokens | 0 of 2 (94, 15) | 1 of 2 (94) | 1 of 2 (94) |

(The experts alone on the exact kernels: 7 of the first ten, parting at 36, 69 and 2.)

So a CUDA pass of this model that would run on two planes now takes, by its length alone:

- **the output projection on the exact kernels**, at every length: it costs nothing, it is
  the whole difference at 75 tokens (13 of 76 positions had another top token) and nearer the
  float pass at four of the seven lengths under 1,024 tokens above (further at 306, 809 and
  999, where what it leaves to the experts' planes turns another choice);
- **every product the CPU has on the exact kernels from 1,024 tokens** (`EXACT_PASS_FROM`;
  the rule of the passes from 1,536 tokens, which give their experts to the device, taken
  down to where it costs what a default may: 14% at 999 tokens, 12% at 1,042, 2% at 1,302),
  and the rest of that prompt with it, as there;
- below 1,024 tokens the experts' two planes as before: `--prefill-gemm exact` is the switch
  there, for a prompt that takes 19% longer at 809 tokens, 27 to 30% at 306 to 634 and 60% at
  57 (`int8x3`: 20 to 25%).

The experts on three planes from 800 tokens, with the exact projection, were tried as the
second rule and not kept: a prompt 15% longer at 809 tokens and 18% at 837, 3 of the 7 longer
texts the CPU's exact ones where the two planes had 3 and the exact kernels 6, and at 1,302
tokens it is the three planes that turn a choice.

`--prefill-gemm hybrid` is the pass before at every length (two planes on every product, the
passes from 1,536 tokens too), and `OXINFER_DS4_CPU_EXACT=0` puts the projection alone back
on them. The default pass was checked against the named kernels, the same logits at every
position to the bit: as `OXINFER_DS4_CPU_EXACT=16` at 999 tokens (75, 306 and 602 on the
builds before the second rule) and as `OXINFER_PREFILL_GEMM=exact` at 1,042 and 1,302. What
the second rule costs on the build as it is, three rounds in turn: 33.8 to 34.2 s under
`--prefill-gemm hybrid` and 37.8 to 38.3 s by default at 1,042 tokens (12%), 39.4 to 40.1 s
and 40.3 to 41.0 s at 1,302 (2%).

So the kernels are settled by cost, and the texts only in part: under 1,024 tokens the exact
projection brings every short prompt's text to the CPU's exact one and none of the five
longer ones' (one more parts), which is what one of two roundings removed can do; the other
is the experts', and the switch.

The CPU alone keeps its two planes on every product. Its projection alone on the exact
kernels moved it as much one way as the other (2.1e-1 to 2.8e-2 at 75 tokens, 5.5e-3 to
2.4e-5 at 999, 1.2e-3 to 1.2e-3 at 602, 3.0e-4 to 1.3e-3 at 1,042: its other products round
too) and is not free there (the prompt's seconds: 3.7 to 3.8 and 3.7 to 3.9 at 57 tokens,
13.9 and 14.0 to 14.2 at 306, 24.1 to 24.3 and 25.5 to 25.8 at 634, 34.8 to 35.0 and 38.1 to
38.4 at 999). Metal's passes are as they were (its products are its own). Not done: the
experts on the device for shorter passes (the copies of a streamed pass cost more than they
save under 24 rows an expert), and the ties themselves, which need one arithmetic on both
paths rather than a more precise one on either.

A resident GGUF checkpoint's experts on CUDA: no build of this model fits in memory (and no
routed DeepSeek or Mistral GGUF file was at hand that does), so the same file was mapped
instead of streamed (`--no-stream`: 233 GB of page cache behind 121 GB of memory, what the
pass touches warm), with the experts wired as copies of the pass the way the streamed ones
are. Two rounds in turn, the prompt's seconds:

| | 2,042 tokens | 519 |
|---|---|---|
| CUDA, the experts as copies on the device | 60.5 to 60.7 | 16.1 to 16.2 (the CPU's: 8 rows each) |
| CUDA, the experts on the CPU (`OXINFER_METAL_MOE=0`) | 58.2 to 58.3 | 16.2 |
| CPU alone | 76.4 to 76.5 | 17.9 to 18.2 |

The copies lose 4% where the streamed model gains, so resident GGUF experts stay on the CPU
with CUDA, and the wiring was not kept. A model whose experts are truly resident would have
them uploaded once instead (`Backend::upload_moe`, which CUDA refuses for GGUF experts: a
unified memory would hold them twice): not measured, for want of a file. The streamed model's
experts, device against CPU with CUDA after the huge pages, three rounds (two at 7,078
tokens): 55.0 to 56.1 s against 57.3 to 57.7 s at 2,042 tokens, 241 to 243 s against 259 to
264 s at 7,078.

#### AtomicChat's GSQ-RCO builds of 1214, and the Uncensored ones

AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF holds the 1214 snapshot as ordinary GGUF in
llama.cpp's `deepseek41` layout (1043 tensors, the hash inputs in the header), with a ggml type
chosen per tensor under a size budget (RCO, as ISTA-DASLab's builds of 1017): the routed
experts as IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, Q2_K or Q3_K stacks, the dense matrices Q5_K
and Q8_0, the norms and small tensors F32 and BF16. GSQ (Gumbel-Softmax rounding of the codes
with the scales kept) was applied to one tensor, the Q5_K output head, row by row where it
beat the reference rounding. Nothing in the files is new to a GGUF reader: the format and the
thirteen type ids are standard ones.

Each build is seven parts: the header and tokenizer (5.8 MB), the head (0.46 GB), the engram
table, and four parts of layers. Builds share parts, by content:

| Build | Size | Engram table (part 3) | Layers (parts 4 to 7) |
|---|---|---|---|
| `:IQ2_XXS-Engram-Q3_K` | 222.9 GB | Q3_K, 84.5 GB | 137.9 GB, those of `:IQ2_XXS` |
| `:IQ1_M` | 231.5 GB | IQ4_NL, 110.6 GB | 120.4 GB |
| `:IQ2_XS-Engram-Q2_K` | 246.1 GB | Q2_K, 64.5 GB | 181.1 GB, those of `:IQ2_XS` |
| `:IQ2_XXS` | 249.0 GB | IQ4_NL | 137.9 GB |
| `:IQ2_XS` | 292.2 GB | IQ4_NL | 181.1 GB |
| `:Q2_K-Fast` | 303.7 GB | IQ4_NL | 192.6 GB |

The head is the same file in all six, and the IQ4_NL table is the one of
unsloth/DeepSeek-V4.1-Flash-1214-GGUF's last part (the same tensor bytes after another
header). The hub lists a SHA-256 for every part, so the fetcher takes a part whose content it
already holds under another name of the repository as a hard link to that file, and downloads
nothing: a second build costs its own parts only (`:IQ2_XXS-Engram-Q3_K` after `:IQ2_XXS`: 84.5
GB instead of 222.9; `:IQ1_M` after it: 120.4 GB instead of 231.5). Only a file whose own
SHA-256 was checked when it was fetched is linked to, both must have the listed size, and a
file system that refuses the link leaves the download (`hf::offline_tests::
the_same_content_under_another_name_is_linked`). In the base repository each build is a folder
with its own copy of every part; in the Uncensored one the parts are at the top level (and
`Q2_K-Fast` a second time in a folder: `:Q2_K-Fast` takes the top-level one).

The Uncensored repository is the base one with a rank-1 refusal-direction LoRA merged at
scale 2 into 82 Q5_K tensors (every layer's `attn_output_b` and `ffn_down_shexp`, the two
`engram_kv`), requantized as Q5_K; its first three parts are the base repository's byte for
byte (so the chat template, the tokenizer and the engram table are unchanged), and the routed
experts are untouched. The adapter itself is `lora/DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf`
(0.46 GB, 122 pairs: it also has the 40 `ffn_down_exps` stacks, which the release did not
merge), and `--lora` takes it on the base repository ([LoRA adapters](lora.md), where the
merge is checked on sampled rows: all codes of the merged rows are the nearest codes of
`base + 2 B A`).

Checked without the layers' 138 GB (December 19), before the run below:

- The loader maps the 1043 tensors of each of the six builds (sparse local files with the
  real headers, `deepseek4_check FILE --load`, `OXINFER_GGUF_UNKNOWN=warn`: no unknown tensor
  or type).
- Decoding, on the files' own bytes: 63 samples of about 1 MiB of whole rows from the middle
  of the first, middle and last tensor of every ggml type of four builds (Q8_0, Q2_K, Q3_K,
  Q4_K, Q5_K, IQ2_XXS, IQ2_XS, IQ1_S, IQ2_S, IQ1_M; 176 million weights), read from the hub by
  HTTP ranges, dequantized by `ggml_quant_check deq` and by ggml's own `dequantize_row_*`
  (`ggml-quants.c` built on its own): bit for bit the same floats in all 63. The same for
  4,096 rows of the GSQ head (21 million weights) and for 14,336 rows of the engram table in
  each of its three types (IQ4_NL, Q3_K, Q2_K), which a third decoder written in numpy also
  reproduces bit for bit.
- The smaller engram tables against the IQ4_NL one, on those 14,336 rows (the first two, and
  runs of 2,048 at six places of the 768 million): row cosine 0.986 on average for Q3_K (0.979
  at least) and 0.955 for Q2_K (0.934 at least); the difference is 17% and 31% of the rows'
  RMS. The table is read through the loader's generic row table, whatever its type.
- The engram part of `:IQ2_XXS` on a DGX Spark was rebuilt from the tensor bytes of unsloth's
  part and this repository's 192-byte header, and has the SHA-256 the hub lists
  (`--verify`: 110.60 GB checked in 156 s).
- Each spec tried (the Uncensored repository's six builds, and `:IQ2_XXS`,
  `:IQ2_XXS-Engram-Q3_K` and `:Q2_K-Fast` of the base one) resolves to nine files: its seven
  parts, `mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf` and `DeepSeek-V4.1-Flash-1214-DSpark.gguf`.
- The link, on the real files: with `:IQ2_XXS`'s first three parts in the cache and verified,
  the download plan of `:IQ1_M` counts 111.05 of its 240.95 GB as there, and
  `--model ...:IQ1_M --download-only` fetches the 5.8 MB first part, then prints `the content
  of ...IQ2_XXS-00002-of-00007.gguf (455.1 MB, the same sha256), linked to it` and the same for
  the 110.60 GB third part (the same inodes afterwards), and goes on to the fourth.

On the weights: the Uncensored repository's `:IQ2_XXS` (249.0 GB) on a Mac Studio M3 Ultra
with 96 GB of memory, Metal and `--device cpu` (December 19). `--download-only` took the nine
files, each with its SHA-256 checked (the 110.6 GB part in 62 s). The model is streamed: 7.45
GB read per token, the part cache holds half of the 137.9 GB of routed experts; the process's
own memory (peak footprint) is 1.0-1.7 GB on the CPU and 2.0-3.8 GB on Metal, its resident
set with the mapped page cache 18-80 GB.

- Chat with the default settings, each on Metal and on the CPU: plain, `--think` (17 x 23 =
  391 after its reasoning), `--tools` (one `calculate` call, 1234 x 5678 = 7,006,652), two
  calls in one reply (`calculate` and `get_current_datetime`, both run, both results in the
  next turn) and `--image` with a drawn picture (a red circle left, a blue square right, on
  white: described so). The two devices write the same tokens on all five prompts, and on the
  three 128-token speed prompts below with and without the draft.
- `oxinfer doctor`: "the device agrees with the CPU within rounding on every pass"; the
  furthest position is 0.00029 nats apart (a decode step after a 611-token prompt), against
  the criterion's 0.25. With `OXINFER_METAL_WRONG=1` the load's check finds the device 101.68
  nats from the CPU at the step at position 11, says so, and the process computes on the CPU:
  the reply's 40 tokens are those of `--device cpu`.
- Perplexity, wikitext-2 test, 16 chunks of 512 with a BOS (`deepseek4_check --ppl ... --bos`):
  2.5941 on Metal (166 s) and 2.5960 on the CPU (237 s); the same 16 chunks give 2.1366 with
  the AD-MXFP4 build on this machine and 2.778 with unsloth's UD-IQ1_S on a DGX Spark, so this
  build sits between the 433 GB and the 233 GB one, as its size does. llama.cpp was not run on
  it.
- The server (`oxinfer serve` on a loopback port, its own state directories, `--parallel 8`,
  Metal): a chat completion three times with the same `token_ids`, and the same ids from
  `/v1/messages`; streamed replies equal to the unstreamed ones on both endpoints; a tool
  call on both endpoints, streamed and not (`get_weather`, `{"city":"Paris"}`), and its result
  used in the next turn (278 of 335 prompt tokens from the cache); reasoning on both
  (`reasoning_content` of 283 characters, the same streamed, then "391"; a `thinking` block
  before the text); 1, 2, 4 and 8 different requests at once, every reply the tokens it has
  alone, 42 / 51 / 55 / 53 tok/s in all.

Speed, tok/s, 128 greedy tokens after a 10- to 21-token prompt without the system prompt or
prompt-lookup drafting, two rounds, warm; the same text from every run of a prompt:

| | "Why is the sky blue?" | a Python function | a short story |
|---|---|---|---|
| drafts accepted; tokens a target pass | 62 of 73 (85%); 1.97 | 88 of 92 (96%); 3.28 | 40 of 57 (70%); 1.47 |
| Metal, default (no draft) | 16.3-17.5 | 16.5-16.7 | 16.3-16.6 |
| Metal, `--draft auto` | 12.0-15.6 | 15.8 | 13.8 |
| CPU, `--no-draft` | 10.1 | 10.3-10.4 | 10.3 |
| CPU, default (the draft) | 8.8-8.9 | 11.8 | 9.4 |

Metal decodes at 16-17 tok/s (5.3-6.4 with the AD-MXFP4 build here, whose 290 GB of experts
are bound by storage; these 138 GB are half in memory), and chat prompts of 68 to 443 tokens
prefill at 8.5 to 34 tok/s on Metal and 17 to 29 on the CPU. Metal's default leaves the draft
out, rightly: it loses 4 to 30% there. On the CPU the default draft wins on code (+14%) and
loses on the other two texts (-9% and -13%): a verification pass of this build costs more
plain steps than it does on a Spark, where the draft is the faster choice. That default was
left as it is.

The same build on a DGX Spark (GB10, 121 GB of unified memory), with CUDA and `--device cpu`
(December 20; other jobs ran on the machine, load average 11-14). The nine files have the
hub's SHA-256 there too, the engram part as rebuilt above.

- The same five chat prompts: CUDA and the CPU write the same tokens on four (plain,
  thinking, the tool call, the picture); the fifth holds the time of day from
  `get_current_datetime` and is the same up to it. A passphrase in a 9,041-token prompt is
  found on both (prefill 37.9 tok/s with CUDA, 26.3 on the CPU). Of the three 128-token
  prompts, two give the same text on both devices and the story parts after 68 tokens, as
  this family's texts do between these two devices
  ([CUDA against the CPU](#cuda-against-the-cpu-two-int8-planes-and-the-routers-ties-december-16));
  each device repeats its own text in every run, with and without the draft.
- `oxinfer doctor`: the device agrees with the CPU on every pass (a 32-token and a 611-token
  prompt pass; the steps are the host's with either device). With `OXINFER_CUDA_WRONG=1` it
  reports 11.3 to 16.6 nats at four positions and fails. The load's own check is left out
  for a checkpoint streamed from storage, and says so; with `OXINFER_GPU_CHECK_STREAMED=1` it
  runs, keeps the sound device, and takes the wrong one out of use (13.62 nats after the
  prefill at position 31), after which the reply is the CPU's. Without that check the wrong
  device's reply to a 10-token prompt was the CPU's as well (nothing of so short a prompt
  runs on the device), with 0 of 36 drafts accepted.
- Perplexity, the same 16 chunks: 2.5938 with CUDA (295 s) and 2.5933 on the CPU (322 s).
- The server, the same 18 checks with CUDA: all pass, the replies those of the Mac's run;
  1, 2, 4 and 8 requests at once each give the tokens they have alone, 7.5 to 8.2 tok/s in all.
- Speed, 128 tokens, warm: 8.7-9.1 tok/s plain and 8.8-9.3 with the draft on the first
  prompt on a quieter machine (unsloth's UD-IQ1_S here: 8.7-8.9 and 9.9-10.7); later, under
  the load above, 6.0-6.4 plain on both devices and 6.7-6.8 (sky), 7.9-8.1 (Python) and 5.9
  (story) with the draft, which is the default: +8%, +28% and -6%. Chat prompts of 68 to 443
  tokens prefill at 12 to 23 tok/s.

Not run: the other five builds and the base repository on the weights, and llama.cpp on these
files.

#### DeepSeek-V4.1-Flash-1214 AD-MXFP4 on the real weights

AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF AD-MXFP4 (433.0 GB in ten parts: Q8_0 dense matrices,
MXFP4 routed experts, 289.5 GB of them, and a 135.2 GB Q5_K engram table), on a Mac Studio M3
Ultra with 96 GB of memory, against llama.cpp `a10292098` (CPU, mmap) on the same files. The
machine ran other jobs (load average 3-17 through the runs). `--model
AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF:AD-MXFP4` fetched the ten parts and the `mmproj` file
and nothing else of the repository; the draft file was fetched by hand (the build that
downloaded predates the default draft).

Streamed with the default budget (72 GB): 8.0 GB resident, 12.5 GB read per token, the experts
read on demand through a 63.4 GB part cache, 22% of them. The process's own memory (peak
footprint) is 1.3-1.5 GB decoding on the CPU and 2.0-3.3 GB on Metal; its resident set, mapped
page cache included, 72-76 GB on the CPU path and 9-37 GB on Metal.

- Chat with the default settings: plain, `--think`, `--tools` (one `calculate` call, its result
  used in the reply), and two calls in one reply (`calculate` with `get_current_datetime`; two
  `calculate` calls with `--think`): both parsed, both run, and the next turn gives both
  results.
- Greedy decoding against llama.cpp, 33 steps a prompt, the same token ids fed to both. Chat
  template (which starts with the BOS): the same tokens at every step on the chat and the
  thinking prompt (mean KL 0.023-0.030, one step at 0.45-0.55, and 0.0005; top-20 overlap 18.5
  to 19.3 of 20). Raw text with a BOS in front: French 33 of 33 (mean KL 0.0015-0.0017), code
  33 of 33 (0.0001-0.0002), "The capital of France is" 15 of 33, parting where two tokens are
  near even (mean KL 0.007 until then; 0.00006 at the first step).
- Raw text without a BOS (`add_bos_token` is false in this file, so that is what a raw prompt
  and llama-perplexity feed) is unstable in this model: within oxinfer, a short prompt of it
  gives one distribution with 8-bit activations and another with floats. First step of the
  14-token code prompt, KL from the CPU path with float activations (`OXINFER_PREFILL_GEMM=f32`):
  0.0000 to two int8 planes (`int8x2`), 0.24 to the default int8 GEMM, 0.13 to the Metal
  prefill, 0.37 to llama.cpp (which rounds activations to 8 bits as well); with the BOS in
  front, 0.0004 to the int8 GEMM, 0.0004 to Metal and 0.0014 to llama.cpp. So on the three
  short raw prompts the greedy tokens part from llama.cpp's at steps 0 to 19, and on the
  562-token wikitext excerpt at step 8 (mean KL 0.014-0.015 until then).
- Where that difference arises (`deepseek4_check --layers`: the residual stream entering every
  layer, here on a 15-token code prompt, against the CPU path with float activations). It is
  the 8-bit activation rounding of the CPU prefill GEMM, from the first layers on, and no
  Metal kernel: one int8 plane is 8e-2 off (relative, per position) by layer 2 and 0.2-0.7 at
  the last layer (KL of the next-token distribution 6.1e-3 on this prompt), two planes
  (`OXINFER_PREFILL_GEMM=int8x2`) stay within 5e-4 (KL 6.5e-8). The Metal prefill is 0.2-0.5
  off (KL 3.6e-3) because a prompt this short leaves most matmuls to those CPU kernels (Metal
  takes passes of 16 tokens and more): with all of them on the CPU it gives the CPU's numbers
  exactly, with `OXINFER_PREFILL_GEMM=f32` it is within 4e-3 of the float CPU path (KL
  2.1e-7), and the device attention makes no difference (`OXINFER_DS4_GPU_ATTN=0`). With the
  BOS in front the same rounding leaves KL 5.9e-7 (one plane), 8.9e-7 (Metal) and 5e-10 (two
  planes): the BOS row carries activations of norm up to 6.5e5 that the later positions attend
  to, and without it the first layers amplify the rounding instead (the error is spread over
  the hidden dimensions, 2-4% of it in the blocks with the largest values).
- One plane stayed the default at first (two are the default of this family since: the
  [parting](#deepseek-v41-flash-1214-ad-mxfp4-on-the-real-weights) below, which perplexity does
  not see). What two planes buy, chunk by chunk against float activations
  (`OXINFER_PREFILL_GEMM=f32`), wikitext-2, 512 tokens, CPU: with a BOS they are off by +0.7%
  / -1.1% / 0.0% / 0.0% of the chunk's perplexity where one plane is off by +2.0% / -3.6% /
  -0.6% / -0.1% (four chunks: 2.0301 and 2.0196 against 2.0321; llama.cpp 2.0247, Metal
  2.0328); without a BOS, -1.3% / -0.2% / -0.1% / 0.0% / 0.0% / 0.0% against -2.4% / -0.5% /
  -0.3% / -0.5% / +2.4% / -0.7% (six chunks: 1.8550 and 1.8537 against 1.8601). So one plane
  is noisier by the chunk, as noisy as llama.cpp's rounding and as the Metal prefill (+2.5% /
  -1.3% / -0.8% / -0.3% from the float CPU path with a BOS), and not biased. What they cost
  on the CPU, each run after the same other prompt's run, interleaved: a 521-token prefill
  34.7 and 34.5 s against 32.5 and 32.6 s, a 1,789-token one 64.3 and 61.4 s against 52.8 and
  52.9 s (its matmuls 13.4-14.2 ms a token instead of 9.6): the reads bound a pass of a few
  hundred tokens, but not all of a long one. 6% to 19% of the prefill for less noise in a
  number that is right on average was not taken then.
- Sampled text (`--seed 7`, the default temperature, the lighthouse prompt, 48 tokens) is the
  same from run to run and differs between decode paths, as it must where two tokens are near
  even: the build before the MXFP4 expert kernels (`fffe2c1d`) and this one give the same 73
  prompt tokens and the same 48 tokens on the CPU, with and without the draft and with and
  without the system prompt. On Metal the old build gives another 48 from the 19th token on,
  twice; this build gives those too with `--stream-gpu off` (Metal prefill, steps on the CPU,
  which is what the old build ran: its GPU decode plan declined MXFP4 experts), and with its
  default, GPU decode steps, the tokens of the CPU run, with and without the draft. So the
  text of a seed changed on Metal with the commit that made the GPU decode take MXFP4
  experts (`24b105e7`), by the change of path, not by tokenization, chat rendering or
  sampling; that commit alone was not built to confirm it.
- Perplexity, wikitext-2 test, chunks of 512 tokens, one pass a chunk, against llama.cpp on the
  same token ids (the first 14,050 ids of the text are the same in both, `llama-tokenize`).
  Without a BOS (what the file's `add_bos_token` gives), 32 chunks, Metal prefill: **2.5357
  against llama.cpp's 2.5499**; the chunks' own perplexities differ by -3.5% to +4.1%
  (standard deviation 1.7%), so the mean difference is -0.56% with a standard error of 0.30%,
  ours the lower one on 22 of 32. With a BOS as each chunk's first token (`deepseek4_check
  --ppl ... --bos`, llama-perplexity with `--override-kv
  tokenizer.ggml.add_bos_token=bool:true`), 16 chunks: **2.1366 against 2.1364** (+0.01%,
  standard error 0.46%; chunks -3.1% to +4.5%). So there is no bias, with or without the BOS,
  and the differences by chunk are this model's sensitivity to rounding at 512 tokens of
  context, of which the BOS is not the cause: float activations on the CPU are +6.8% from
  llama.cpp on the first chunk without a BOS and +1.8% with one, and the paths differ among
  themselves as much (first six chunks without a BOS: CPU 1.8537, two int8 planes 1.8550,
  floats 1.8601, Metal 1.8488, llama.cpp 1.8444). A chunk takes 32-34 s on Metal and 28-32 s
  on the CPU, 129-133 s with llama.cpp; the 180-216 s of an earlier run here were two passes
  of 256 tokens a chunk, each reading most experts, under the wired wraps described below.
- Where CPU and Metal greedy texts parted, "why is the sky blue" without the system prompt (9
  prompt tokens): the same 26 tokens, then "colors of light" on the CPU and "colors." on
  Metal. The logits of the two candidates (9709 on Metal, 294 on the CPU) after those 35
  tokens, and the KL divergence from llama.cpp's distribution (`tools/llama_logits_dump.cpp`
  on the same ids, CPU, `LGDUMP_NO_REPACK=1`), as the paths were then:

  | path | logit of 9709 | of 294 | gap | KL to llama.cpp |
  |---|---|---|---|---|
  | llama.cpp | 35.718 | 34.895 | +0.82 | |
  | Metal, 9 tokens then one-token steps | 35.748 | 35.039 | +0.71 | 0.004 |
  | CPU, the 35 tokens as one pass, float activations (`OXINFER_PREFILL_GEMM=f32`) | 35.655 | 35.119 | +0.54 | 0.011 |
  | CPU, one pass, two int8 planes | 35.649 | 35.119 | +0.53 | 0.012 |
  | CPU, one pass (the default int8 GEMM) | 36.129 | 35.438 | +0.69 | 0.002 |
  | CPU, 9 tokens then one-token steps | 34.795 | 35.262 | -0.47 | 0.24 |

  So this is no near-tie of the two tokens: every path but the CPU's steps had 9709 ahead by
  0.5-0.8 (p 0.54-0.58 against 0.26-0.32). What turns is inside the model, the routers'
  choices: of the 1,400 choices of 6 experts (35 positions, 40 layers) in the float pass, 105
  have a margin under 0.001 between the last expert taken and the first left out (18 under
  0.0001; in units of the selection score), and every run with 8-bit activations took 132 to
  151 of the 1,400 differently from the float pass (`OXINFER_DS4_ROUTE_TRACE=FILE` writes each
  choice and its margin). (The same prompt with a capital and a question mark gave the same
  129 tokens on both then: mean KL 0.0017, the largest 0.13 at a step where the second
  candidate has p 0.10-0.28.)

  The cause is the rounding of activations to one int8 plane (7 bits a value, what llama.cpp
  does too), in whichever pass takes it, and it is no property of the CPU's steps: their
  caches do not drift and no kernel of theirs is off. The same 35 tokens as a pass of the
  first tokens and one-token steps for the rest (`deepseek4_check --greedy @IDS 0 OUT --split
  K`), cut at ten places (the last 1, 2, 3, 4, 5, 7, 9, 11, 13 and 26 tokens as steps), KL of
  the next-token distribution from the float pass of all 35:

  | the pass | the steps | KL from the float pass over the ten cuts |
  |---|---|---|
  | float (`OXINFER_PREFILL_GEMM=f32`) | CPU, one plane | 0.0003-0.044; 0.08 with 4 steps and 0.18 with 13, where token 294 leads |
  | one plane (the prefill GEMM's default) | CPU, three planes | 0.002-0.019; 0.18 with 13 steps and 0.21 with 26 (294 leads) |
  | one plane | CPU, one plane (what ran) | 0.004-0.011; 0.10, 0.13 and 0.23 with 7, 13 and 26 steps (294 leads) |
  | one plane, of 9 / 12 / 16 / 22 / 28 / 31 tokens | Metal | 0.005 / 0.005 / 0.002 / 0.20 / 0.19 / 0.17 (294 leads in the last three) |
  | float, or two planes (`int8x2`) | CPU, two planes or three | 1.1e-5 to 1.5e-5 at every cut |
  | float, of 9 and 22 tokens | Metal | 5e-7 and 1.1e-5 |

  So steps on exact arithmetic after an exact pass give the pass's distribution wherever the
  prompt is cut: the caches a step reads and writes (window keys, compressed and index keys,
  the compressors' pending rows, the engram history) are the pass's. And one plane anywhere,
  in the steps or in the prompt's pass alone, on the CPU or under Metal's steps (a Metal
  prefill leaves its small matmuls to the CPU kernels), puts about two cuts in ten 0.1-0.2
  away, with the other token on top: a residual stream moved by 1e-2 turns the routers'
  near-even choices, each of which moves the stream by 3-10% at its layer
  (`deepseek4_check --layers ... --split K` against the float pass), and the output with
  them. The Metal steps that "stayed with llama.cpp" above did so by the luck of a 9-token
  prefill; with 22 tokens in the prefill they were where the CPU's steps were. llama.cpp
  itself is one draw of that rounding: 0.011 from the float pass.

  DeepSeek V4 / V4.1 now take neither rounding. The CPU's decode kernels (passes of up to 7
  tokens) round this family's activations to two int8 planes, a value and the rounding of
  what it left (`DeepSeek4Model::act_planes`, the shared kernels' `quant::ActPlanes`;
  `OXINFER_DS4_ACT_PLANES=1` is the rounding before, `3` a third plane), and a
  prompt's longer passes run on the two-plane GEMM (`DeepSeek4Model::exact_prefill`:
  `PrefillGemm::Hybrid` for these passes while the process's choice is the default;
  `OXINFER_DS4_EXACT_PREFILL=0`, or any `--prefill-gemm`, leaves it). On x86-64 too since the
  int8 GEMM there (AVX-512 VNNI) has the same two planes (a CPU without VNNI runs the float
  GEMM, as it did): the tiny model's prompts of 8 to 64 tokens in one pass are 1.1e-4 of the
  logits' scale from the float pass on a Threadripper 9970X, and 0.31 with one plane; the
  real files were not run on x86-64 (82.5 GB over a shared link to a machine at load 100 and
  more), so what the two planes cost a V4 prompt there is the GEMM's own measure only: 1.4 to
  1.6 times the float GEMM's throughput on Q8_0, Q4_K and Q4_0 matrices where one plane has
  2.6 to 3.1 times, and 0.92 on Q6_K
  ([performance.md](performance.md#cpu-decode-activations-in-int8-planes-december-2026)).
  Measured with the defaults: the ten cuts on the CPU, the
  one pass on the CPU and under Metal, and Metal steps after a prefill of 9, 12, 16, 22, 28
  and 31 tokens are all within 1.7e-5 of the float pass (gap +0.52 to +0.53 everywhere), and
  0.0116-0.0119 from llama.cpp, the float pass's own distance. The command line gives the same
  128 tokens on the CPU and on Metal for this prompt ("colors." on both), and the same 43 for
  "Why is the sky blue? Answer in two sentences.", which the server gives too however it cuts
  the prompt ([above](#image-input)). `deepseek4::v41::tests::steps_reach_the_float_pass_cpu`
  holds a tiny model with int8 matrices to it: steps after a pass cut at eleven places are
  6e-5 of the logits' scale from the float pass on x86-64 and 7e-5 on the M3 Ultra, and 0.26
  with one plane; there the eleven runs (hidden 256, 40 tokens) take 0.26 / 0.27 / 0.26 s with
  two planes and 0.24 s three times with one.

  What it costs here, where storage bounds both: CPU decode, 96 tokens after the 20-token
  lighthouse prompt, no draft, three rounds in turn: 6.7 / 6.5 / 6.5 tok/s with one plane, 6.3
  / 6.3 / 6.3 with two, 6.1 / 6.0 / 6.1 with three; with the DSpark draft (the CPU's default
  here) 5.5 / 6.4 / 6.5 with one plane and 6.4 / 6.3 / 6.5 with two, and with two the draft
  run, the plain run and Metal write the same 96 tokens (`OXINFER_CHECK_SPEC=1` finds no
  position where a verification pass and one-token steps differ). Prefill, two prompts with and
  without the two-plane GEMM in turn, two rounds: on the CPU 682 tokens in 36.3 / 35.6 s
  against 32.8 / 32.8 s and 1,578 tokens in 53.0 / 51.7 s against 45.5 / 45.5 s (9-11% and
  14-17%); on Metal, whose large matmuls are the GPU's, 31.3 / 31.3 s against 31.1 / 31.0 s
  and 39.4 / 39.3 s against 39.0 / 39.0 s. The 24 tokens after each prompt are the same on
  the CPU and on Metal with the two planes, both prompts and both rounds; with one plane the
  two devices part at the 8th token of the first prompt's reply and at the 4th of the
  second's.

  What is left between the CPU and Metal is the GPU's own rounding in a prompt's pass.
  "Explain in a few sentences how a sailing boat can move against the wind." with the system
  prompt (72 prompt tokens) parts at the 24th token of the reply ("close-hauled" on the CPU,
  "beating" on Metal), where the two candidates are 0.026 apart in the float pass (34.631 and
  34.604). The CPU's pass of those 95 tokens, its steps after a prefill of 72 and of 92, and
  three planes are within 9e-4 of the float pass's logits (KL under 2e-9); a Metal pass of the
  95 is 0.11 away (KL 2.0e-4; 0.42 and 2.4e-3 with `OXINFER_DS4_EXACT_PREFILL=0`) and has the
  other token ahead by 0.002. That is the half-precision operands of the GPU's matrix units:
  with `OXINFER_METAL_MMA=0` the Metal pass is 7e-4 from the float pass (KL 1.9e-8), and the
  prefill of the two prompts above takes 33.4 / 33.6 s and 45.2 / 45.4 s instead of 31.7 s and
  39.5 / 39.2 s (their 24 tokens are the same either way). That was left as
  it was then (6% and 15% of a prefill for choices between tokens a few hundredths of a logit
  apart), and is now settled by the length of the pass:

  **Short passes are exact on the GPU.** Which products need their operands whole was measured
  on that 95-token pass (`OXINFER_DS4_GPU_EXACT`, a mask: 1 the attention's input projections,
  2 `wq_b`, 4 the indexer's projections, 8 attention itself, 16 the output projection, 32 the
  router's GEMM, 64 the experts, 128 the engram projection), against the CPU's float pass:

  | exact products | largest logit difference | KL | the two candidates |
  |---|---|---|---|
  | none (as before) | 0.106 | 2.0e-4 | the other one ahead by 0.002 |
  | the router (32), attention (8), the indexer (4) | 0.106 | 2.0e-4 | the same logits as none |
  | the experts (64) | 0.223 | 5.9e-4 | +0.030 |
  | the input projections (1) | 0.222 | 6.0e-4 | +0.028 |
  | `wq_b` (2), the output projection (16), the engram (128), each alone | 0.019-0.020 | 6.0e-6 to 7.6e-6 | +0.023 to +0.025 |
  | all but the experts (191) | 0.106 | 1.2e-4 | +0.005 |
  | the experts and the input projections (65) | 0.019 | 5.3e-6 | +0.024 |
  | the experts, the input and output projections, `wq_b` (83) | 0.0006 | 1.2e-10 | +0.026, as the float pass |
  | all (255, the same logits as `OXINFER_METAL_MMA=0`) | 0.0007 | 1.9e-8 | +0.026 |

  No part of the pass carries the error alone (the experts exact, or the projections exact,
  leave it larger than neither: the roundings partly cancel), so nothing short of the four
  products of mask 83 is as good as the float pass, and the experts are what costs. The cost,
  the same prompt read in turn with and without them (each run a new process, three rounds,
  load averages 2.5 to 12 from the machine's other work): 95 tokens 20.1-20.5 s either way; 217
  tokens 27.08 / 26.96 / 27.10 s against 26.03 / 26.72 / 26.53 s (2%); 521 tokens 26.87 / 27.20
  / 26.84 s against 25.04 / 25.25 / 25.11 s (7%); 682 tokens 32.07 / 30.42 / 30.44 s against
  27.64 / 27.92 / 28.00 s (9%); with every product exact, each prompt read after another
  document's, 1,578 tokens 45.76 / 45.38 / 45.72 s against 40.41 / 39.69 / 39.77 s (15%) and
  1,789 tokens 48.41 / 48.41 / 48.35 s against 41.89 / 41.84 / 41.75 s (16%). (Read after another
  prompt, a prompt's pass takes up to 8 s longer than read again, whatever the setting: its
  experts are not in memory. Only runs in the same position compare.) So a pass of up to 256
  tokens runs those four products exact by default (`deepseek4::GPU_EXACT_ROWS`), and a longer
  one runs as before: there the half-precision pass is 0.27 to 2.2 from the exact one in its
  largest logit and KL 2.0e-7 to 1.6e-3 on the five prompts above, with the same first token
  each time (the two candidates 0.14 to 13.8 apart). `OXINFER_DS4_GPU_EXACT=83` makes every
  pass exact at the cost above, `=0` none. V4's passes are unchanged (not measured).

  With that default, three prompts from the command line (the system prompt, 68 to 73 prompt
  tokens, 64 tokens at temperature 0, default settings) give the same text on Metal and on
  the CPU: the sailing prompt ("... called "close-hauled"—by using the sails as airfoils ...",
  which parted at its 24th token before), "Why is the sky blue? Answer in two sentences." and
  "Write a short story about a lighthouse keeper who finds a message in a bottle.".

  From the command line after the change (64 tokens, temperature 0, no prompt cache): that
  prompt on Metal and on the CPU (with its draft: 28 of 36 drafts accepted), and the drawn
  picture on Metal, on the CPU and with `--draft auto` on each: "A red circle and a blue
  square sit on a white background above a green horizontal band." and the same 19 tokens
  four times (11 of 12 drafts accepted in the three runs that drafted).
- CPU decode against Metal decode, the same six prompts: the same tokens at all 33 steps on four
  (mean KL 0.0002-0.008), and on two of the three short raw prompts without a BOS a parting at
  steps 0 and 2 (the instability above; with the BOS, 33 of 33 twice, mean KL 0.0001-0.0009,
  and 17 of 33). The 96-token story of the speed runs below is the same text in every run, CPU
  and Metal.
- Decoding needs MXFP4 expert kernels on the Metal stream (`mvxd_MXFP4_pair` / `_sum`; without
  them the plan declined and every step ran on the CPU). `metal::ds41::tests::experts_match_cpu`
  holds them against the f64 products of the dequantized values (within 1e-4),
  `gpu_decode_mxfp4_experts` a tiny model with MXFP4 experts against the CPU path on the same
  values as floats (6e-6 of the logits' scale). The kernels alone, 6 experts of 2304 x 5120
  (`decode_experts_bench`): 185 us, 610 GB/s of weights, 4e-7 from the dequantized product
  (IQ1_M: 287 GB/s).
- Decode speed, 96 tokens after the 20-token lighthouse prompt, no drafting, interleaved runs:
  **Metal 5.3 / 6.4 tok/s, CPU 6.3 / 6.2 tok/s**; after `--cold-start` 5.8 and 6.0; Metal in
  a later run 7.3. Both are
  bound by storage: 88-89% of the experts a step uses are in the part cache, the rest (0.4-0.7
  GB a token) is read, and the CPU path waits for reads 53-58% of its time. Of a Metal step's
  100-330 ms, 37-58 ms are GPU time (15-21 partial passes), the rest expert reads. llama.cpp
  on the greedy prompts: 1.0-1.2 tok/s (16 threads, `--no-repack`: with its default repacking
  it copies the Q8_0 and MXFP4 tensors into its own memory, which this machine does not have).
- Expert prediction into a full part cache cost speed here: 4.3-4.7 tok/s with it (33 experts
  read ahead a step for 25 misses instead of 29) against 6.0-6.3 without, so the default now
  predicts only while the part cache has room (`--stream-predict 2` forced: 4.6 tok/s).
- With the DSpark draft: slower than without on Metal, slightly faster on the CPU, so Metal
  does not take it by default on this machine
  ([measurements](#the-v41-draft-on-the-real-weights)).
- Prefill is bound by storage too: a pass of a few hundred tokens routes to most experts of
  every layer (217 of 384 a layer for a 217-token pass, 304 for 1,789 tokens), the part cache
  holds 22% of them, and a pass reads 100-175 GB at up to 5.7 GB/s. On the CPU: 521 tokens of
  wikitext in 32.9-33.3 s (three runs, each after another prompt's run; 26-28 s when the run
  before was the same prompt), a 217-token pass (a prompt with a picture) in 27-28.5 s, 1,789
  tokens in 59 s. The 9-token prompt: 2.7-2.8 s on the CPU path, 5.1-5.9 s on Metal (the
  expert buffers are wrapped first).
- Metal prefill was two to five times slower than that for prompts of a few hundred tokens,
  and it was memory, not the GPU. The decode plan wraps the experts of the part cache while
  the prompt is processed, and wrapped experts are wired: 63 GB that the system cannot take
  back, on top of the 8 GB resident, while the pass reads its own experts through what is left
  of 96 GB. The experts wired were another prompt's (what the run before left in memory), so
  few of them were of use, the reads stalled and the GPU waited for pages (25-76 s of "GPU
  time" for 250-400 small submissions). A bulk pass, one of 32 tokens or more here (enough
  for half of a layer's experts to be chosen), now lets the wraps go first and the plan wraps
  again at the first decode step, after the part cache has forgotten the experts the system
  dropped meanwhile (`deepseek41::gpu::before_bulk_pass`, `StreamHook::prune_parts`). Each
  run after another prompt's run, old build and new interleaved:

  | prompt | wraps held | let go | CPU |
  |---|---|---|---|
  | 217 tokens (picture) | 48.3 / 58.2 / 61.3 s (74.8 and 74.9 in an earlier pair) | 21.2 / 21.2 / 20.8 s | 27-28.5 s |
  | 521 tokens | 87.7 / 98.8 / 190.0 s | 40.2 / 79.9 / 33.6 s | 32.9 / 33.3 / 33.3 s |
  | 1,789 tokens | 46.2 / 80.4 / 67.4 s | 48.4 / 47.3 / 142.1 s | 59 s |
  | 9 tokens (not a bulk pass) | 5.2 / 5.1 / 5.2 s | 5.3 / 5.2 / 5.3 s | 2.7-2.8 s |

  (The 79.9 s and 142.1 s runs read at 1.9-2.4 GB/s instead of 4-5: another job was
  compiling on the machine during the second, the first was not explained. A pass of 1,789
  tokens uses nearly every expert, so the wired
  ones were hits and holding them cost nothing.)
- The first tokens after such a prompt were slow on both paths, the part cache holding another
  subject's experts: a step missed 45-83 of its 240 experts instead of about 30 and took
  200-320 ms on Metal, 130-240 ms of it expert reads (6 GB/s) and 50-75 ms GPU time in 20-27
  passes (`OXINFER_DS41_TRACE=1`). The 96 tokens after the 521-token prompt: 19.2 s on Metal
  (5.0 tok/s; the 3,360 experts wrapped in 0.8 s at the first step) and 19.9 s on the CPU path
  (4.8 tok/s), the same tokens. Over the first 48 tokens the runs above gave 14.9 and 20.1 s
  on Metal (19.2 and 41.2 s with the wraps held through the prefill) and 12.0 s on the CPU.
- What bounds a step, and what was done about it. Storage: this SSD reads 6.75-7.0 GB/s of
  uncached expert spans however it is asked (90 spans of 6 MB with `F_RDADVISE` and a touch
  or `pread`, on 1 to 32 threads: 81-84 ms; page faults alone 2.9 GB/s, `madvise(WILLNEED)`
  2.7-2.8 GB/s), and a steady step reads 0.48-0.57 GB (26-31 of its 240 experts), 70-85 ms of
  SSD time; the GPU work of a step is 45-60 ms in chunks, 22-25 ms as one pass. Per missed
  expert a Metal step spent 2.85 ms in expert I/O (6.6 GB/s), nearly all of it waiting in the
  wrap for the pages being read; reading with 16 threads moved the wait and changed nothing.
  So more parallel reads do not help, and two things did:
  - Reads and GPU work in sequence on Metal (a chunk of layers, its misses read, the next
    chunk): a step took the sum, 143 ms steady. A [sweep](#decode-on-the-gpu-a-whole-token-per-command-stream)
    now finds the later layers' misses while the first ones are read.
  - The part cache after a prefill held the experts of the text decoded before: a pass of
    hundreds of tokens only fills free room. The prompt's last tokens are the best guide to
    the first steps' experts, so a pass of more than 24 tokens now has the part cache keep
    the experts of its last 24 tokens as its most recent ones, within two thirds of the
    cache (`StreamHook::keep_parts`; `OXINFER_DS4_KEEP_TAIL=0` for comparisons). Replaying
    the recorded routes of two prompts and their replies against a cache of 3,360 experts,
    the first 10 steps miss 67 and 74 experts a step keeping nothing, 48 and 56 keeping the
    last 8 tokens' experts, 39 and 51 with 16, 29 and 48 with 24, 30 and 50 with 32
    (frequency-based choices were no better). A prompt of 620-640 tokens routes to 9,965
    experts (249 a layer of 384), three times the cache.

  Measured: two prompts on unrelated subjects (642 tokens on volcanoes, 624 on databases,
  with the system prompt), alternating, so each run follows the other subject's; 200 greedy
  tokens, no draft, no lookup; the build before and this one interleaved, three rounds each
  (the three runs of a cell within 2%; load average 2-5 for Metal, 9-15 from other jobs
  during the CPU rounds). Tok/s over tokens 1-10 / 11-50 / 51-200, and the experts missed a
  step over the first 10:

  | | volcanoes | misses | databases | misses |
  |---|---|---|---|---|
  | Metal before | 2.6-2.7 / 5.7-5.8 / 7.0 | 74-79 | 2.8 / 4.8 / 6.4 | 70 |
  | Metal, sweep only | 2.9 / 6.8-6.9 / 9.0-9.1 | 86 | 2.7 / 5.1-5.2 / 7.7-8.0 | 92 |
  | Metal now | 4.6 / 7.3 / 9.1 | 40 | 3.6 / 5.6 / 7.8-7.9 | 61 |
  | CPU before | 3.6-3.8 / 5.6-5.7 / 6.9 | 65-68 | 3.6 / 4.8-4.9 / 6.0-6.1 | 69 |
  | CPU now | 5.7-5.8 / 5.8 / 6.8-6.9 | 32 | 4.4 / 4.7-4.8 / 6.0-6.1 | 50 |

  All 200 tokens: Metal 6.2-6.3 -> 8.3 and 5.6-5.7 -> 6.8-6.9 tok/s, CPU 6.3-6.4 -> 6.5-6.6
  and 5.5-5.6 -> 5.6-5.7; the same text from every build and device. The prefill is
  unchanged (31-33 s for either prompt on both paths, 130-133 GB read). After the 20-token
  lighthouse prompt (72 tokens with the system prompt, 128 tokens): Metal 2.4 / 5.0 / 6.5-6.6 ->
  2.5-2.6 / 5.6 / 8.0-8.1 tok/s. What is left is the SSD: a Metal step of 56 misses (1.05 GB,
  154 ms at 6.85 GB/s) takes 176 ms, one of 9 misses 59 ms. The CPU path reads a layer's
  experts when its router has run and waits for them 51-58% of a steady step; nothing was
  changed there but the kept experts.
- Long prompts, the passphrase test above, Metal. 7,067 tokens: prefill 37.4 tok/s (189 s,
  641.5 GB read from storage, 3.4 GB/s), the passphrase found, peak footprint 7.0 GB; the 14
  tokens of the answer at 2.9 tok/s with prompt-lookup drafting (the prefill leaves other
  experts in the part cache than decoding uses). 16,052 tokens (72 kB of wikitext, the
  passphrase 2% in): prefill 35.2 tok/s (456 s, 1,349.5 GB read from storage, 3.0 GB/s, the
  reads 65% of the time), the passphrase found, the 13 tokens of the answer at 2.4 tok/s.
  Longer prompts were not run.

#### Decode and prefill against llama.cpp

The same file, 18 threads both, greedy, `--no-system`, interleaved runs under one lock (load
average 2-12 from other jobs). Decode: 128 tokens after a 20-token prompt ("Write a short story
about a lighthouse keeper..."), without prompt-lookup drafting; prefill: the 7,666-token
passphrase prompt above and a 1,933-token wikitext prompt. "Cold" is a start after the model's
pages were dropped from the page cache (oxinfer's `--cold-start`, which every streamed run used
to do); "warm" a second run. llama.cpp (b11870+, master `225a534`) runs on the CPU (`-ngl 0`) or
with the dense weights on Metal and the experts on the CPU (`-ngl 99 -ot exps=CPU`, its best
setting here: the 231 GB do not fit in its Metal buffers).

| | oxinfer before (master `19e037a`) | oxinfer now, cold | oxinfer now, warm | llama.cpp CPU | llama.cpp Metal + CPU experts |
|---|---|---|---|---|---|
| decode, tok/s | 8.9 (cold: every run was) | 12.2 | 15.5 | 0.32 cold, 0.38 warm | 5.7 cold, 6.0 warm |
| prefill 7,666 tokens, tok/s | 85.3 | 108.0 | 134.0 | | |
| prefill 1,933 tokens, tok/s | | | 125.4 | | 22.5 |

Greedy tokens: the six prompts above give llama.cpp's 33 tokens at every step (198 of 198; mean
KL 0.0004-0.0045, as before); perplexity (16 chunks of 512) 2.9764 against llama.cpp's 2.9774
(2.9751 before: the prefill router's sums are a GEMM's now).

Where a warm decode step goes (64 ms; `--profile` phases, which nest in its categories):

| phase | ms / token | |
|---|---|---|
| routed + shared experts | 33 | CPU decode kernels; the IQ1_S / IQ1_M / IQ2_XXS experts are compute-bound (one core: IQ1_S 7.5 GB/s, IQ1_M 4.9, IQ2_XXS 8.1; all threads ~60-80 GB/s), the Q5_K shared expert reads at ~200 GB/s |
| attention output projection | 10.2 | 52 MB of Q5_K per layer, ~205 GB/s |
| `wq_b` | 5.2 | 29 MB of Q5_K per layer |
| hyper-connection mixes | 2.6 | |
| attention (window + 512 chosen keys) | 2.5 | |
| expert reads (stalls) | 2.2 | 20-30 ms on a cold cache |
| attention input projections | 2.1 | |
| LM head | 1.9 | |
| router | 1.8 | |
| engram (48 rows of the 110 GB table, projection) | 1.2 | 3.8 cold |

Of the 7.09 GB a token reads, 5.4 GB are the resident dense weights (Q5_K, Q8_0, BF16) and ~1.7
GB routed experts. Decode runs on the CPU: the Metal backend has no decode graph for this family,
and a hybrid did not pay (below).

What changed:

- Streaming kept nothing of an earlier run (it dropped the whole model from the page cache at
  start): the experts found cached now fill the part cache (see [streaming](streaming.md)). The
  part cache treats decode and prefill differently already: a decode step's few experts are
  least-recently-used, a prefill chunk (half of a layer's experts or more) only fills free room.
  On a warm start 100% of a decode step's experts are hits; from cold, 90% over the first 128
  tokens.
- The one-token router (384 x 5120 dot products per layer) and the 24 hyper-connection
  projections ran on one thread: 7.1 -> 1.7 ms and 4.9 -> 2.5 ms per token. The output
  projection's 8 groups run as one batch: 11.2 -> 10.1 ms.
- IQ1_S rows (64% of the expert bytes) take the `+-1/8` delta out of the weights (`8 sum(g x) +
  delta sum(x)`, bit for bit the old sums): 6.0 -> 7.5 GB/s per core.
- Prefill: the engram rows of a chunk (~50k scattered pages) are requested all at once (2.1 ->
  0.9 ms per token at 8k), the router is one f32 GEMM per chunk (0.8 -> 0.4 ms per token). The
  expert GEMMs of a 2048-token chunk do run on the GPU (the routed experts wrapped per pass): 2.8
  ms per token at 8k with the reads they wait for (1.0 ms of it stalls when warm), the GPU busy
  16 s of the 66 s.

Tried and not kept: the feed-forward block on the GPU during decode (the shared expert and the
routed experts of a layer in one Metal plan, the rest of the layer on the CPU): same tokens, but
7.9 tok/s against 11.0 on the CPU, because a GPU that idles between short bursts runs them at a
third of its speed (1.0 ms of GPU time per layer instead of 0.3; see
[streaming](streaming.md#gpu-decoding-with-streamed-weights-mixed-gpu--cpu)), and each of the
40 round trips costs ~0.2 ms besides. The dense matvecs alone on the GPU, one submission per
matmul: 4.8 tok/s.

#### Decode, round 2: the expert kernels

Same setup and prompt as above (128 greedy tokens, no lookup drafting), the round above's binary
(`6883fa0`) against this one, interleaved under the bench lock; other agents loaded the machine
throughout (load average 2-16), so the figures are pairs taken minutes apart:

| | round 1 (`6883fa0`) | now |
|---|---|---|
| decode warm, quiet pairs (load 2-4) | 15.3-15.8 tok/s | 16.3-16.8 tok/s |
| decode warm, loaded pairs (load 10-13) | 13.3 / 13.5 / 14.6 / 14.7 | 14.1 / 14.7 / 15.2 / 16.9 |
| decode cold (`--cold-start`, 23.8 GB read), two pairs in either order | 11.3 / 11.9 | 10.3 / 12.2 |

(Cold, 10% of the experts come from the SSD and the step stalls on them ~30% of the time; the kernels change nothing there.)

The same text in every run; the six greedy checks give dumps bit for bit those of the round above
(llama.cpp's 33 tokens at every step, 198 of 198, mean KL 0.0004-0.0045), perplexity 2.9764 as
before: every change below keeps the arithmetic.

A warm step now (59.5 ms, `--profile`): routed + shared experts 31.1 ms (gate / up batch ~18,
down batch ~10, activations ~1.5, expert reads 1.0), attention output projection 10.6, `wq_b`
5.3, hyper-connection mixes 2.6, attention 2.5, input projections 2.2, LM head 2.0, router 1.2,
engram 1.1.

Kept:

- One-token IQ1_S, IQ1_M and IQ2_XXS rows two at a time (`kernels_ggml.rs`, `*_rows::<2>`): the
  activation vectors loaded once for both rows, a block's index bits read as whole words, the
  scales and delta signs unpacked in vectors. IQ1_M puts the ternary grid entries straight into
  the dot products and weighs its per-8 delta signs with the activations' sums of 8 (formed once
  for both rows); IQ2_XXS takes one SDOT chain and one scale per 32 and multiplies the grid values
  by +1 / -1 sign bytes. Bit for bit the one-row kernels (and so the multi-token ones). One core,
  random 2304 x 5120 rows: IQ1_S 7.5 -> 8.4 GB/s, IQ1_M 4.9 -> 7.1, IQ2_XXS 8.1 -> 8.7; 18
  threads, 27648 x 5120 from DRAM: IQ1_S 85 -> 83-95 (no clear gain), IQ1_M 52 -> 73-75, IQ2_XXS
  83-87 -> 90-92.
- The router reads its bf16 weights in place (`kernels::dot_bf16_exact`, the f32 `dot`'s lanes
  and order over the widened values, so the same routes): 1.9 -> 1.2 ms.
- The experts' activations of a short pass run in one parallel region (a task per expert).
- An on-demand request probes one page of each chunk to find it cached instead of three (a
  `mincore` costs ~1 us however small): expert reads 2.2 -> 1.0 ms when warm.

What bounds the experts: the IQ kernels are bound by the instructions a grid entry costs, not by
memory. Per 8 weights: the index from two bit fields (2-3 scalar operations), the table load, the
insert into a vector, a share of the SDOT; about 190 instructions per 256-weight IQ1_S block,
~8 a cycle. Measured by elimination on one core: constant table addresses (no index arithmetic)
read IQ1_S at 25 GB/s, the real kernel at 8; a 2 KB table instead of 16 KB changes nothing (no
cache effect); one more scalar operation per entry costs 20%. All 18 threads reach ~85-95 GB/s on
IQ1_S (6 threads ~39: the slower 12 cores add ~4 GB/s each), against ~285 GB/s of plain streaming
reads; the dense Q5_K matrices reach ~210 GB/s from 12 threads on (no gain from software
prefetch at 0.5-4 KB ahead).

Tried and not kept:

- The grid indices formed in vectors (TBL, shifts and inserts: 4 operations for 8 entries) and
  taken out per entry (`umov`), through the stack (vector stores, scalar loads), or as byte
  offsets two at a time (64-bit lanes): 7.0, 6.6-6.9 and ~7.4 GB/s against 8.4. Getting them back
  into general registers costs what the scalar arithmetic did.
- Row pairs that keep both rows' 16 unpacked vectors live (spills): 6.1 GB/s.
- Some routed experts on the GPU while the CPU runs the others and the shared expert (a Metal
  plan for the last 1-3 of the 6, on a thread of its own, the sums added after): 15.0 / 14.2 /
  13.1 tok/s for 1 / 2 / 3 experts against 16.4 with none. Two experts take 0.3 ms of GPU time
  but 0.6-1.2 ms from submission to completion; the CPU's share takes 0.53 ms; with 15-17 CPU
  threads the same.
- The probes of an on-demand request on the pool's threads: 8.7 ms instead of 2.2 (the calls
  serialize in the kernel).

So the remaining decode time is the expert matmuls (~28 ms: the routed IQ kernels compute-bound,
the shared Q5_K expert ~4 ms of it at memory speed) and the dense matmuls (~21 ms at ~210 GB/s). Beyond that, only a whole-token Metal decode graph
(the GPU reads ~2x the CPU's bandwidth and does table lookups cheaply) would change the picture;
it needs every V4.1 op on the device (hyper-connection mixes, the compressor and indexer
attention with sinks, the grouped output projection, engram rows, routing with streamed experts
wrapped from the page cache), and was not attempted.

#### Decode on the GPU: a whole token per command stream

The round after that built it: a decode step of V4.1 runs on Metal as one stream of command
buffers, with no CPU round trip inside the token (`src/metal_ds41.rs` / `.metal`, the model side
in `src/deepseek41_gpu.rs`). It is on by default with Metal; `--stream-gpu off` (engine / C API /
server key `stream_gpu=0`, `gpu::set_stream_decode(Some(false))`, `OXINFER_STREAM_GPU=0`) keeps
decoding on the CPU, which also stays the fallback for whatever the plan cannot take
(interventions, image positions, multi-token passes, a model the kernels do not fit).

What runs where:

- The host computes what only it has or what costs nothing: the input embedding row, the 48 engram
  rows (a 110 GB mapped table: looked up and dequantized before the step, 2 x 24 x 256 floats),
  the rotary angles of the position. Prefill, speculative verification and fallback steps stay on
  the CPU path.
- Everything else is on the GPU: the hyper-connection mixes (24 dot products of 20480 split over
  200 threadgroups, then the Sinkhorn iterations on one SIMD-group, the sums over a row and a
  column of the 4 x 4 matrix by shuffles), collapse + RMS norm, the projections (the decode matvec
  kernels of `metal_decode.metal`: Q8_0, Q5_K, bf16 at 450-560 GB/s), the key sources'
  compressors (rate-2 pooling, rate-1 latents) and index keys, the lightning indexers (32 heads,
  one per lane) with a radix-select top-512 that keeps the CPU's tie rule (lower position first),
  the candidate blocks of layer 20, the window + compressed attention with sinks (split over
  chunks of 32 keys, 8 heads a threadgroup sharing the key loads, then a combine that undoes the
  rotation), the grouped output projection (8 matvecs), the engram gates, routing (sqrt-softplus,
  bias, top-6, renormalized, on one SIMD-group), the shared expert (clamped SwiGLU pair) and the
  routed experts, the LM head.
- The host session stays authoritative. Each GPU step appends its keys (window key, the
  compressors' pending rows, compressed and index keys) to the session; the device copies (a
  128-row window ring per layer, the compressed and index keys of the four key sources) catch up
  from it after a prefill, a CPU step or a rollback (a rollback re-uploads the whole window: the
  device wrote ring rows of positions still in it).

How the GPU reaches the routed experts. Wrapping the expert tensors whole is not an option: a
no-copy buffer wires its pages when it becomes resident, and 115 GB of experts neither fit nor
are in memory. So the streamer's part cache is the GPU's expert cache: every expert it holds is
wrapped (three no-copy buffers over its page-cache pages, in the queue's residency set) and its
addresses are written to a per-layer table of 384 + 1 entries that the expert kernels index with
the router's choice. The streamer logs what enters and leaves the part cache
(`StreamHook::track_parts` / `part_changes`), and the wraps follow before each step (~75 us an
expert, in parallel; a first fill of 8k experts takes ~0.6 s, done on a thread of its own while
the prompt is prefilled). The memory so wired is the part cache's (90 GB here, beside 5.4 GB of
wrapped dense weights). The least-recently-used bookkeeping of a step's experts runs while the
next step is on the GPU.

Routing without a round trip, and misses: the router kernel checks the chosen experts' table
entries. An expert without an address is recorded (layer, expert) and replaced by a zero expert
with weight 0. After the pass the host reads the missed experts (all of them requested at once),
wraps them and runs the token again from the first layer that missed: every cache write of a step
goes to a fixed place, so a rerun is exact. Warm, a step misses nothing. While a step missed
experts, the next ones run in chunks of 4 layers, each waited for (`OXINFER_DS41_CHUNK`): a miss is
read before the layers after it run on a wrong guess and miss experts of their own, at ~0.3 ms
per chunk of round trip; a step that misses nothing goes back to one stream.

Once the part cache is full (a model with more experts than it holds, where the router's
predictions are off), a pass that misses does go on over the layers after the miss, on the
zero expert, while the missed experts are read: a sweep. Those layers list the experts they
miss in turn, whose reads a thread of its own requests as they are listed (a request waits
while storage has many reads queued, 2 ms an expert on an M3 Ultra), until the bytes requested
would have arrived at 6 GB/s; then the pass runs again from the first miss, in chunks, each
waiting only for its own experts. The reads of a step so overlap its GPU time instead of
sitting between its chunks; the price is the experts a wrong guess asks for (34 misses a step
instead of 30 on the 1214 model below). `OXINFER_DS41_SWEEP=0` turns it off;
`gpu_streamed_misses_are_exact` holds steps, a pass of several tokens and chained greedy
passes of a streamed tiny model whose part cache is smaller than two steps' experts against
the same model in memory, bit for bit.

Measured (same setup as above: 128 greedy tokens after the lighthouse prompt, no lookup drafting,
interleaved under the bench lock, load 4-10 from other jobs; "warm" after a 1,933-token prefill
filled the part cache, "cold" with `--cold-start`):

| | CPU decode (this round's binary, `--stream-gpu off`) | GPU decode | llama.cpp Metal + CPU experts (round above) |
|---|---|---|---|
| decode warm, tok/s | 17.1 / 17.0 / 15.1 / 13.9 | 47.4 / 44.8 / 42.5 / 37.9 | 6.0 |
| decode warm, default prompt-lookup drafting on, tok/s | 16.3 | 47.1 | |
| decode cold, tok/s | 12.1 / 12.1 | 14.3 / 13.5 | 5.7 |

(The spread of the warm runs is other jobs' load on the GPU and CPU; the same text in every run.
The lighthouse prompt gives prompt lookup nothing to draft, on either path.)

Warm, a step takes 21 ms (47 tok/s once the run is going; the 128-token figure includes the
first step and the prefill's tail). Cold, a step reads the same ~24 GB from the SSD over the 128
tokens as the CPU does and runs ~17 partial passes of the layers instead of one.

Where a warm step's GPU time goes (`OXINFER_DS41_PROFILE=1`: each stage in a command buffer of
its own, summed per kind; 18.8 ms of the 21):

| stage | ms / token | |
|---|---|---|
| routed experts (gate / up pair, down sum) | 6.0 | ~1.8 GB of IQ1_S / IQ1_M / IQ2_XXS / IQ2_S at ~300 GB/s |
| attention output projection (8 groups + `wo_b`) | 3.7 | 2.1 GB of Q5_K at ~560 GB/s |
| router, shared expert, mixing weights | 2.7 | |
| `wq_b` | 2.3 | 1.15 GB of Q5_K at ~500 GB/s |
| attention (window + 512 keys, combine) | 0.95 | |
| hyper-connection dot products + collapse | 0.9 | |
| attention input projections | 0.8 | |
| LM head | 0.7 | 455 MB of Q5_K |
| engram projections and gates | 0.35 | |
| hyper-connection post | 0.3 | |
| norms, compressors, indexers | 0.2 | |

The remaining ~2 ms are the dependency barriers (~14 a layer) and the command buffer boundaries.

Correctness: the six greedy checks against llama.cpp give its tokens at every step for five
prompts (165 of 165; mean KL 0.0004-0.0033); the thinking prompt departs at step 13 of 33, at a
near tie (top-2 log-probability gap 0.016 here, 0.064 in llama.cpp; the CPU path keeps llama.cpp's
token there). Against the CPU path, mean KL 0.0002-0.0040 per prompt (the same size as the CPU
path's own distance to llama.cpp: the CPU quantizes activations to int8, the GPU keeps them in
f32). Perplexity (prefill, unchanged) 2.9766. Each kernel has a unit test against a CPU
reference (`metal::ds41::tests`), and a small random V4.1 model at the kernels' sizes decodes 24
steps on the GPU within 1e-3 of the CPU path's logits, through the indexer's choice, the
candidate blocks, rate-2 pooling, engram rows, CPU steps in between and a rollback
(`deepseek4::v41::gpu::tests`).

Kept:

- The IQ1_S and IQ1_M decode matvecs as dot products of their own (the grid entries' signed
  bytes against x, the delta applied to the sums of x): 2304 x 5120 IQ1_S 142 -> 224 GB/s, IQ1_M
  160 -> 229 GB/s, a 129280-row matrix 239 -> 338. The multi-token matvecs (verification) use
  the same chunk arithmetic, written out with contraction off and shared by both kernels
  (`iq1s_acc` / `iq1s_end`, `iq1m_grp`), so a verification pass gives the one-token bits
  (`decode_mvk_matches_single_token`); the one-token kernel keeps decoding each grid entry as it
  uses it (a version that decoded the whole chunk first, as the multi-token kernels do, read IQ1_S
  at 183 GB/s instead of 219).
- Sinkhorn on one SIMD-group instead of one thread (in-projection stage 2.8 -> 0.8 ms a token),
  routing on one SIMD-group instead of 1024 threads with barriers (3.8 -> 2.7 ms with the
  above).
- Layers in chunks while experts miss: cold 10.7 -> 13.5 tok/s (one stream with whole-token reruns:
  2-5 passes a step).

Tried and not kept:

- The same for IQ2_XXS (signs applied as +-1 vectors): slower than the GEMM dequantizer's loader
  (2304 x 5120: 14.9 -> 15.9 us).
- Four expert rows a threadgroup (each chunk of x loaded once for four rows): 6.2 ms against 6.0.

Not done here (the round below did it): a multi-token GPU pass (prompt-lookup verification ran on
the CPU path), chaining greedy steps on the device (`TextLm::decode_greedy`), faster IQ2_XXS /
IQ2_S expert kernels.

#### Decode on the GPU, round 2: chained greedy passes, verification passes, expert kernels

Same setup: master before this round (`4bb69f8`) against this round's binary, interleaved under
the bench lock, each binary run twice in a row so that the second run starts warm for it (each
process's part cache leaves the page cache a little colder for the other binary), load 4-10
from other jobs; the lighthouse prompt (128 greedy tokens, no lookup) and a code prompt (add a
docstring to each function of a 40-line Python module and reply with the whole module: 256
tokens, mostly copied, so prompt lookup drafts most of it).

| | before (`4bb69f8`) | now |
|---|---|---|
| decode warm, lighthouse, no lookup, tok/s (second runs) | 40.8 / 42.2 / 42.6 | 46.0 / 47.0 / 47.5 |
| the same, earlier runs at load 4-5 | 41.7 / 43.3 | 49.7-50.2 (4 runs of this code, the dropped fusion below switched off) |
| decode warm, code prompt, prompt lookup on (the default), tok/s | 36.0 / 30.9 (CPU verification, 1.18 tokens a pass) | 47.2 / 53.5 (GPU verification, 1.7-1.9 tokens a pass) |
| decode warm, code prompt, `--no-lookup`, tok/s | | 43.3 / 42.3 |
| decode cold (`--cold-start`, 24.3 GB read), tok/s | 14.5 | 14.4 |
| GPU time of a warm step (`OXINFER_DS41_PROFILE=1`, same run conditions) | 20.9 ms | 19.6 ms |

The same text in every run, with and without lookup and chaining (the verification passes give
the one-token logits bit for bit, see below).

Where a warm one-token step's GPU time goes now (ms; the profiled pair above, a loaded GPU: the
round above measured 18.8 ms for the same stages on a quieter one):

| stage | before | now |
|---|---|---|
| routed experts | 6.65 | 5.01 |
| attention output projection | 3.98 | 4.11 |
| router, shared expert, mixing weights | 2.93 | 2.98 |
| `wq_b` | 2.72 | 2.84 |
| attention | 1.16 | 1.19 |
| hyper-connection dot products + collapse | 0.98 | 0.90 |
| attention input projections | 0.84 | 0.86 |
| LM head (+ the greedy argmax now) | 0.74 | 0.75 |
| engram | 0.38 | 0.38 |
| hyper-connection post | 0.36 | 0.37 |
| norms, compressors, indexers, embedding | 0.19 | 0.21 |

On a quiet GPU the experts stage went 6.0 -> 3.7-3.9 ms (profiles of the same binaries at load
4-5: before 17.1 ms a step, now 15.4-16.1).

Correctness: the six greedy checks (`deepseek4_check --greedy`, the GPU one-token step path) give
llama.cpp's tokens at every step for five prompts (165 of 165; mean KL 0.0004-0.0033); the
thinking prompt departs at step 13, at the same near tie as before. Against the CPU path, mean
KL 0.0002-0.0040 per prompt; against the round above's GPU dumps, every step's top token the
same, mean KL 0.0000 (largest top-5 log-probability change 0.048: the new expert kernels sum in
another order). Perplexity (prefill, unchanged) 2.9766. `decode_mvk_matches_single_token`
passes (it now covers the clamped SwiGLU pair).

##### Greedy passes chained on the device

Greedy decoding (the CLI's default, and the passes between prompt-lookup drafts) no longer goes
through the host between tokens (`TextLm::decode_greedy`, as Inkling-2 does): a pass ends with
the argmax of its logits on the device (two kernels, `sampler::argmax`'s rule: the first index
of the largest value, NaN never), and the next pass's first kernel reads its input row from
the embedding table at that token. The table (Q5_K, 455 MB) is wrapped for the device; every
GPU step now embeds on the device (the host writes the token id), so a chained pass and a plain
step compute the same bits.

The host still has two things to do between tokens: the engram rows (48 rows of the 110 GB
table, which only the host can read) and its copy of the caches. So each pass is queued in two
parts: its layers before the first engram layer (layer 0 here) are committed while the pass
before runs; the rest is encoded too, but committed only once the host has the token (read from
shared memory when the pass before completes) and has written the engram rows. The host then
updates its session and calls the caller's callback while the GPU works. Measured from the
token read to the release of the next pass: 0.15-0.18 ms (median over a run), less than layer
0's GPU time, so the GPU does not wait. Activation buffers have a row per pass slot (two slots
alternate), so a pass's first layers never overwrite the pass before.

Expert misses are handled as a step handles them: the queued first layers of the next pass ran
on the token of a pass that missed experts, so they are dropped; the pass runs again from the
first layer that missed, and while experts keep missing, passes run one at a time (in chunks of
layers, as before). A stop (end of the reply, the caller cancels) drops the next pass's queued
layers: they wrote rows of a position past the session's (`State::dev_pos` counts them; the next
sync puts back what they overwrote, which is nothing for the window keys: see the ring below).

Measured (same binary, `OXINFER_DS41_CHAIN=0` for the plain loop, 4 interleaved pairs at load
7-9): 44.3-45.6 tok/s chained against 41.1-43.2 one step at a time. Before, a step took 0.3 ms
of host time between GPU passes (step wall time minus GPU time) and the GPU idled meanwhile.

##### Verification passes on the GPU

Prompt lookup's verification (`dspark::Target::forward_verify`) runs on the GPU for passes of up
to 16 tokens (the drafts plus one), and gives each token the logits of a one-token step bit for
bit:

- Matvecs run on the decode library's exact multi-token kernels (`mvk_*`: the weights decoded
  once, each token's dot product the one-token kernel's arithmetic), of the one-token kernel's
  split. The shared expert's clamped SwiGLU pair was not among their modes: added
  (`MvMode::SiluClampPair` in `mvk_out`, and in `decode_mvk_matches_single_token`).
- Everything else runs token by token on the one-token kernels (mixing weights, norms, the
  compressors, the indexer's scores and top-512 per token, candidate blocks and masks per token,
  attention, routing, the routed experts), dispatched together between the same barriers.
- A token's key must not overwrite a window row that an earlier token of the pass still reads:
  the device's window ring has 128 + 16 rows, and the pooling rows of a rate-2 key source 32
  slots (a group's rows never overwritten by the later tokens of a pass). A rollback of up to 16
  positions leaves every window row the next step reads in place, so lookup's truncation after a
  verification costs nothing on the device.
- Unit tests: a pass of 2, 5, 11 and 16 tokens (from positions where groups pool across the pass
  and the indexer chooses) gives the logits of one-token steps bit for bit, and so do steps
  after a rollback into the pass (`gpu_pass_matches_steps`); a pass run again from any layer and
  a pass in chunks of layers give the bits of a whole pass (`gpu_rerun_and_chunks_are_exact`).
  On the real model, lookup on and off give the same text.

GPU time of a warm pass (code prompt, profiled): 1 token 16.2 ms, 2 tokens 25.3, 4 tokens 36.8,
8 tokens 85.2, 11 tokens 76.6 (`--lookup-fixed`). The routed experts cost each token its own
(3.4-3.8 ms a token: tokens do not share expert reads), and the multi-token matvecs read the
weights once but cost compute per token (`decode_mvk_bench` at these shapes, against one
one-token matvec: Q5_K 2 tokens 1.05-1.5x, 4 tokens 1.8-2.4x, 8 tokens 4.1-6x; the 8-token
class's two-row kernel is the slow one for Q5_K here, slower than the 16-token kernels'
sweeps). With the cost-aware lookup policy measuring these costs, the code prompt decodes at
47-54 tok/s with lookup against 42-43 without (1.7-1.9 tokens a pass, 85-95% of the drafts
accepted); text that gives lookup nothing to draft is not affected.

##### Expert kernels

The routed experts of V4.1 run on kernels of their own (`mvxd_<fmt>_pair` / `_sum`,
`MetalBackend::expert_pipe`; the generic MoE kernels are unchanged):

- IQ1_S / IQ1_M: the ternary grid as halves (a 2048-entry table, 16 bytes an entry), which the
  multiply-adds take without a conversion instruction (the kernels were bound by instructions,
  not memory); x's sums of 8 for the deltas formed at the x load, once for the rows sharing it;
  two rows of gate and up a SIMD-group.
- IQ2_XXS / IQ2_S: blocks read as 16-bit words, the signs applied to the magnitude bytes, instead
  of the GEMM dequantizer's loader.
- Sums: two rows a SIMD-group, the lanes over the (slot, chunk) tasks of all six slots (2304
  values are 72 chunks: a slot at a time left 24 of 32 lanes idle a third of the time).

`decode_experts_bench` (43 layers of 6 experts from memory, 2304 x 5120 pairs / 5120 x 2304
sums), GB/s before -> after: IQ1_S 344 -> 473 / 204 -> 324, IQ1_M 354 -> 435 / 219 -> 347,
IQ2_XXS 368 -> 401 / 239 -> 335, IQ2_S 469 -> 483 / 295 -> 401; weighted by the model's formats,
6.2 -> 4.5 ms of experts a token. The one-token IQ1_S / IQ1_M dots of the dense matvecs and
their sums shared with the multi-token kernels are unchanged.

Tried and not kept:

- A block's hyper-connection post computed by the mixing kernels after it (the dot products and
  the collapse forming the residual copies as they read them, the post stage and its barrier
  gone: 80 stages fewer a token): 48.2-48.7 tok/s against 49.7-50.2 without (4 pairs, same
  binary). The mixing stage went 0.73 + 0.28 ms (mixing + post) to 1.45 ms: each of the 25
  threadgroups of a split forms the same copies again.
- Expert kernels: several SIMD-groups a threadgroup, one row each (no gain); two rows sharing x
  without the half grids (noise); the sum split across SIMD-groups with a threadgroup reduction
  (40.6-41 against 42.8 us); x's sums precomputed with the grid kept as signed bytes (no gain:
  the conversion was the cost); IQ1_S's delta folded into a doubled 64 KB table (63 against 58
  us); 3 or 4 rows a SIMD-group (worse); half grids and sign masks for IQ2 (slower); two pair
  rows a SIMD-group for IQ2 (108 against 91 us).

Not done here (the round below tried them): tokens of a verification pass sharing an expert's
reads; a faster 8-token class of the multi-token Q5_K matvecs; the cold path; fewer barriers
(the only fusion tried lost, see above).

#### Decode on the GPU, round 3: verification passes, the cold path

Same setup (master before this round, `008a377`, against this round's binary, interleaved under
the bench lock, load 3-7 from other jobs throughout: the warm figures move 30% from run to run
with it, so pairs taken minutes apart are what compare).

| | before (`008a377`) | now |
|---|---|---|
| decode warm, lighthouse, no lookup, tok/s (second runs, 3 pairs) | 42.8 / 36.4 / 47.9 | 44.9 / 40.0 / 43.6 (the one-token step is unchanged) |
| decode warm, code prompt, lookup on, tok/s (4 pairs, each after a warm-up run) | 37.8 / 66.9 / 66.8 / 49.4 | 67.0 / 67.0 / 67.2 / 45.5 |
| GPU time of an 11-token verification pass, warm, ms (`--lookup-fixed`, profiled) | 148.4 | 139.3 |
| decode cold (`--cold-start`), tok/s, interleaved pairs | 14.7 / 15.0 / 14.3 | 15.1 / 15.5 / 15.6 |

The same text in every run, lookup on, off and `--lookup-fixed`. The code prompt with lookup
reaches 67 tok/s on quiet stretches with both binaries: its verification passes are of 1.8
tokens on average (2-4 tokens, where nothing changed); the 11-token figure is what this round's
Q5_K change buys (attention output projection 34.9 -> 30.4 ms a pass, `wq_b` 23.2 -> 20.3, LM
head 8.4 -> 6.8).

Correctness: the six greedy checks give the round above's dumps exactly (every step's top-5 log
probabilities identical; llama.cpp's tokens at every step for five prompts, 165 of 165, mean KL
0.0004-0.0033; the thinking prompt departs at step 13 as before; against the CPU path mean KL
0.0002-0.0040). Perplexity 2.9766. `decode_mvk_matches_single_token` passes with the new
variants.

Kept:

- Q5_K multi-token matvecs (`mvk_table`): 9-16 tokens in sweeps of 4 on two rows instead of
  sweeps of 8 (`decode_mvk_bench`, us at 11 / 16 tokens: 32768 x 1280 573 / 786 -> 480 / 711,
  1024 x 4096 63 / 83 -> 53 / 73, 5120 x 8192 465 / 643 -> 395 / 581; also faster on 4096 x
  4096, 12288 x 4096, 4096 x 12288 and 3072 x 2304), and long rows at 6-8 tokens the same
  (5120 x 8192: 8 tokens 306 -> 277, 6 tokens 233 -> 215; 4096 x 12288 357 -> 334). No Q5_K
  reason was found for the round above's 8-token pass (85 ms) costing more than its 11-token
  one (77): in isolation 8 tokens cost 3-5x a one-token matvec at these shapes and 11 tokens
  6-9x; that figure came from one profiled run on a loaded GPU and was not reproduced.
- Cold passes predict experts (`--stream-predict N`, engine / C API / server key
  `stream_predict`, `gpu::set_stream_predict`, `OXINFER_DS41_PREDICT` overriding them; default
  2, 0 off; only while experts miss, so a warm step encodes nothing more, and by default only
  while the part cache has room for a step's experts, see
  [1214](#deepseek-v41-flash-1214-ad-mxfp4-on-the-real-weights)): each layer also runs
  the routers of the next n
  layers on its own input (a 384 x 5120 bf16 matvec and the routing kernel each), and the
  chosen experts not in memory are listed like misses. The host reads those of the layers the
  next run of layers takes together with the misses (every read requested before any is waited
  for), so that run does not miss them, and reads those of later layers while the GPU runs
  (`OXINFER_DS41_PREDICT_WAIT=0`: predictions only read ahead). 128 cold tokens: 3260 -> 1991
  misses, 2405 -> 2082 partial passes, 15.0 -> 15.5 tok/s.

Measured on the way, the SSD: a cold run reads 24.3 GB of experts for 128 tokens (0.19 GB a
token, ~10% of the experts a step uses), during 2.8-2.9 s of expert reads, ~8.5 GB/s while
reading; 8 parallel 8 MB-block reads of the uncached engram file reach 12.3 GB/s. So the reads
are not far from the drive; what is lost is that they do not overlap the GPU: a cold step takes
~67 ms, 35-40 ms of it GPU time (twice a warm step's: 16-19 partial passes of 4 layers, and a
GPU idle between them runs slower) and 22-30 ms of reads the next layers wait for. Predicting
removes misses, but the experts a run needs are known only once the run before it has routed,
so their reads still sit between the two.

Tried and not kept:

- Verification passes grouped by expert (each chosen expert read once for all the tokens that
  chose it, as Inkling-2's experts; `mvxg_*`: a kernel listing a pass's groups, pair and sum
  kernels over (rows, group), groups of 2-4 tokens decoding each chunk once (the dots split into
  a decode and a product part) and groups of one on the one-token arithmetic, the down sums
  written per (token, slot) and summed by a small kernel; the one-token sum kernel reduced per
  slot so that both give the same bits, which a unit test held for the four expert formats).
  Slower in every case: these kernels are bound by instructions, not memory, so a shared read
  saves nothing, and a group's accumulators cost occupancy. `decode_experts_group_bench`, IQ1_S,
  experts of a pass against token by token: 11 tokens over 384 experts (54 distinct of 66) 1055
  -> 1577 us; even 16 tokens over 48 (25 distinct of 96) 1516 -> 3164 us; IQ2_XXS 1561 ->
  1703 / 1805. The per-slot reduction alone made the one-token sum kernel 13-21% slower (IQ1_S
  42.8 -> 48.4 us). Dropped whole.
- Predictions read ahead only, not waited for: misses unchanged (the reads had not finished when
  needed), 15.0 -> 14.8 tok/s; 4 layers ahead (more bytes read for fewer misses: 1220 misses,
  14.0 tok/s), chunks of 3, 6 or 8 layers (15.0-15.5): no better than the default.

The dense stages: on a quiet GPU `wq_b` (32768 x 1280 Q5_K) runs at 461 GB/s, `wo_b` (5120 x
8192) at 490, a `wo_a` group (1024 x 4096) at ~350 alone (eight run side by side); other
SIMD-group splits of the one-token kernel (1, 2, 4 a row) are within 5% or slower (`wq_b` 448 /
463 / 417 GB/s). Near the memory's speed already, so not tuned further.

Not done: a cold step whose reads overlap its GPU work (it would need the experts of a run known
a run ahead; predictions two chunks ahead were too inaccurate to try in time); fewer barriers.

Not done for V4.1: photographs (drawn pictures were run, from the command line and through
the server, [above](#image-input)); the other GGUF builds on their real
weights (unsloth's, the Coder and
AtomicChat builds: headers only); the FP8 / FP4 release. Runtime interventions use V4's hook points and were not measured on this
architecture.
