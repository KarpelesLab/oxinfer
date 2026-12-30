# Speculative decoding and prompt lookup

## Speculative decoding

`--draft models/gemma-4-E4B-it-assistant` enables Google's multi-token-prediction drafter: a
4-layer, 256-wide decoder that cross-attends to the main model's shared KV caches and predicts
from the concatenation of the last token's embedding and the previous hidden state. Each round
drafts the number of tokens, 0 (a plain step) to 6, with the most expected tokens per second
(`spec_cost::ChainPolicy`: the measured cost of a draft step and of verifying each length, the
running acceptance of each draft position; `--spec-draft-fixed` always drafts `--draft-tokens`)
and verifies them in one multi-token pass of the GPU decode plan (each token's arithmetic the
one-token step's); greedy verification makes the output identical to plain greedy decoding. Acceptance is about 40% on prose
and 55–65% on code, giving 2–4 tokens per forward. The drafter's own drafts were checked against
the transformers implementation token for token. It pays off most where the verification pass
is bandwidth-bound (bf16, Q8); at Q4 the multi-token int8 kernels are instruction-bound, so it
only helps on predictable text.

`--mtp` does the same for Qwen3.5 / Qwen3.8 with the checkpoint's own multi-token-prediction
layer (`mtp.*`, `qwen_mtp.rs`): one gated-attention decoder layer that takes the main model's
final-normed hidden state at position i and the embedding of token i+1 (each RMS-normed,
concatenated embedding first, projected by `mtp.fc`), runs at position i with its own KV cache,
and predicts token i+2 through the shared LM head; further drafts feed it its own output (the
vLLM `qwen3_5_mtp` scheme). The default is up to 3 drafts per round, each round the length (0 to
3) with the most expected tokens per second from the measured round times and the acceptance by
draft position (`--no-mtp-cost` / `mtp_cost=0`: grow after a fully accepted round, shrink after a
fully rejected one, between 1 and 3). With GPU
decoding the verification is one GPU pass (the same multi-token kernels as DSpark's, so greedy output
is plain GPU decoding's) and the draft head runs on the GPU; MTP is on by default for Qwen3.5-4B and
Qwen3.5-9B, where it measured faster on every kind of prompt (numbers and the comparison with DSpark
in [DSpark drafts for Qwen and Gemma 4](qwen.md#dspark-drafts-for-qwen-and-gemma-4); `--no-draft` turns it
off). Both
greedy and sampled decoding are supported: greedy output is identical to plain greedy (the
decode kernels give bit-identical rows for up to 7 tokens per pass, so the verification logits
equal one-token logits; checked on long outputs with and without `--think`, bf16 / Q8 / Q4,
dense and MoE), and sampled output is plain sampling's for the same seed: each position's
token is the one the sampler draws from the verification logits with the generator's next
uniform, and a draft is kept when it is that token (see
[Seeds with a drafter](#seeds-with-a-drafter)). Rejected
drafts are undone exactly: the verification forward keeps the Gated DeltaNet states from
before the pass plus each token's delta-rule inputs, and a rewind replays the rule up to the
last accepted token (the same arithmetic, so bit-identical; one state copy instead of one per
token, which is 151 MB per drafted token on Qwen3.8-27B); KV caches are truncated. On Qwen3.8-27B (M5 Max, under load from other
jobs):

| Precision | Plain | `--mtp` (code) | `--mtp` (prose) | Acceptance (code / prose) |
|---|---|---|---|---|
| `--quant q8` | 7.5 tok/s | 15.2 tok/s (3.75 tok/forward) | 10.5 tok/s (2.55 tok/forward) | 94% / 59% |
| `--quant q4` | 14.6 tok/s | 24.0 tok/s | 14.7-16.1 tok/s | 94% / 57% |

Q4 gains less because a 4-token Q4 pass costs about twice a one-token pass (SDOT-bound). (The
multi-token CPU passes have since become cheaper: see
[Multi-token passes and MoE experts on the CPU](#multi-token-passes-and-moe-experts-on-the-cpu).) On
Qwen3.5-0.8B every draft step reads the 248k-row LM head (a third of the model), so `--mtp`
gains ~20-25% on code and loses a little on prose; a trimmed draft head (`DraftHead`: a
`[V_draft, H]` matrix plus a draft-to-target id map, FastMTP style) can replace it through the
library. The MoE models (Qwen3.6-35B-A3B) work the same way, with an MoE MTP layer. A converted
checkpoint (`--save-quantized`) keeps the MTP weights; older converted copies can take them from
the original checkpoint with `--mtp-from DIR`. GGUF releases whose model files leave the MTP
layer out ship it as a sidecar (`mtp-<name>-<quant>.gguf`: ggml-org's Qwen4-35B-A3B files and
those made with its recipe, such as OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF): `--mtp` on
such a file takes the sidecar beside it (its folder, the one above, or an `MTP/` folder of
either), else, for `org/name:QUANT`, fetches the repository's: the one of the model's quant,
else the `Q8_0` one, else the first by name.

From the library: `QwenModel::load_mtp(&files)` (or `QwenMtp::load(cfg, sidecar_files, quant)`),
then `MtpDecoder::new(&model, &mtp, MtpOptions { .. })`: `prefill` the prompt, `push` the first
token, call `step` until a stop token (`examples/qwen_mtp.rs`).

FastMTP sidecars (a GGUF holding only an MTP layer, a trimmed output head and a `d2t` map, such as
HauhauCS's `...-FastMTP-32K.gguf`) load with `--mtp-from FILE` (or `org/repo:FastMTP-32K`): the
sidecar's layer, token embedding and 32k-row head replace the target's, as in HauhauCS's
llama.cpp patch (`QwenMtp::attach_sidecar` in the library). With HauhauCS's Qwen3.8-27B Q4_K_P
GGUF, greedy output with the embedded MTP layer or the FastMTP sidecar is token-for-token the
plain greedy output.

DSpark drafts also serve the large MoE models, from a draft GGUF beside the model (a model named
`org/repo:QUANT` fetches its repository's draft with it; `--no-draft` / `draft=none` leaves it):
[Mistral Large 4](mistral-large-4.md#dspark-speculative-decoding),
[DeepSeek V4](deepseek-v4.md#dspark-speculative-decoding-for-deepseek-v4) and
[DeepSeek V4.1](deepseek-v4.md#the-v41-draft) (whose draft has a Markov head and a confidence
head; on Metal its target features are read from the GPU decode pass). A streamed DeepSeek V4 /
V4.1 target that decodes on the GPU with less than half of its routed experts in the part cache
leaves a draft that was not asked for: there a verification pass costs a plain step per token
([measured on the 1214 weights](deepseek-v4.md#the-v41-draft-on-the-real-weights)); `--draft auto`
drafts anyway.

GLM-5.4 takes Inferact's DFlash-2 draft (`--draft Inferact/GLM-5.4-DFlash2`, or `--draft auto`
for its releases; never unasked), which reads the target's streams by slot, the looped layers
counted once per cycle, and GLM-5.3 a draft of the same kind; not GLM-5.3-Flash, whose KDA
layers cannot go back over a rejected draft ([GLM-5.4's draft](glm.md#the-dflash-2-draft)).

A draft that was not asked for never stops a model from loading. When the draft found beside the
model (or fetched with it) cannot be read or does not fit the model (a file cut short, another
architecture, a tensor of another name or size, a target layer the model does not have), the
load prints one line, `note: the DSpark draft FILE beside the model was not loaded (REASON);
decoding without a draft`, and the model decodes plainly; this holds for every family, in the
CLI, the engine and the server. A draft that was named (`--draft FILE`, `draft=FILE`,
`--draft auto`, `--mtp`) fails the load with the reason instead.

Which repository draft comes with `org/repo:QUANT`: the one of the model's own stem, when the
model uses it by default. That is told from names first (the repository's, the folder's and the
file's: DeepSeek V4 / V4.1, Mistral Large 4 and the models of the table of known drafts). When
the names say nothing (a fine-tune under another name), the first megabyte of the draft is read
with a range request and its GGUF metadata decides: a `dflash` / `dspark` draft with
hyper-connections (DeepSeek V4 / V4.1) or MLA layers (Mistral Large 4) is one its model uses by
default, any other is not. The answer is kept in the repository's cache folder
(`.oxinfer-drafts`, one line per draft file and size), so it costs one request per draft, not one
per load. `--draft auto` / `draft=auto` fetches the repository's draft whatever its kind and
fails if it does not fit. Nothing is fetched when the run cannot draft: `--no-draft` /
`draft=none`, `--mtp`, a draft of your own, `--print-prompt`, `--dump-logits`,
`--save-quantized`, and the CLI modes that decode in a family's own plain loop (`--tools` or
an intervention with Mistral Large 4, and with the other families when `--prompt-cache off`
keeps them out of the engine's sessions, which draft with tools too).

The device decides too, by the rule the load itself follows (`dspark::Decodes`, one function for
the fetch and for the load: `dspark::default_draft_on`, `Fetch::DefaultOn`). A draft nobody asked
for is neither used nor fetched where plain decoding is preferred (a discrete CUDA card;
`OXINFER_CUDA_PLAIN_DECODE=0` / `1` says otherwise). That preference is about decode steps
that run on the card, so it leaves out the families whose steps run on the CPU with any
backend, Mistral Large 4 and DeepSeek V4 (and ERNIE 5.5): they use and fetch their default
draft on such a card too. Which families those are is one table (`dspark::Steps`, by a model's
type), and the download reads the same one by the repository's names or, under other names,
by the draft's metadata (`.oxinfer-drafts` keeps `cpu`, `metal` or `device` with the answer),
so a draft a load uses unasked is one its download brought. DeepSeek V4.1 has whole decode
steps on Metal only, so on a CUDA card that prefers plain decoding its steps are the CPU's
and it keeps its default draft as well (`Steps::Metal`; on a DGX Spark given that rule,
8.7 to 8.9 tok/s without the draft against 10.3, 12.3 and 8.6 with it on three texts). See
[DeepSeek V4](deepseek-v4.md#on-a-dgx-spark-the-real-draft-with-ud-iq1_s) and
[Mistral Large 4](mistral-large-4.md#on-a-dgx-spark-ud-iq1_s) for what was measured, on a
DGX Spark with the setting and not on a discrete card. The Inkling-2 Mini draft (0.5 GB) only
where the model's passes run on a device that verifies a pass of several tokens
for much less than as many steps (Metal on an M4 / M5 class GPU): not with `--device cpu` or
`--gpu-decode off`, nor on Vulkan, nor on an M1 to M3 class Apple GPU or a CUDA device
(`Decodes::STEPS`, the Apple GPU by its name: on an M3 Ultra a 4-token pass of Inkling-2 Mini
costs 2.8 steps, on a DGX Spark's GB10 2.4, and the drafter measured slower than plain
decoding on both). The fetch comes before the backend starts, so it goes by the
device the platform lists first for `--device` / `device=` (the server too: a model's
`device=cpu` on a machine with a GPU fetches what the CPU run uses, also when the model is
probed or downloaded before its first load). Should that device fail to start and the run fall
back to another, the load fetches once more for where it then decodes
(`Fetch::after_start`), so a draft that run uses is there for it; a `[note: ...]` line says that
it came, or that it could not (the run then decodes without it). `--draft auto` / `draft=auto`
fetches and uses the draft on any device. (The second fetch is tested on a fake listing,
`hf::tests::drafts_on_disk`; a backend that fails to start was not provoked on a real machine.)

### Prompts with a draft

A DSpark draft reads the target's residual stream at a few layers for every position, the prompt's
included, and an MTP head runs its layer over the prompt's hidden states. On Metal the prompt still
runs on the whole-pass prefill plan: the plan copies the residual after the draft's layers into a
capture buffer on the device, read back once per 2048-token chunk (`gpu_prefill` with `cap` in
`qwen.rs` / `model_gpu.rs`); the draft's context pass over the prompt (feature projection, keys and
values of every draft layer) runs as a prefill plan of its own instead of 16 positions at a time or
on the CPU; and the MTP layer's attention over a prompt runs on the GPU (`attn_forward_draft`).
Until November 2026 a draft sent the prompt through the op-by-op path (GPU GEMMs, attention on the
CPU: 8.7 ms per token for Qwen3-8B at 4.3k tokens, most of the pass) and the draft's context pass
ran on the CPU, so default users prefilled 5-20x slower than with `--no-draft`. Prefill tok/s on a
4.3k-4.8k-token prompt (default drafts and verification; M5 Max shared with other jobs, load
averages 4-27, so +-15%):

| Model | Draft | Before | Now | `--no-draft` |
|---|---|---|---|---|
| Qwen3-4B bf16 | DSpark | 124 | 2109 | 2356 |
| Qwen3-8B Q8_0 | DSpark | 87-128 | 1915-1981 | 1980-2097 |
| Qwen3-14B Q8_0 | DSpark | 105 | 957 | 928 |
| Gemma 4 12B Q8_0 | DSpark | 327 | 1122 | 1246 |
| Qwen3.5-4B bf16 | MTP | 2141 | 3195 | 3986 |
| Qwen3.5-9B bf16 | MTP | 1203 | 1392 | 1693 |
| Qwen3.8-27B q4 | RadixArk DSpark | 143 | 690 | 617 |
| Gemma 4 31B q4 | RedHatAI DSpark | 98 | 274-416 | 366 |

The captured rows are the plan's residuals, so they differ from the op-by-op path's in rounding
only: with fixed 7-token drafts and exact verification, the drafts accepted were the same on every
pair (e.g. Qwen3-8B 41 of 146, Gemma 4 12B 45 of 120, the 27B 35 of 78) but Gemma 4 31B (31 of 116
before, 30 of 124 now). Greedy output is unchanged (identical to master's and, with exact
verification, to `--no-draft`'s). Prompt lookup needs no captures and always prefilled on the
plan.

### Inkling-2-Mini's drafter

Inkling-2-Mini ships its own 3-layer block drafter (`mtp.safetensors`, `--mtp`; unsloth's GGUF
conversion `dspark-Inkling-2-Mini-Q8_0.gguf`, `--draft`), which runs as a DSpark draft
(`src/inkling_draft.rs`, after llama.cpp's `graph_inkling2`): per-layer softmax mixes of the
target's streams at 4 depths as its context, a block of 8, and a recurrent head whose correction
goes through the target's LM head. Sessions go back up to 64 positions (the short convolutions
keep their inputs in rings by position), rounds verify at most 6 drafts (7-token passes stay on
the bit-exact decode kernels), and greedy output is plain greedy output. Its acceptance matches
llama.cpp's own implementation on the same prompts (77-78% of 3 drafts on code, 47-48% on prose,
35-38% on chat); on the CPU a verification pass costs about its token count in steps (every
token reads its own 8 experts), so the cost-aware rounds fall back to plain steps there. On the
GPU the draft pass is one Metal submission (3-4 ms for 3 slots) and a 4-token verification costs
1.6-2 steps: drafts gain 45-65% on code (Q8_0, 58 -> 80-95 tok/s), are about even on prose and
chat, and the cost-aware rounds (which also choose how many to draft) stay near plain speed where
drafting does not pay. On Metal with an M4 / M5 class GPU the drafter found beside a checkpoint
is used by default: its decoder also takes prompt lookup's drafts in the rounds it does not
draft, and probes with short blocks, so it stays within a few percent of prompt lookup alone
where drafting does not pay and gains on code and code edits. On an M1 to M3 class GPU it is
not a default (`--draft auto` uses it): on an M3 Ultra a plain step takes 11 ms and a 4-token
verification 2.8 steps, and the default rounds decoded 2-10% slower than plain steps on the
three files tried (Q8_0, AD-Q4_K, UD-IQ3_XXS). Nor on CUDA, where the drafter runs on the CPU
beside the target: on a DGX Spark (AD-Q4_K) a plain step takes 24 ms and a 4-token
verification 58, and the default rounds with prompt lookup decoded 6-12% slower than plain
steps over 128 tokens and up to 6% slower over 382-450, where prompt lookup alone was level
or up to 6% faster. Verification
passes of up to 16 tokens on Metal and on CUDA give one-token passes' logits bit for bit
(`tests/inkling_exact_metal.rs`, `tests/cuda_inkling_exact.rs`), so greedy text with the
drafter or prompt lookup is the plain greedy text there too. Numbers:
[Inkling-2 Mini](inkling.md#speculative-decoding).

### Seeds with a drafter

Sampled decoding with any drafter (prompt lookup, a DSpark draft, an MTP head; the Inkling-2
drafter is a DSpark draft) gives the tokens plain decoding gives for the same seed and prompt.
A round verifies `[next, drafts..]` in one pass and then, position by position, lets the sampler
draw the token from the target's logits exactly as plain decoding does (temperature, top-k,
top-p, min-p, the repetition penalty, a grammar's mask: one uniform of the generator per token)
and keeps a draft when it is the token drawn; the first position whose draw is another token
ends the round with that token (`lookup::accept`). The committed tokens are always the
sampler's, never the drafts', so the reply depends neither on what was drafted nor on how many
drafts a round verified, which cost-aware rounds choose from measured times. Before December
2026 the DSpark and MTP rounds used the speculative-sampling test (accept with probability
`min(1, p/q)`, else draw from `max(0, p - q)`), which keeps the distribution but takes a number
of draws that depends on the drafts: a seed gave another text than plain sampling, and with
cost-aware rounds not the same text twice.

For a draft to be accepted it has to be the token the target's draw will give. A lookup draft
is one token, accepted with the target's probability of it, as before. A draft model draws
each draft from its own distribution (the sampler's settings over the draft's logits) with the
uniform the generator will give the target's draw at that position, peeked and not taken
(`Sampler::peek_uniform`): both draws invert their distribution's CDF in the same token order,
so where the draft's distribution is the target's the draft is accepted, and they part where
the two CDFs put the uniform in different tokens. The acceptance rate of sampled rounds is
therefore not the speculative-sampling one (the overlap of the two distributions); it was not
measured on real weights here (greedy rounds are unchanged). Checked on toy and tiny random
models on the CPU, where verification logits are those of one-token steps bit for bit: with
fixed and cost-aware rounds, top-k / top-p cuts and a repetition penalty, with and without
prompt lookup in the rounds, the tokens equal those of plain decoding
(`dspark::tests::sampled_dspark_matches_plain_decoding`,
`qwen::tiny::tests::sampled_mtp_matches_plain_decoding`,
`engine::tests::drafts_keep_a_seeds_tokens`, `lookup::tests::sampled_lookup_matches_plain_decoding`).
With fast verification on a GPU the verification logits round differently from one-token
steps', and tokens drawn on the device (`OXINFER_DEVICE_SAMPLING`) from the host's: the same
distribution, not always the same tokens.

Which rounds are fast (December 17). Fast verification matters on Metal only (CUDA's
multi-token steps are its one-token steps bit for bit; the fast kernels are
`metal_fastv.metal`), and there a reply verified on it follows the lengths of its rounds in
rounding: a round without drafts is a one-token step on the one-token kernels, a round with
drafts runs on the fast matmuls, and the policies choose lengths from what the session
measured over the replies before. So the default goes by what exact verification costs each
drafter, measured on an M3 Ultra with its own kernels and with the later GPUs'
(`OXINFER_METAL_TUNE=m5`), 8 prompts of 300 greedy tokens on used sessions
([performance.md](performance.md#what-exact-verification-costs-on-metal-december-17)):

| drafter | fast, tok/s | exact | default on Metal |
|---|---:|---:|---|
| an MTP layer (Qwen3.5-4B bf16; plain 79.0 to 79.5) | 93.6 to 94.9 | 101.1 to 102.1 | exact |
| prompt lookup alone (Qwen3-8B Q4_K_M; plain 106.1 to 107.2) | 109.1 to 110.4 | 106.2 to 107.9 | exact |
| prompt lookup alone (Qwen3.5-4B bf16) | 81.3 to 82.0 | 81.5 to 82.0 | exact |
| a DSpark draft (Qwen3-8B Q4_K_M) | 115.8 to 122.4 | 99.3 to 101.9 | fast |

With an MTP layer or prompt lookup alone a reply on Metal then has the same bits whatever
rounds its session ran (8 of 8 replies of a used session those of sessions that held nothing,
with other rounds; 0 to 3 of 8 on the fast kernels), and they are plain decoding's bits: a
decoder reads its prompt and computes a reply's first logits with plain decoding's kernels
([performance.md](performance.md#short-passes-a-session-that-starts-over-and-plain-decodings-bits-under-a-drafter-december-17);
8 of 8 against plain decoding with an MTP layer, with a DSpark draft under `fast_verify=0`,
and on CUDA with both). A
DSpark draft's rounds are the exception left (14% to 17% slower exact on that machine, below
plain decoding, and 22% to 44% on an M5 Max): their replies were plain decoding's token for
token in all of these runs, and differ in rounding from one session to another (0 of 8).
`--exact-verify` / `fast_verify=0` verifies every drafter's rounds exactly, `--fast-verify` /
`fast_verify=1` none (`EngineOptions::fast_verify_all`), and lookup's drafts inside an MTP or
a DSpark decoder's rounds are verified as that decoder's.

The greedy-only loops do not sample: the Gemma 4 assistant drafter (`--draft` with an assistant
model; the CLI notes that `--temp` is ignored, the engine and the server decode a sampled or
penalized request plainly) and the library's `deepseek4::ErnieMtpDecoder`.

### Drafts beside other requests

The server runs several requests on one model at once and batches their plain decode steps
([server.md](server.md#concurrent-requests)). Rounds are not batched: a round is one request's
verification pass, and the requests in rounds take the model in turns, so together they have
the speed of one request with its draft. Where plain steps are batched, N requests in plain
steps have several times that, so a reply decoded in rounds hands over to plain steps when
another request decodes on its model, and a turn that starts beside others is plain from its
first token:

| decoder | beside other requests | how the next prompt gets the draft's context back |
|---|---|---|
| prompt lookup | plain steps | the drafter's context is set from the history |
| DSpark draft, Gemma 4 and Qwen3 (no recurrent layers) | plain steps | the cache is cut back to the reply's start and the reply read again |
| DSpark draft, Qwen3.5 / 3.6 / 3.8 | plain steps (since December 16) | a checkpoint of the reply's start (the Gated DeltaNet states), the reply read again |
| Inkling-2's drafter | plain steps | a checkpoint of the reply's start, the reply read again |
| MTP head (`mtp=1`), Qwen3.5 / 3.6 / 3.8 | plain steps | a checkpoint of the reply's start, the reply read again |
| MTP head, Qwen4 | plain steps | the same (since December 16; before, plain steps for the rest of the cache's life) |
| MTP head, Mistral 5 | plain steps, batched with the other requests' | nothing: the rounds stop where they are and the steps go on from the last token |
| DSpark draft, Mistral Large 4 and DeepSeek V4 / V4.1 | rounds, in turns | nothing to get back |
| DSpark draft on a Qwen4 session | rounds, in turns | nothing to get back |

The draft and the MTP layer read the main model's states of every position (the residual
streams entering some layers; the final hidden state), which a plain step does not keep, so
the reply's tokens run again as a prompt, in prefill passes, before the next prompt's own:
after a reply of 300 tokens the next first token came after 0.6 to 0.9 s instead of 0.2 to
0.3 s on Qwen3.8-27B (CUDA, DGX Spark). The
draft's own context is untouched by the plain steps and continues from the reply's start.
`DsparkDecoder::plain_turn_checkpointed` / `end_plain_turn`, `MtpDecoder::plain_turn`,
`Target::cut_back`; a decoder takes no prompt checkpoint over a plain reply's tokens, and no
snapshot until the next prompt has read them. Measured on a DGX Spark, Qwen3.8-27B UD-Q4_K_M
with its DSpark draft: 14 tok/s in all at 2, 4 and 8 requests before, 21, 38 and 62 after
([the table](performance.md#a-long-prompt-beside-replies-december-2026)).

**A prompt that comes beside other requests** decodes plainly too, so whatever its drafter
computes over it is for nothing: the DSpark draft's features and context pass, the MTP layer's
rows. Both paths that read it (its parts between the engine's cuts, `Lm::prefill_only`, and its
last token with the reply) now leave the drafter's work on it pending: Muse Glimmer's DFlash-2
drafter since December 27 ([muse-glimmer.md](muse-glimmer.md#the-default)), and Qwen's DSpark
drafts, Qwen's MTP head and Inkling-2's drafter since December 28
(`DsparkDecoder::prefill_plain`, `MtpDecoder::prefill_plain`). The target reads the prompt in
the passes it is read in with the drafter, on the same kernels, and its last token as a row of
the other requests' next step. Since December 28 (later) those passes keep what the drafter
reads (the DSpark draft's features; the MTP layer's input, the main model's hidden states) among
the decoder's pending ones, and the drafter's own pass over them (the draft's context pass, the
MTP layer's rows) waits for the session's next round or prompt that drafts, which runs it in the
passes the prompt was read in (the same bits as when read with the drafter) without reading the
prompt again. Only the last token, read in a batched step that keeps nothing, and the plain
reply after it run again, from a checkpoint before that token (Qwen3.5 / 3.6 / 3.8, Qwen4,
Inkling-2) or by a cut back (Gemma 4, Qwen3). So the session takes its prompt checkpoints and
writes its snapshots over such a prompt as over any, and the next turn of the conversation keeps
the whole first prompt but its last token, as alone. (From the morning of December 28 the
target alone read the prompt without them, and the next prompt that drafted went back to where
it started and read it again: a conversation's next turn kept only what came before it, and
its snapshots were not written. On the tiny Qwen4 of `tests/gpu_qwen4_reuse.rs`, CUDA, the next
turn of a conversation read beside three others kept 80 tokens of its 129-token first prompt
for 128 alone.) Past 32 MB of them (`dspark::DEFER_BYTES`) the pending ones join the drafter at
once, as when read with it. The head the conversations share keeps its features whoever reads
it. `OXINFER_DRAFT_PLAIN_PROMPTS=0` reads every prompt with the drafter, as before.
`tests/plain_prompt_reuse.rs` checks the next turns on the CPU (Qwen3.5's DSpark draft and MTP
layer with a prompt cache, Qwen4's MTP layer with a prompt cache, Inkling-2's drafter). Not changed: Mistral 5's
MTP head is fed by every pass, the batched steps included (one layer's key, value and indexer
projections a token), and GLM-5.x's by each of its passes (a whole layer a token), which their
plain replies do not use either; Mistral Large 4, DeepSeek V4 / V4.1 and Qwen4-Exp's DSpark
sessions keep their rounds beside other requests (above), and use the features.

The table below was measured with the target reading such a prompt alone, before its pending
features (above); those passes now also keep the features the draft reads (a copy from the
prefill plan), not measured again here.

On mizuki's RTX 5080 (December 28; `oxinfer serve --parallel 8 --prompt-cache none`, the model
with `lookup=0` and its drafter, `draft=none` / `mtp=0` without, or with
`OXINFER_DRAFT_PLAIN_PROMPTS=0` for before; `tools/bench/serve_conc.py --n 1,2,4,8 --max-tokens
128 --reps 2`, 8 different prompts of about 60 tokens, started together, streamed and greedy;
six rounds of the three servers in turn, the last three with the same prompts and a warm-up at 2
and 4 requests; tok/s over all the requests, the median of 12; the machine and its card shared
with other work, so a few runs are slow outliers). In the last three rounds every reply is the
same text in the three servers (30 of 30 per model, nine runs of each):

| requests at once | 1 | 2 | 4 | 8 | first token at 8 (median) |
|---|---|---|---|---|---|
| Qwen3-4B `Q8_0` GGUF, plain | 166.4 | 281.5 | 485.8 | 770.0 | 0.083 s |
| its DSpark draft (`deepseek-ai/dspark_qwen3_4b_block7`), before | 160.5 | 277.6 | 473.8 | 723.7 | 0.136 s |
| its DSpark draft, now | 157.8 | 268.4 | 485.9 | 775.6 | 0.085 s |
| Qwen3.5-4B `Q8_0` GGUF (ggml-org's), plain | 154.6 | 262.2 | 433.5 | 617.4 | 0.179 s |
| its MTP layer (`mtp=1`, the repository's `mtp-*.gguf`), before | 186.6 | 254.1 | 411.8 | 559.4 | 0.248 s |
| its MTP layer, now | 186.2 | 263.5 | 432.6 | 611.5 | 0.148 s |

So the cost of the drafter against plain decoding at 2 / 4 / 8 requests went from 3.1 / 5.0 /
9.4% to -0.5 / 0.2 / 1.0% for the MTP layer, and from 1.4 / 2.5 / 6.0% to 0.0% at 4 and -0.7%
at 8 for the DSpark draft. At 2 requests the DSpark figure is noise (4.7% in this table; 18
more runs of each, the same prompts, interleaved: 279.1 tok/s before, 284.5 now, first tokens
at 0.048 / 0.038 s): whether the first request's prompt is read beside the second depends on
which reaches the model first. One request alone is unchanged (the MTP layer 1.2 times plain
decoding; this DSpark draft is slower than plain decoding alone on this card, 158 to 161 tok/s
for 166, which is why a discrete CUDA card does not take it unasked).

**Mistral Large 4 and DeepSeek V4 / V4.1 keep their rounds.** Their plain steps are not
batched: `TextLm::forward_batch` runs the rows one after the other for Mistral Large 4 on
every device and for DeepSeek V4 / V4.1 everywhere but V4.1 on Metal, so N requests in plain
steps have the speed of one request without a draft, where N requests in rounds have the
speed of one request with it. Handing over would trade the second for the first, and the
draft is only used where the second is the larger:

| model, device | one request with the draft, tok/s | without | N requests after a hand-over would have |
|---|---|---|---|
| DeepSeek-V4-Flash UD-IQ1_S, DGX Spark (steps on the CPU with CUDA too) | 16.1 (CUDA), 14.7 (`--device cpu`) | 10.0 to 10.6 | 32 to 38% less in all |
| DeepSeek-V4.1-Flash, DGX Spark, streamed with 20% of the experts cached (CPU steps) | 4.9 and 6.2 | 3.8 to 3.9 | 20 to 39% less |
| Mistral Large 4, M5 Max, streamed (steps on the CPU) | 1.34 to 1.36 | 1.26 | 6 to 7% less |

(The single-request figures are those of [deepseek-v4.md](deepseek-v4.md) and
[mistral-large-4.md](mistral-large-4.md); several requests at once were not run on these
models for this, their weights being 200 GB and more.) Fairness does not ask for it either:
every request of such a model decodes in rounds, and rounds go in the order the requests came
(`batch::tests::rounds_take_turns`), with the replies' share beside a long prompt. V4.1 on
Metal is the one place of these families with batched rows. Streamed from storage, where it
was measured (22% of the experts cached), its draft is not used unasked (4.7 to 4.8 tok/s
against 5.5 to 6.3 plain), so its requests are plain and batched already, and the batch
gave 6% at two requests and nothing at four, the step being bound by the experts read. With
every expert in memory the draft gives 12% alone (43.4 to 43.7 against 38.8 to 38.9 tok/s)
and a hand-over would pay if two batched rows gave more than that; batched rows were not
measured in memory, so the rounds stay there too.

## Multi-token passes and MoE experts on the CPU

Speculative verification (and prompts shorter than 8 tokens) runs on the CPU's decode kernels,
whose rows are bit-identical whatever the token count, so verification logits equal one-token
logits. Two lossless changes (after the analysis of llama-modchip in
[docs/llama-modchip](llama-modchip/README.md)) made those passes cheaper:

- **Column groups for the blocks-of-32 formats.** GGUF Q8_0, Q4_0, IQ4_NL, MXFP4, Q4_1, Q5_0,
  Q5_1 and oxinfer's Q4 used to take tokens in pairs (each block unpacked once per pair, plus a
  one-token pass for an odd count). They now run the one-token kernel instantiated for up to 8
  tokens on column groups (9 = 5 + 4, 16 = 8 + 8; narrower when the row is long enough that a
  group's int8 activations would not stay in L1), with rows in 64 KB tiles. Each token's
  arithmetic is the one-token kernel's, so rows stay bit-identical. The K-quants and i-quants
  already had such kernels; oxinfer's int8 format gained nothing (its blocks need no unpacking)
  and keeps the pairs. Single thread, 4096 x 4096, ns per 256 weights per token, token pairs ->
  column groups (two interleaved runs, a loaded machine):

  | Format | 3 tokens | 4 | 5 | 8 | 15 |
  |---|---|---|---|---|---|
  | Q8_0 | 8.6 -> 6.6 | 7.2 -> 5.6 | 8.0 -> 5.0 | 7.7 -> 5.6 | 8.2 -> 6.0 |
  | Q4_0 | 7.6 -> 6.1 | 6.4 -> 5.5 | 7.1 -> 6.3 | 6.4 -> 6.0 | 7.2 -> 7.0 |
  | MXFP4 | 9.1 -> 6.8 | 7.4 -> 5.9 | 9.1 -> 5.5 | 7.8 -> 6.0 | 8.6 -> 6.0 |
  | Q5_0 | 13.7 -> 9.1 | 11.5 -> 8.1 | 12.0 -> 7.5 | 12.3 -> 6.7 | 12.8 -> 7.3 |
  | Q4 (`--quant q4`) | 7.1 -> 6.1 | 6.4 -> 5.8 | 6.3 -> 5.7 | 6.6 -> 6.1 | 6.4 -> 6.7 |

  A whole verification pass of Qwen3-8B Q8_0 (18 threads, recording forward plus LM head,
  `examples/pass_bench.rs`, best of 7 interleaved): 3 tokens 49 -> 41 ms, 4 tokens 49 -> 41 ms,
  8 tokens 83 -> 65 ms (one token: 34 ms). With its DSpark draft on the CPU the decoding gained
  12-23% on prose (40 -> 44-49 tok/s) and was within noise on code, where the cost-aware drafting
  now drafts longer blocks; greedy output identical. On other CPUs the portable GGUF kernel takes
  the same column groups (x86-64 under Rosetta, which runs the portable path: Q8_0 / Q4_K at
  8 tokens 2.2-2.3x faster per token).
- **MoE experts in one batch per stage.** Decode and verification passes of the MoE models
  (Qwen3.5 / 3.6 MoE, Gemma 4 26B-A4B, Mistral Large 4, DeepSeek V4) quantize the input once,
  build the expert -> tokens grouping once for gate, up and down, and run the gate/up matmuls of
  every chosen expert, and of the shared expert, as one parallel region, then all down matmuls as
  another (they ran one region per matmul: Qwen3.5-35B-A3B decode went from 521 to 161 regions
  per token). This applies only when every matmul would run on the CPU decode kernels anyway (no
  accelerator, LoRA or float weights), so no matmul run elsewhere ever reads the shared quantized
  input. Qwen3.5-35B-A3B Q4, passes of 1 / 2 / 4 / 7 tokens, per-expert regions -> batched (12
  threads, best of 9 interleaved): 35 -> 29, 38 -> 32, 52 -> 45, 81 -> 66 ms. End to end (CPU
  decode, 128 tokens, alternating binaries on a loaded machine) Gemma 4 26B-A4B Q4_0 went from
  55.3-55.8 to 56.2-59.8 tok/s; Qwen3.5-35B-A3B's runs (60-69 tok/s) were within the noise.

`examples/kernel_bench.rs` (formats, threads, shape, token counts) and `examples/pass_bench.rs`
(`pairs` / `auto` / `seq` / `old` modes; `PASS_COMPARE=1` asserts that all modes give bit-identical
logits) measure these. Prefill (8 tokens and more) keeps its f32 GEMM: switching it to the int8
kernels would change its results.

## Prompt lookup

`lookup.rs` drafts without a draft model: when the last tokens of the conversation (prompt and
reply so far) occurred before, the tokens that followed that occurrence are the draft, verified
like any other in one multi-token pass. Replies that quote, edit or summarize their prompt
(code edits, refactors, extraction, rewrites, repeated structure) accept long runs of such drafts;
on free prose there is rarely a match and the round is a plain one-token step.

- Matching: an index from every bigram of the context to its positions; the occurrences of the
  last two tokens (the 48 most recent) are extended backwards to their full match length, the
  longest match wins (the most recent among equals), and the draft is what followed it (up to
  `--lookup-tokens`, default 10; when the verification runs on the CPU, at most 6 unless
  `--exact-verify` raises the process-wide limit of the batch-invariant decode kernels, as DSpark
  and MTP do). Other occurrences that agree on the next token count as consensus.
- Verification-outcome memory (the one idea taken from llama-modchip's drafter, see
  `docs/llama-modchip`): a 4096-entry direct-mapped table keyed by a hash of the four tokens before
  a position remembers the draft token the model last rejected there and the token it chose
  instead; a draft token refuted in the same context, and not accepted there since, ends the draft
  (`--no-lookup-memory` turns it off).
- Cost-aware length: each draft token's chance of being accepted (when those before it were) is
  estimated per match class (match length, consensus, depth), calibrated online from the
  verification outcomes; with the measured time of verifying each number of drafts (a plain step
  for none), the round verifies the length with the most expected tokens per second, which is 0
  (a plain step) when nothing is worth it. A length not yet measured is estimated from the
  measured ones through the backend's table of verification costs by token count
  (`spec_cost::CostPrior`); a match that is not worth it is still tried now and then (as rarely
  as keeps the expected loss of such probes within 2% of the plain steps' time) so that a poor
  early estimate does not stick. In DSpark and MTP decoding every round's verification time
  feeds the same measurements. The CUDA table of a discrete card is a dense model's (1.06 to
  1.76 plain steps for 2 to 8 tokens); a model of routed experts costs more per token of a pass
  (Inkling-2 Mini UD-IQ2_XXS with its DSpark draft on an RTX 5080: 1.39 to 3.36, drafting
  losing at every fixed length), which the policy finds in the first round of each length: it
  then drafts in 14 of 370 rounds and runs at 106.5 tok/s for 110.3 plain
  ([server.md](server.md#a-fourth-round-what-the-third-left)).
- Exact like the other drafts: greedy output is the plain greedy output (bit for bit with
  `--exact-verify`, and by default on Metal for lookup's own rounds and an MTP layer's; with
  fast verification the logits may differ in rounding, as a DSpark draft's rounds do by
  default: [Seeds with a drafter](#seeds-with-a-drafter)), and sampled output is plain sampling's for the same seed
  ([Seeds with a drafter](#seeds-with-a-drafter)); a repetition penalty sees the accepted
  tokens as one-token decoding would.
- With DSpark or MTP, a long lookup match (8 tokens or more: on shorter ones the draft models
  did better) replaces the draft model's round when its expected tokens per second (calibrated
  chances over the measured verification time) beat the recent rate of that decoder's rounds (or
  of a plain step when its policy chose one).

The bigram index keeps the most recent occurrence of each pair and a
link at each token to the previous occurrence. A lookup starts directly
at the last token's link. A short rewind restores previous occurrences
and a long rewind rebuilds just the retained prefix.

These timings isolate the host drafter on the first 131,072 tokens of
`src/engine.rs`. Build includes creating and dropping the drafter. Clone
includes copying the index and calibration. Restore sets the same
context again. The final column times appending the next 1,024 tokens
one at a time, proposing a draft after each, then rewinding. Each cell
shows the previous and new median over eight alternating runs with
`rustc -O` on a shared Threadripper 9970X running Linux. Model execution
and tokenization are excluded. Every proposed draft agreed at the next
2,048 positions with each tokenizer.

| Tokenizer | Build (ms) | Clone (µs) | Restore (µs) | 1,024 drafts (µs) |
|---|---:|---:|---:|---:|
| NemoChonk Nano 95B | 5.26 → 2.21 | 2,286 → 131 | 29.1 → 7.0 | 365 → 272 |
| Muse Glimmer 1.5 30B | 9.67 → 2.97 | 2,299 → 179 | 51.9 → 7.8 | 765 → 503 |
| Qwen4-35B-A3B | 7.15 → 2.80 | 2,943 → 151 | 52.0 → 8.1 | 686 → 399 |
| Nemotron-Labs-Cascade-3-30B-A3B | 5.80 → 2.67 | 2,233 → 95 | 43.4 → 7.9 | 899 → 548 |

On by default (`--no-lookup`, engine / C API / server key `lookup=0`), for every family the
engine decodes plainly (Gemma 4 / 3, Qwen, Llama 3, Mistral Large 4, DeepSeek V4) and inside
DSpark and MTP decoding; not with the Gemma 4 assistant drafter or Core ML models. From the
library: `lookup::Lookup` (the drafter) and `lookup::LookupRounds` (a `RoundDecoder` over any
`dspark::Target`), or the `lookup` field of `DsparkDecoder` / `MtpDecoder`.

Measured on the M5 Max (Metal, GPU decoding; 300 tokens, greedy, `--no-system`, default fast
verification; tok/s means of 2 interleaved runs per prompt; the machine was shared with other
jobs, load 8-27, so single cells are noisy). Prompts: `code` (rename a function in a 60-line
Python module and print it back), `summary` (quote the sentences of a text that mention a date),
`json` (25 generated records), `prose` (a short story), `chat` (three tips). Tokens per forward
and drafts accepted in parentheses:

| model | plain | prompt lookup | (no memory) | code | summary | json | prose | chat |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B (Q8_0 GGUF) | 57.8 | **98.1** | 98.3 | 59 -> 138 (3.0, 74%) | 59 -> 160 (3.9, 74%) | 56 -> 78 (1.5, 38%) | 56.5 -> 57.0 | 58.9 -> 57.4 |
| gemma-4-12B-it (Q8_0 GGUF) | 32.8 | **58.7** | 58.5 | 32 -> 75 (3.1, 79%) | 31 -> 97 (4.2, 75%) | 33 -> 51 (1.9, 57%) | 33.4 -> 34.2 | 34.1 -> 36.5 |
| Qwen3.5-4B (bf16) | 57.3 | **108.9** | 109.9 | 57 -> 155 (3.4, 70%) | 59 -> 194 (4.5, 72%) | 57 -> 80 (1.6, 37%) | 56.6 -> 57.0 | 56.5 -> 59.1 |
| Qwen3.5-35B-A3B (q4, MoE) | 139.2 | **153.6** | 145.8 | 139 -> 169 (1.8, 92%) | 147 -> 183 (2.2, 92%) | 133 -> 137 | 134 -> 139 | 144 -> 141 |

Copying prompts gain 2-3x on the dense models; prose and chat stay at plain speed (a few drafts
per reply). On the MoE model a verified token costs its own routed experts (a 9-token pass is
4-6 plain steps), so the policy verifies only the likeliest few drafts (1.8-2.2 tokens per
forward at 92% acceptance) and the gain is 15-25% where the reply copies. The verification-outcome
memory vetoed nothing in any of these runs: with the most recent of the longest matches winning,
the target's own correction is already in the context the next time the same suffix comes up, so
a refuted continuation is rarely proposed again (llama-modchip's drafter also predicts from
n-gram statistics, which repeat). It costs a hash per draft token and stays on.

With the default draft models (a second run, load 20-27; DSpark for Qwen3-8B and Gemma 4 12B,
MTP for Qwen3.5-4B), lookup takes over only where a long match beats the draft model's recent
rounds:

| model | draft | draft + lookup (default) | code | summary | json | prose | chat |
|---|---|---|---|---|---|---|---|
| Qwen3-8B, DSpark | 116.9 | 115.8 | 129 -> 134 | 160 -> 149 | 127 -> 129 | 51.7 -> 51.6 | 117 -> 115 |
| gemma-4-12B-it, DSpark | 76.0 | **81.0** | 94 -> 99 | 106 -> 119 | 91 -> 94 | 37.9 -> 41.5 | 51 -> 53 |
| Qwen3.5-4B, MTP | 78.3 | **102.9** | 86 -> 138 | 102 -> 174 | 84.5 -> 85.8 | 49 -> 50 | 70 -> 67 |

(DSpark already accepts 80-97% of its 7-token blocks on the copying prompts, so lookup adds little
there; MTP drafts 3 tokens, and the lookup's longer runs lift it most. Without the long-match rule,
short prose matches displaced better DSpark rounds on Gemma 4 12B: prose 43.5 -> 35.7.)

Exactness: with `--exact-verify`, greedy output with lookup alone and with the default draft plus
lookup is the plain greedy output token for token on Qwen3-8B, gemma-4-12B-it, Qwen3.5-4B (Gated
DeltaNet rewinds) and Qwen3.5-35B-A3B (4 prompts x 300 tokens each); with the default fast
verification, all 130 outputs of these runs (lookup, without memory, DSpark, MTP, combined) are
the plain greedy outputs too.
