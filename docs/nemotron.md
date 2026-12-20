# Nemotron 3.5: Lightning (text) and Transcribe (speech to text)

Two checkpoints of NVIDIA's Nemotron 3.5 family run, on the same language model code
(`src/nemotron.rs`):

| | Nemotron 3.5 Lightning (`nemotron_h`) | Nemotron 3.5 Transcribe (`nemo_speechlm`) |
|---|---|---|
| checkpoints | nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16, its GGUFs (ggml-org/, bartowski/, llama.cpp `nemotron_h_moe`), and the earlier Nemotron-H / Nemotron 3 models of the same `model_type` | nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B (NeMo's export, one 67.5 GB safetensors file) |
| what it is | a chat model: 52 blocks of 2688, 31.6B parameters, about 3.5B read per token | the same language model, fine-tuned, behind a 730M-parameter audio side (`src/nemotron_asr.rs`) |
| use | `--prompt`, `--chat`, `--tools`, the server's chat endpoints | `--transcribe FILE`, the server's `/v1/audio/transcriptions` and `/v1/audio/translations`; also a text model (`--prompt`) |

```sh
./target/release/oxinfer --model ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF:Q4_0 --prompt "Why is the sky blue?"
./target/release/oxinfer --model nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B --transcribe talk.mp3
./target/release/oxinfer --model nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B --quant q8 --transcribe talk.mp3 --format json
./target/release/oxinfer --model nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B --transcribe talk.mp3 --translate
./target/release/oxinfer --model nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B --transcribe meeting.mp3 \
    --initial-prompt "Transcribe this audio with punctuation and capitalization. Put speaker tags <spk:0> <spk:1> <spk:2> <spk:3> on the transcription."
./target/release/oxinfer serve --model nemotron=nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B,quant=q8
curl -s localhost:8080/v1/audio/transcriptions -F model=nemotron -F file=@talk.mp3
```

## The language model (Nemotron-H)

As transformers' `NemotronHForCausalLM`: a stack of single-mixer blocks, `x += mixer(rms_norm(x))`,
the mixer of each block given by the config's `layers_block_type` (Lightning: 23 Mamba-2, 6
attention and 23 MoE blocks, `MEMEM*EMEMEM*E...`):

- **Mamba-2**: one projection of the 2688-wide input gives a gate (4096), the convolution input
  `x | B | C` (4096 + 8 x 128 + 8 x 128) and a time step per head (64 heads of 64). A causal
  depthwise convolution (kernel 4, with bias) and SiLU; then per head a 64 x 128 state,
  `S <- exp(dt A) S + dt x B^T` with `dt = softplus(dt + bias)` and `A = -exp(A_log)`,
  read as `S C + D x`, the 8 heads of a group sharing `B` and `C`. The read times `silu(gate)` is
  RMS-normed per group and projected out. The state is 2 MB per block whatever the context; the
  reference computes a prompt through the chunked scan (128 tokens at a time) and oxinfer token
  by token, the same recurrence.
- **Attention**: grouped-query causal attention (32 heads of 128 over 2 key-value heads) with no
  position encoding at all: the Mamba blocks carry the order.
- **MoE**: a sigmoid router with a selection bias, the top 6 of 128 experts renormalized and
  scaled by 2.5, plus one shared expert. The experts are two-layer MLPs with a squared ReLU,
  `down(relu(up x)^2)`, with no gate projection: they do not run on the shared expert code of
  the other MoE models (`moe.rs`), which is built around `act(gate) * up`.
- **MLP**: the same two-layer MLP, dense. Lightning has none; the earlier Nemotron-H models
  that do were not loaded (the tiny checkpoints have one).

**The time step is not clamped**, and this is where the references disagree. The config carries
`time_step_limit: [0, inf]`, the clamp of the Mamba-2 scan, and `time_step_min: 0.001`, the lower
end of the range `dt_bias` is initialized in. NVIDIA's training code (Megatron-LM's Mamba mixer,
and NeMo Automodel's `nemotron_v3` layers, the backend the Transcribe checkpoint was trained
with), its serving code (vLLM's, which the model card's numbers come from) and llama.cpp give the
scan `dt_limit = (0, inf)`: no clamp, and that is what oxinfer does. transformers 5.24 instead
floors `dt` at `time_step_min` whenever it runs the scan over several tokens (a prompt), and
does not in its cached one-token steps, so its uncached forward and its cached decoding are two
different functions of the same weights. The floor is not small on the real weights: at the last
prompt positions of a transcription request it moves the logits by up to 17 (mean KL 0.28 between
the two; the top token stays). oxinfer reproduces transformers exactly when asked to
(`NemotronSession::dt_min`, which the check tools set), and that is how the agreement below is
measured; the default follows NVIDIA's own stack.

Not done: the multi-token prediction head (`mtp.*`, the `mtp-*` GGUF files: an attention block
and a MoE block behind `eh_proj(enorm(embedding) | hnorm(hidden))`; transformers does not run it,
NeMo Automodel's `nemotron_v3/mtp.py` and llama.cpp do, so there is a reference), expert groups
and the MoE latent projection (no released checkpoint uses them), weight streaming (`--stream`),
and speculative decoding of any kind: verifying a draft means going back to an earlier position
when it is refuted, which the Mamba state cannot do without snapshots, so prompt-lookup rounds
are off too. CUDA runs Nemotron-H on the CPU (its plans decline the Mamba-2 ops).

### On Metal

One-token steps run as a whole on Metal (the decode plan of
[Nemotron-Labs-Image](nemotron-image.md#speed): Mamba-2, sigmoid routing and squared-ReLU
experts in one submission), and prompt passes of 2 tokens and more on its prefill plan (until
December 17 from 32 tokens, shorter ones on the host:
[the measurements](performance.md#nemotron-hs-short-passes-on-metal-and-the-other-families-december-17);
`OXINFER_PREFILL_GPU_SMALL=0` for that; chunks of
2048 tokens, `OXINFER_PREFILL_TOKENS`, with the activations on the device for the whole chunk:
matrix-unit GEMMs, the routed experts as grouped GEMMs over each expert's tokens, Mamba-2's scan
chunked as matrix products (below), the convolution's tokens in parallel). `--gpu-decode off`
keeps both on the CPU (an accelerator taking the prompt's matmuls), `OXINFER_PREFILL_GPU=0` the
prompts alone.

ggml-org's Q4_0 GGUF of Lightning on the M5 Max (greedy, the machine shared with other jobs,
`tools/bench/with-lock.sh` held):

| | oxinfer | llama.cpp de30697 (Metal) |
|---|---|---|
| decoding, 34-token prompt | 153 tok/s (before the prefill plan and the experts fix below: 93) | 104 tok/s (`llama-cli`), `llama-bench` tg128 115 |
| decoding after a 3,056-token prompt | 136 tok/s (70) | |
| prefill, warm (`pf_ab`: the plans built, best of 5) | 3,575 tok/s at 511 tokens, 3,748 at 2,047, 3,984 at 3,055 (token by token scan: 2,723 / 2,773 / 3,000) | `llama-bench` pp512 2,990, pp2048 2,378 (same session; 3,390 / 2,761 on a quieter machine) |
| prefill, one-shot CLI (3,056 tokens, plan built in the run) | 1,690-1,810 tok/s: 1.1-1.5 s of it is building the plans; with `OXINFER_GPU_EXPERT_TILES=0` 0.08 s and 4,040-4,270 tok/s; since the checkpoint's experts are given back after the build ([below](#on-metal)), 3,719 tokens in 1.15 s (base 1.28-2.4 s, tiles off 0.78 s) | |

Decoding and prompts are ahead of llama.cpp (prompts 1.2x its pp512, 1.6x its pp2048). A
one-shot run pays for the prefill plan once: almost all of it is the routed experts' tiled
copies (`tiled_experts`, 46 matrices of 342 MB at 14 to 31 ms each, the time of filling fresh
private GPU memory rather than of the copy kernel: one reading whole rows into threadgroup
memory was no faster), which make warm prompts 5 to 8% faster and stay for the process's later
prompts and its decoding. Of the 1.1 to 1.5 s, the copies' GPU time was 0.58 s (the same copy into
memory it had already filled took 2 to 3 ms a matrix instead of 8 to 20): the rest was each MoE
layer giving the checkpoint's experts back (`release_copied`, a thread per layer, ~0.45 s of
system time a layer) while the next layers wrapped and released their buffers under the same
memory-map lock (a layer's tables 22 ms before the first releases started, 64 to 88 ms after).
The pages are now given back once the plan is built (`release_copied_later`, up to an eighth of
the machine's memory held meanwhile): the plan takes ~0.6 s, the prompt's first token comes
0.15 to 0.25 s sooner on this model (more on the others, see
[the performance notes](performance.md#metal-expert-tiles-round-10-one-copy-november-2026)), at
the cost of a higher peak footprint while the build lasts (36.9 GB against 21.9). The copies'
own 0.6 s stays: what was tried to make them cheaper (below the table in the performance notes)
did not.

**The scan.** Mamba-2's recurrence `S_t = exp(dt_t a) S_{t-1} + dt_t x_t B_t^T`, `y_t = S_t C_t`
ran token after token, a SIMD-group per state row (`dec_mamba2_t`): of 266 ms of GPU time for
1,024 tokens (`OXINFER_PF_PROFILE=1`, every op in a command buffer of its own) it took 88 ms, a
third. Prefill plans now run it in chunks of 64 tokens as products of 8x8 float32 SIMD-group
matrices (Mamba-2's SSD form, `src/metal_ssd.metal`): `pf_ssd_chunk`, a threadgroup per chunk
and head, computes `C B^T` masked by the decays `exp(cs_t - cs_s) dt_s` (cs the running sum of
`dt a`) times `X` (the chunk's own term) and the chunk's part of the state; `pf_ssd_state`, a
threadgroup per head and 16 state rows, walks the chunks in order, adds `exp(cs_t) C S_prev`,
the `D` skip and the gate, and carries the state. Per 2,048-token chunk the scan went from about
200 ms to 37 ms; the routed experts' grouped GEMMs (159 ms) and the Mamba-2 input projections
(63 ms) are now the largest. Heads of 64 and states of up to 256 take it (every Nemotron-H
release); `OXINFER_PF_SSD=0` keeps the token-by-token kernel. Earlier attempts at the
recurrence (8 rows per SIMD-group with B and C loaded once, inputs loaded ahead) were 1.1 to
2.2x slower.

The squared-ReLU experts had run on the pair kernels with the up matrix in both slots, reading
it twice; they now skip the second matrix (mode 9 of `mvx_*_pair` / `mvxt_*_pair`), the same
bits for half the work. Agreement (`OXINFER_GPU_DECODE_CHECK=1`, each step against the CPU from
the same state, 100 greedy steps after the CPU's prefill): mean KL 3.4e-3 (4.1e-3 before),
the same top token at every step; the CPU rounds the activations to int8 for the quantized
blocks. The prefill plan against the CPU's logits after the 3,056-token prompt: KL 1.5e-3, the
host path (GPU matmuls) 2.2e-3, the two 3.1e-4 apart, the same top token; with the chunked scan
2.5e-3, and on three other prompts of 2,263 to 2,860 tokens 1.6e-2 / 4.4e-3 / 1.0e-2 against the
token-by-token scan's 1.8e-2 / 4.0e-3 / 1.1e-2 (the two scans 2.7e-4 to 8.8e-4 apart; the scan
alone agrees with the recurrence to 4.8e-7 relative, `mamba2_chunked_scan_matches_recurrence`); the two paths'
greedy continuations stay on the same summary of the prompt, worded differently after a few
dozen tokens.

### Checkpoints

Told apart by their tensor names:

- the release (`backbone.layers.{l}.mixer.*`, one module per expert), which `save_pretrained`
  writes too;
- NeMo's speech LM export (`llm.model.layers.{l}.mixer.*`): Mamba's `A_log`, `D` and `dt_bias`
  under `_fp32_params`, and the experts stacked with the two matrix axes swapped
  (`gate_and_up_projs` `[128, 2688, 1856]`, `down_projs`). They are transposed into owned
  matrices at load, at the precision asked for: by their sizes 59 GB in bf16 on top of the
  mapped file (the test machine's 125 GB hold it), 30 GB with `--quant q8`, 15 GB with
  `--quant q4`; 53 to 69 s on 64 cores;
- llama.cpp GGUF files (`nemotron_h`, `nemotron_h_moe`), named onto transformers' tensors
  (`nemotron::gguf_name`): a block with key-value heads is attention, one with a feed-forward
  width and a router is MoE, the others Mamba-2; `ssm_a` holds `-exp(A_log)`. The `pixtral`
  pre-tokenizer is Mistral's tekken split. An MTP block stored after the model's is skipped.

`--quant q8|q4` quantizes the matrices of a bf16 checkpoint at load as for the other families.

### Chat format

The templates are ChatML with three particulars. They always write a system turn, empty when
there is no system prompt and no tools (`<|im_start|>system\n<|im_end|>\n`). Tools are declared
in that turn as XML (`<function>`, `<name>`, `<parameters>` with one `<parameter>` per property,
the keys the template does not know as elements of their own) and called as Qwen 3.5 does,
`<tool_call><function=NAME><parameter=K>...`, the results returned as `<tool_response>` blocks.
The reply opens with `<think>`: `--think` leaves it open, without it the block is closed at once
(`<think></think>`), which is also how the templates write a past reply without reasoning.

The releases' templates differ in the details, and a checkpoint is rendered as its own template
does (`chat::NemotronChat::for_template`, told apart by a line each has alone; a checkpoint
without a template, or with another, as Lightning):

| | 3.5 Lightning, Transcribe | Nemotron 3 Nano | Nemotron-Cascade 2 | Nemotron-Labs Cascade 3 |
|---|---|---|---|---|
| the reply's opening with thinking | `<think>\n` | `<think>\n` | `<think>\n` | `<think>` |
| tool results | a `user` turn | a `user` turn | a `user` turn | a `tool` turn |
| the system prompt when none is given | none | none | "You are a helpful and harmless assistant." and a line forbidding tools | none |
| a past reply's reasoning `R` before its text `C` | `<think>\nR</think>C` | `<think>\nR\n</think>\nC` | `<think>\nR\n</think>\nC` | `<think>R</think>C`, both trimmed |
| reasoning of the replies before the last user message | dropped (`<think></think>`) | dropped | dropped | kept |

The last row is the templates' `truncate_history_thinking`, on by default in all but Cascade 3's:
`--keep-reasoning` (`ChatConfig::keep_reasoning`, a request's `truncate_history_thinking: false`
or `drop_thinking: false`) keeps the reasoning for the first three, `--drop-reasoning`
(`ChatConfig::drop_reasoning`, `truncate_history_thinking: true`) drops it for Cascade 3. A
dropped reply that called tools keeps its text (Cascade 3's and Nano's trimmed, Lightning's as
it is).

Every conversation is rendered whole, as the template renders it (not turn by turn: the
reasoning of a past reply and what is dropped depend on what follows). `tools/ref_nemotron_chat.py`
renders 42 conversations (system prompts, thinking on and off, tools with every kind of
parameter, calls with and without text and reasoning, several calls and results, kept and
dropped reasoning, a reply to continue) through each of the four templates with Jinja;
`tests/data/nemotron_chat.json` holds the 168 texts, which
`engine_chat::nemotron_tests::nemotron_conversations_match_the_templates` reproduces, and
`server::openai::tests::nemotron_cascade3_requests_render_as_the_template` through the bodies of
`/v1/chat/completions` (42) and `/v1/messages` (40: Anthropic's format has no place for a
reply's reasoning without a text or call after it).

A reply is split as the release's parser splits it (Cascade 3's
`scripts/nano_v3_reasoning_parser.py`, vLLM's DeepSeek-R1 parser with one change): with
thinking, the text up to `</think>` is the reasoning and the rest the answer, neither trimmed,
and a reply that never closes the block is all reasoning; without thinking, everything is the
answer. Tool calls are the `<tool_call><function=NAME><parameter=K>` blocks above (the model
card names vLLM's `qwen3_coder` parser for them).

What differs from the release, on purpose:

- Thinking is off unless asked for (`--think`, `think=on` in a server's model spec, a request's
  `enable_thinking` or `reasoning_effort`), as for every family here; the templates' own default
  is on.
- Cascade 3's template can also return tool results in a `user` turn (`render_tool_as_user`,
  off by default); that switch is not offered.
- Cascade 2's `reasoning_budget` (a line appended to the system prompt) is not written.
- Without thinking, a `</think>` the model writes anyway is left out of the answer; the
  release's parser would call what precedes it reasoning.
- A tool given with an empty description is declared without a `<description>` element, as a
  tool given without one (the templates would write an empty element for the former).
- The model card's sampling (temperature 1.0, top-p 0.95) is not applied by itself: the
  defaults are oxinfer's, as for every model.

[Runtime interventions](interventions.md#runtime-interventions-neuron-edits-steering-abliteration-sae-features):
the residual stream after the embeddings and after each block (there is no point inside a
block); neurons are the input of `down_proj` of a dense MLP, of the shared expert and of the
routed experts. Checked without a reference only.

## Speech to text (Nemotron 3.5 Transcribe)

A speech LM: the audio becomes soft tokens that take the place of `<|audio|>` tokens in the
prompt of the language model, which then writes the transcript. The audio side follows
transformers' `Nemotron3_5TranscribeForConditionalGeneration`, a port of NeMo's
`AudioPerceptionModule` with its `ParallelExpertEncoder`:

- **Features**: pre-emphasis 0.97, a centered STFT (512 points, a 25 ms Hann window every 10 ms),
  128 Slaney mel bins of the power spectrum, `ln(x + 2^-24)`. The window and the filter bank are
  the checkpoint's own bf16 tensors. `samples / 160` frames are valid; nothing is normalized
  here.
- **Speech recognition encoder** (600M): the features normalized per mel bin over the recording,
  eight frames stacked per position (80 ms, 12.5 positions per second) and projected to 1280; 32
  pre-norm transformer layers with LayerNorm on the queries and keys of each head, rotary
  positions on half of each head, and GELU MLPs. A recording longer than 500 positions (40 s) is
  encoded in chunks of 500 that see 50 positions of context on each side.
- **Speaker encoder** (Nemotron 3 Diarization, a streaming Sortformer, 99M): the raw features
  through 31 layers of 512 of the same kind, a projection to 192, a sub-pixel convolution back to
  one frame per 10 ms and a two-layer head give the activity of up to eight speakers in order of
  arrival. Chunks after the first also attend to positions kept from the earlier ones: a FIFO of
  the latest 40, and the arrival-order speaker cache of 188 the FIFO overflows into, compressed
  to its best-scored positions per speaker (log-odds of the speaker with the others silent,
  boosted for the strongest, a silence slot per speaker).
- Each position's speaker activities (mean probability over its eight frames, above 0.5) go
  through a LayerNorm and select fixed sinusoidal speaker embeddings, added to the LayerNorm'd
  encoder output; a linear projection to 2688 gives one soft token per position.

The prompt is NeMo's training prompt through the chat template: an empty system turn, the
instruction, a space and the audio tokens in the user turn, and a reply that opens with a closed
`<think></think>`. The default instruction is the model card's verbatim transcription prompt
(`Audio transcription. Language: as spoken. Wording: verbatim, including fillers and repetitions.
Formatting: punctuation and capitalization. Output: transcript only.`). Decoding is greedy up to
`<|im_end|>`, at most twice the audio tokens plus 64 tokens, and the model card's loop guardrail
is applied to the text (a character repeated more than 20 times, or a block repeated 20 times,
becomes one copy).

The same commands as [Whisper](whisper.md#speech-to-text-whisper), with these differences:

| | |
|---|---|
| `--transcribe FILE` | the whole recording is one prompt and one segment (the model card allows up to an hour; nothing longer than 97.6 s was tried); several files are transcribed one after the other |
| `--initial-prompt TEXT` (the server's `prompt`) | replaces the instruction: any prompt of the model card (omit fillers, context terms, speaker tags `<spk:N>`, a translation into another language, a question about the audio) |
| `--translate` (`/v1/audio/translations`) | `Please translate the given speech to English.` |
| `--language` | not used: the model transcribes the language as spoken and does not report one |
| `--timestamps`, `--format srt\|vtt`, `verbose_json` | one segment or cue from 0 to the end of the recording |
| `--word-timestamps` | refused: the word timestamp head is not read (below) |
| `--beam`, `--best-of`, `--fallback`, `--prefix`, `--condition-on-prev` | Whisper's; refused or without effect |
| `--temp T` | samples at that temperature instead of greedy decoding |
| `--quant q8\|q4` | the language model's matrices; the encoders stay bf16 |

Through the library, `whisper::Transcriber` loads either family (`info().family`), and
`Transcriber::speech_lm()` gives the `nemotron_asr::SpeechLm` for requests beyond transcription
(a system prompt, reasoning, a token callback).

Not done:

- **Word timestamps and diarization output.** The checkpoint has a CTC head for them
  (`ctc_timestamp.*`: a transposed convolution, two transformer layers and a classifier over a
  23,862-piece SentencePiece vocabulary, on the speech encoder's states), which transformers
  force-aligns the transcript on (`align_word_timestamps`, with the speaker activities). Neither
  the head nor the alignment is implemented, so there are no word or segment times, and the
  speaker activities are used inside the model only.
- **MTP speculative decoding** (the checkpoint's `llm.mtp.*`, a repeated layer trained for two
  predict depths) and the DFlash2 draft; see the language model's list above.
- **Batching**: several recordings are transcribed one after the other.
- **Audio in a chat** (`--audio` with `--prompt`, the server's chat endpoint with audio parts).
- The FP8 and NVFP4 variants of the checkpoint were not looked at.

## Agreement

transformers 5.24 (the commit that adds `nemotron3_5_transcribe`), float32 on the CPU, eager
attention.

### Tiny random checkpoints

`tools/nemotron_tiny.py` (the language model: 11 blocks of every type, Mamba-2 over several scan
chunks with heads below the time step floor, grouped-query attention, MoE and a dense MLP)
compared by `examples/nemotron_check.rs`; weights rounded to bf16 so that oxinfer's bf16 matmuls
are exact.

`nemotron_check` runs the three combinations: transformers' floor in every pass (its uncached
forward), the floor in the prompt only (its cached decoding), and no floor (oxinfer's default).

| check, with transformers' floor | prefill: max logit diff / mean KL | 16 greedy decode steps: cached, uncached |
|---|---|---|
| the release's layout, 150 tokens | 2.6e-6 / 1.0e-13 (150/150 top-1) | 2.6e-6, 1.8e-6 (16/16) |
| 150 tokens in passes of 7, of 1 | 3.1e-6, 3.1e-6 | 2.7e-6, 1.8e-6 |
| the module's own layout (stacked experts) | 2.6e-6 | 2.6e-6, 1.8e-6 |
| NeMo's layout (experts transposed at load) | 2.6e-6 | 2.2e-6, 2.2e-6 |
| as a GGUF (`tools/nemotron_gguf.py`) | 2.4e-6 | 2.6e-6, 1.9e-6 |
| the release's tokenizer and chat template, 33 tokens (`--tokenizer DIR --chat FILE`) | 3.3e-6 / 1.1e-13 (33/33) | 3.4e-6, 3.8e-6 (16/16) |

The greedy tokens are the reference's at every step. Without the floor the same checkpoint is
1.05 away from transformers over the prompt (145/150 top-1) and 0.38 over the decode steps: its
`dt_bias` is drawn so that some heads sit below the floor, which is what makes the rows above a
test of it.

The command line end to end on the last checkpoint: the prompt text is the template's, its 33
token ids are the reference tokenizer's, and the 16 greedy tokens are the reference's (this
prompt is too short for the floor to change a token).

llama.cpp (master, CPU) reads the tiny GGUF (without the dense MLP block, which its
`nemotron_h_moe` does not have), which makes `tools/nemotron_gguf.py`'s layout the published
one. Over the prompt's last position and 16 greedy steps its logits are within 2.7e-2 of
oxinfer's unclamped ones (mean KL 4.7e-6, 17/17 top-1) and within 8.9e-2 of transformers' (mean
KL 4.7e-5): it does not floor the time step either. The remaining 2.7e-2 was not traced.

`tools/nemotron_asr_tiny.py` (the whole speech model: the real feature extractor, both encoders
with two layers each and chunks of 20 positions, so that 9.3 s of synthetic audio take 6 chunks
with context, fill the FIFO and compress the speaker cache; the projection; a 7-block language
model), compared by `examples/nemotron_asr_check.rs`:

| | max difference (largest value) |
|---|---|
| log-mel features, 936 frames | 5.3e-4 (16.6); mean 1.7e-6 |
| speech encoder states | 5.3e-5 (4.4) |
| speaker logits | 2.3e-4 (114) |
| soft tokens | 6.8e-5 (9.0) |
| logits over the 134 prompt positions (117 audio), with transformers' floor | 2.1e-5, mean KL 5.1e-12, 134/134 top-1 |
| 12 greedy steps after it (cached, no floor) | 6.0e-6, 12/12 |
| the same without any floor (the default) | 5.4e-3 and 1.4e-2, 134/134 and 12/12 |

### The real weights

nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B (67.5 GB) against transformers on the CPU
(`tools/ref_nemotron_asr.py`: the audio tower in float32, the language model in bf16, activations
included, so its logits are bf16 numbers: steps of 0.5 at the size of the top logits), compared
by `examples/nemotron_asr_check.rs` with oxinfer's weights in bf16 and its arithmetic in float32.
Two recordings of the model card: `en-Alice_woman.wav` (9.3 s, one speaker, 116 audio tokens,
one encoder chunk, the default prompt) and `diarization_example.mp3` (97.6 s, seven speakers
active, 1220 audio tokens, three encoder chunks, the speaker cache filled and compressed, the
model card's speaker-tag prompt).

| | 9.3 s | 97.6 s |
|---|---|---|
| log-mel features: max difference (largest value 16.6) | 2.9e-4, mean 1.4e-6 | 2.3e-4, mean 1.0e-6 |
| speech encoder states (largest value 19) | 1.9e-5 | 4.0e-4 |
| speaker logits (largest value 39) | 5.0e-5 | 2.3e-4 |
| soft tokens (largest value 3.7) | 2.3e-6 | 1.7e-4 |
| with transformers' floor: logits of the last 4 prompt positions, mean KL | 8.2e-3 (4/4 top-1) | 2.5e-4 (4/4) |
| the reference's greedy tokens fed one by one: mean KL, same next token | 9.8e-7, 34/34 | 9.3e-3, 510/518 |
| without the floor (the default): prompt positions, mean KL | 0.28 (4/4) | 2.9e-2 (4/4) |
| the reference's tokens fed one by one: mean KL, same next token | 4.1e-5, 34/34 | 3.8e-2, 502/518 |

The audio side is the reference's to float32 rounding. The language model follows transformers
when given its floor: the 8 of 518 next tokens that differ on the long recording are all places
where the reference's two best logits are within 2.0 of each other (three of them exact bf16
ties). Without the floor 16 differ, with margins up to 3.5: the floor is a real difference
between transformers and NVIDIA's stack, not noise.

Transcripts, decoding freely on the CPU:

- The 9.3 s recording gives the reference's text exactly, in bf16, `--quant q8` and `--quant
  q4`, on the command line and through the server (json, text, verbose_json, srt):
  "So just to clarify, we've had nineteen to twenty year olds on our podcast so far, and if you
  don't mind me asking, how old are you?" With `prompt=Please translate the given speech to
  French.` the server answers "Juste pour préciser, nous avons déjà eu des jeunes de dix-neuf à
  vingt ans sur notre podcast. ..."; `/v1/audio/translations` gives the English text again.
- The 97.6 s recording (bf16, the default, so without transformers' floor) gives a
  speaker-tagged transcript of 513 tokens against the reference's 518. It differs from
  transformers' in capitalisation ("Nematron Three", "Voice"), in the spelling of two names
  nobody could know ("QTie" for "QT Py", "Raspie" for "Raspbi"), in one word ("knows" for
  "names") and in the passages where several voices talk over each other, which the two
  transcribe differently: 344 words against 350, 90% of them the same in sequence. This
  transcript was not compared with NeMo or vLLM, which could not be run here (they need a GPU
  that holds the model), so which of the two is closer to NVIDIA's own output is not
  established.

Speed on 64 x86 cores (CPU; the language model is not run on the 16 GB GPU): the checkpoint loads
in 53 to 69 s (the experts are transposed, and quantized with `--quant`); the 9.3 s recording
takes about 0.4 s in the encoders and 4.3 s (q8) or 2.8 s (q4) in the language model, 1.6 to 3
times real time; the 97.6 s one 6.6 s and 78 s in bf16 (1280 prompt tokens, then 513 tokens at about 8
per second), 1.2 times real time.

The Transcribe checkpoint also answers as a plain chat model (`--prompt "What is the capital of
France? One word."` gives "Paris"), on the same code as Lightning.

ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF Q4_0 (18.9 GB; Q4_0 experts, Q8_0 for the
other matrices, float32 norms and routers) against llama.cpp (master, CPU) on a 27-token chat
prompt, with `tools/llama_logits_dump.cpp` feeding llama.cpp's own greedy tokens to both:

| | max logit diff | mean KL | same top-1 |
|---|---|---|---|
| the prompt's last position | 0.41 | 2.1e-4 | 1/1 |
| 32 greedy steps | 1.24 | 1.9e-3 | 31/32 |

Both answer "The sky appears blue because sunlight ..." and continue with different, equivalent
wordings from the step that differs on. On the command line the same file answers in two
sentences about Rayleigh scattering, reasons with `--think` (91 = 7 x 13, not prime), and with
`--tools` calls the calculator (`17 * 23 + 5` -> 396) and states the result: 15 tokens per second
on 64 x86 cores, where llama.cpp decodes 17. The loader reports 2.73 GB read per decoded token.
The bf16 safetensors release of Lightning (65.8 GB) was not downloaded: its tensor layout is the
one `save_pretrained` writes, which the tiny checkpoints cover, and the same architecture runs
from the Transcribe checkpoint's weights.
