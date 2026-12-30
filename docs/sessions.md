# Session snapshots and the prompt cache

A session (the KV caches, the Gated DeltaNet and Mamba-2 recurrent and convolution states, Inkling-2's
convolution rings and sliding-window caches, DeepSeek V4's windows, compressed keys and
compressors' rows, GLM's latent caches per layer slot, indexer keys and pools, positions and
vision spans, the DSpark draft's context cache and pending features, the MTP layer's cache and
pending rows, and the tokens) can
be written to a file and read back bit for bit (`snapshot.rs`):

```sh
oxinfer --model Qwen/Qwen3-8B-GGUF:Q8_0 -p "$(cat long_prompt.txt)" --save-session s.oxsnap
oxinfer --model Qwen/Qwen3-8B-GGUF:Q8_0 --load-session s.oxsnap -p "And then?"   # continues it
oxinfer --model Qwen/Qwen3-8B-GGUF:Q8_0 -p "$(cat long_prompt.txt)"          # automatic cache
oxinfer --model Qwen/Qwen3-8B-GGUF:Q8_0 --prompt-cache none -p "..."          # no disk cache
```

**Disk caching is on by default** for supported native chat engines, CLI chat and raw
generation, `serve` and `web`. Snapshots contain prompt and reply tokens and model state.
Use `--prompt-cache none`, `prompt_cache=none` in engine or server options, or
`EngineOptions::prompt_cache = None` in Rust to prevent new disk cache reads and writes.
Existing files remain until cleared or evicted. Explicit `--save-session` and
`--load-session` commands use only the named file unless you also request a cache when saving.

The default (`auto`) uses `~/.cache/oxinfer/prompt-cache` or the `prompt-cache` directory
beside `OXINFER_CACHE`. Set `OXINFER_PROMPT_CACHE` to override that path. Use a dedicated
directory because oxinfer makes it private. If the default is unavailable, inference
continues without disk caching. An invalid custom directory passed explicitly fails at load.
By default, snapshots start at 64 tokens (`prompt_cache_min_tokens`). For models that can
trim a snapshot to a shorter prefix, the default cache also requires that many additional
tokens over the prefix already in memory. This avoids reading a large snapshot just for
the opening tokens of a chat template. The newest snapshot is retained even if it alone
exceeds the size budget.

In Rust, use `Engine::chat`, `Engine::complete_cached` or `Engine::complete_ids_cached`
for a fresh request with prefix reuse. The last two take raw text and exact token IDs,
respectively. Use `Engine::complete` or `Engine::complete_ids` to append to a session.

### Keeping a session in memory

Call `Engine::save_session_bytes()` to keep a conversation at a branch
point. Each compatible engine can resume it independently. Cloning the
returned `Arc<[u8]>` keeps one copy of the snapshot bytes.

```rust
let checkpoint = engine.save_session_bytes()?;
let restored = other_engine.load_session_bytes(checkpoint.clone())?;
engine.load_session_bytes(checkpoint)?;
```

The same calls accept the bytes of a session file. A snapshot saved in
memory can also be written as an `.oxsnap` file. It omits the optional
index for reading only a prefix. The model and options must match, and
the snapshot contains the conversation. Set `prompt_cache=none` when
you want all session data to stay in memory.

C and Swift callers can keep an immutable `OxiSnapshot` after the engine
has been freed. `oxi_engine_restore` returns the token count or −1 on error.

```c
OxiSnapshot *saved = oxi_engine_snapshot(engine);
if (saved != NULL) {
    int64_t restored = oxi_engine_restore(other_engine, saved);
    if (restored < 0) fprintf(stderr, "%s\n", oxi_last_error());
    oxi_snapshot_free(saved);
}
```

`oxi_snapshot_data(saved, &length)` borrows the serialized bytes. Use
them before freeing the snapshot. `oxi_snapshot_from_bytes(data, length)`
makes an independent copy. The restore call validates the copy. After a
successful restore you can free the handle before generating a reply.

Allow room for the model state even after a short exchange. On Cascade 3
Q4 the 23 Mamba blocks alone hold 46 MiB of FP32 state matrices.
A C client on CPU saved a 36-token conversation in 48.0 MiB. After the
client freed the original engine, a second engine gave the same reply
as the uninterrupted conversation, both from the saved handle and from
an independent copy of its bytes.

### Resuming a pending tool call

For templates that render the whole conversation, explicit file and
memory snapshots of text chats include the messages the engine holds.
They can contain the original text, reasoning, typed tool arguments,
tool results and the conversation date. Protect the bytes as you would
the chat itself. Automatic prompt-cache and shared prefix entries keep
their existing token and model state without this additional transcript.

If the last reply requested a tool, save the session before leaving the
process. On a compatible engine with the same chat settings and tools,
restore it and supply the result. For example, after the model requests
a calculation of `17 * 23 + 5`, the application can do the following.

```rust
engine.save_session(path)?;
other_engine.load_session(path)?;
other_engine.config_mut().tool_choice = oxinfer::engine::ToolChoice::Auto;
let result = oxinfer::tools::ToolResult::new("calculate", "396");
let reply = other_engine.send_tool_results(&[result], &mut |_| oxinfer::engine::Flow::Continue)?;
```

The template can change the whitespace or reasoning of earlier replies
when rendering the next turn. This can require a new prompt pass even
when the saved state was restored in full. Older snapshots, raw
completions and chats with attachments have no saved transcript. Use
`Engine::chat` with the full messages and original attachments when a
template needs that history. Snapshots never reload external media paths.

To append a new turn to the saved tokens exactly as they stand, use
`Engine::load_session_context(path)` or
`Engine::load_session_context_bytes(bytes)`. These calls leave the
transcript out of the restored session. The CLI uses this mode for
`--load-session`, so a new invocation keeps the original system prompt
and any reasoning already in the context.

### Reusing prompts across requests

A **prompt cache** (`--prompt-cache DIR|auto`, engine / C API / per-model server key
`prompt_cache`, server-wide `prompt_cache=`) is a directory of such snapshots keyed by model
fingerprint (checkpoint, precision, format, device, speculative decoding and its options) and
token prefix, with a size cap (`prompt_cache_gb`, default 20; least recently used first).
`Engine::chat` restores the snapshot that saves the most of the prompt. Models without
recurrent state (including Mistral Large 4, Ripple, Ergo and LongCat) can restore any
common prefix by cutting the caches back. For Qwen3.5 / 3.6 / 3.8 / 4, Nemotron-H,
Kimi, Raon, Mistral 5, Inkling-2, DeepSeek V4 / V4.1 and GLM-5.3-Flash the prompt
must start with the full saved prefix. These models
keep recurrent states, convolutions or compressor rows that cannot roll back arbitrarily. For the models
without recurrent state it stores each conversation after its reply (left pending so the reply is
not delayed: the server writes it on another thread once the response is sent; the next request,
an explicit `Engine::flush_prompt_cache` or the engine's drop also write it), which replaces the
snapshots of its own prefixes. For the recurrent models it stores the prefix every conversation
with the same system prompt and tools shares (the first turn rendered with an empty message,
tokenized, compared with the prompt) and the prompt but its last token (a request sent again, a
reply regenerated, the next turn), the first time each is computed (the prompt is then fed in two
or three parts); not the conversation after the reply, which a next prompt only starts with when
its client sends the reply back as the model wrote it, thinking included (most do not), and which
cost a whole snapshot each turn (9.4 GB at 136k tokens for Inkling-2-Mini with f32 caches). A
prefix found stored already is marked as used, so that the shared one outlives the
conversations' larger snapshots in the least-recently-used order. The cap holds for the
directory. Before evicting, a store reads the directory again so snapshots written by other
engines or processes count too. A pooled session starts with a copy of the existing index
and checks the directory's modification time before looking up a prefix. Rescans reuse
token lists from unchanged snapshots. When a group of requests also shares
a prompt in memory, the engine checks its usable length before reading a
disk snapshot. Equal coverage favors memory. In memory, `Engine::chat` now also keeps the common prefix with the previous
conversation for these models (it used to start over unless the new conversation extended the
old one).

When a recurrent state is due both on disk and in memory for waiting
requests, the engine serializes it once. It measures the section sizes
before allocating the shared buffer, so the prompt sharing budget covers
the entire snapshot including its footer.

For short CPU sessions on x86-64 Linux, the following are median times to
serialize into a shared buffer over ten alternating trials. The previous
path wrote to a growing vector and copied it into shared storage. Every
byte matched. The times exclude inference, disk writes and restores.

| Session | Snapshot | Previous | Direct |
|---|---:|---:|---:|
| Nemotron-Labs Cascade 3 Q4, 14 tokens | 50.1 MB | 61.3 ms | 26.5 ms |
| Qwen4 35B A3B GSQ IQ2_S, 12 tokens | 66.8 MB | 79.4 ms | 29.2 ms |

**Interventions.** With [runtime interventions](interventions.md) active, `Engine::chat`
evaluates the entire prompt each time. It bypasses both in-memory prefix reuse and the disk
cache so that calibration, edits at specific positions and feature inspection see the complete
prompt. Changing the hooks flushes any pending unedited snapshot first. `Engine::send` can
continue an edited conversation after the hooks change. That history stays in memory and
cannot be saved. Remove the interventions before loading a snapshot, or remove them and call
`Engine::reset` to start a new conversation that can be saved again.

**Compatibility after 0.0.38.** The engine now uses a new model fingerprint. Recreate
explicit session files from the original prompts. The prompt cache skips snapshots made by
older engines and fills again as requests arrive. The old files count toward the directory
cap until evicted. On models that can rewind to any token, a cache hit on part of a longer
snapshot allocates only the retained KV rows. New snapshots include an
optional checksum index in the footer, with entries every 256 KiB of each
large cache section. The reader verifies the retained prefix through the
next boundary and seeks past the unused rows. Corruption confined to skipped
rows is detected on a full restore. Explicit `Engine::load_session` calls
always verify the entire snapshot. Older files still work and are checked
in full with a bounded scratch buffer. Models with recurrent state still
restore complete snapshots.

On Qwen3-4B-Instruct-2507 Q3_K_M, the following are median restore
times in milliseconds for ten reads of the same 4,097-token snapshot,
before and after adding the index. Each request changed the token
immediately after the retained prefix. The restored token count and the
next generated token agreed on every read. These runs used eight x86-64
CPU threads on a shared Linux host. The extra footer took 31–100 kB.
The benefit comes from skipping a long unused suffix. For a nearly
complete restore the difference was small and went both ways.

| Retained tokens | F32, old → indexed | F16, old → indexed | Q8, old → indexed |
|---:|---:|---:|---:|
| 128 | 412 → 26 | 124 → 9 | 85 → 8 |
| 512 | 408 → 98 | 133 → 34 | 99 → 26 |
| 2,048 | 565 → 418 | 184 → 142 | 130 → 87 |
| 4,096 | 840 → 901 | 266 → 276 | 183 → 176 |

`Engine::clear_prompt_cache` removes entries for the current fingerprint
only.

The fingerprint includes the model path, format, device, precision, cache format, draft and
numerical options, checkpoint configuration and weights. It also covers the weights of
automatic drafts and MTP sidecars, and the [loaded LoRA factors](lora.md). Changing the
prompt cache location, mapping a file instead of copying it or touching a file's timestamp
does not change its identity.

**KV cache precision.** A snapshot's footer says what its attention caches hold (`kv`: `f16`,
`f32`, `q8` or `mixed`; each cache's sections say it too, `name.k` / `name.v`, `name.kh` /
`name.vh` or `name.kq` / `name.vq`, `SnapReader::kv_precision`). The `kv_cache` option is in the fingerprint, but the
default it stands for is not: GPU sessions keep half host caches beside half device copies
since December 22 ([Half host caches](performance.md#half-host-caches-beside-half-device-copies-december-22)),
so a prompt-cache entry an older build wrote has f32 caches under the key a half session now
looks up. Such an entry is reused: its rows are rounded on load as the devices round them
(`model::round_half`), the rows the device's half copy held and read either way, so what the
device computes from it is what it computed from the f32 rows. (Rows the host computed over f32
caches, the host layers of a split or a short pass, are the host's f32 results rounded, not
what a pass over half caches gives: within the half caches' effect, KL about 2e-4.) The other
way is refused: half rows into a session of f32 caches (a session made on the host, `kv_cache`
left to a default that differs) would be widened, not the rows that session computes; the
restore fails (`its KV caches are f16, not this session's precision`), the prompt cache drops
the entry and the prompt is read again (`engine::tests::snapshot_kv_precision_recorded_f32_rounded_half_refused`).
q8 caches (`kv_cache=q8`, `gpu_kv=q8`, [8-bit KV caches](performance.md#8-bit-kv-caches-december-23))
take f32 rows quantized as the device quantizes them, and refuse half rows (rounding rounded rows
again is not what a q8 session computes); q8 rows are refused by f32 and half caches
(`engine::tests::snapshot_kv_q8_recorded_quantized_mismatches_refused`).

To keep startup fast for streamed models, the engine hashes all bytes of each checkpoint
shard up to 8 MiB. For larger shards it hashes the length and 17 evenly spaced 4 KiB samples
including both ends and the middle. An edit outside those samples can go undetected. Use
a distinct path for a new model or draft revision, especially for small edits to large
files. The fingerprint checks cache compatibility and does not verify file integrity.

**Attachments.** Placeholder tokens are the same for every image, so a cache (or a snapshot)
whose tokens match a prompt's may hold other pictures there. Each soft token is identified by a
hash of its attachment's embeddings and its row in them (`snapshot::MediaMarks`,
`mm::soft_token_marks`), kept beside the cache's tokens and in the snapshots' footers (`media`);
`Engine::chat` reuses the cache, a checkpoint or a snapshot only as far as the soft tokens in it
are the prompt's, and feeds the rest with the prompt's own (the parts fed before a checkpoint
too). Qwen models, whose images take M-RoPE position tables of their own in the session, still
start over when the reused part holds any. Before, any soft token in the reused part made the
request start over: an agent whose tool results show pictures (opencode attaches them as a user
message after the tool's) had its whole conversation from the first picture on prefilled again
at every request. On the user's session (Inkling-2-Mini, Metal, `--prompt-cache`), from the
first of six pictures at position 31586, each request reused only the 9967-token system prefix
and prefilled the other ~28k tokens again (60-80 s a request).

Measured with unsloth's Inkling-2-Mini UD-IQ3_XXS (mmproj BF16 beside it) on Metal through the
server, `--prompt-cache`: an agent's conversation (a 900-token system prompt and tools; each turn
a tool call, a ~8.4k-token tool result and, every other turn, a 320x240 picture of 48 soft
tokens), prompt tokens fed per request:

| turn (prompt tokens) | 2 (17826) | 3 (26261) | 4 (34758) | 5 (43193) | 6 (51690) | 7 (60125) |
|---|---|---|---|---|---|---|
| before (reused: the 9328 tokens before the first picture) | 8496 | 16933 | 25430 | 33865 | 42362 | 50797 |
| after (reused: the previous prompt) | 8496 | 8434 | 8496 | 8434 | 8496 | 8434 |
| after, a new server process (from the prompt cache) | 1 | 1 | 1 | 1 | 1 | 1 |

(The GPU was shared with another server prefilling 30k-token prompts, so times are not
compared; before, the last request took 269 s.) The towers' embeddings are computed again at each
request (0.1-0.2 s an image here), as the identities are those of the embeddings.
Tests: `engine::tests::inkling_chat_reuses_the_cache_past_images` (a tiny random Inkling-2 with
a vision tower, `inkling::tiny::write_tiny_vision`: reuse in memory and from the disk, the replies
those of a fresh engine, another picture in place of one not reused),
`tests/server.rs` `inkling_agent_conversation_with_images_reuses_the_cache` (an opencode-like
16k-token conversation with pictures, then a restart), `snapshot::tests::media_marks_agree`,
`cache_media_and_shared_directory`.

**Inkling-2 in memory: prompt checkpoints.** A chat client sends each turn the conversation with
the last reply as returned; the template renders past replies without their thinking, so the
tokens differ from the cache's right after the previous prompt. Models without recurrent state
cut their caches back there; Qwen3.5's recurrent states and Inkling-2's convolutions and
sliding windows cannot (Inkling-2 goes back 64 positions at most), and the whole conversation
was prefilled again each turn (`cached_tokens` 0 on a 7222-token conversation, 10 s a turn).
For Inkling-2, `Engine::chat` keeps checkpoints of the shared prefix (as above) and of each
prompt but its last token (the convolutions' last inputs and the sliding windows' last 1024
positions; the full-attention caches keep everything anyway), with or without a prompt cache,
and the next conversation goes back to the latest one within its common prefix with the cache:
a next turn reuses the whole previous prompt, a regenerated reply all of its prompt but the
last token. `prompt_checkpoints` (engine / C API / per-model server key; default 2, 0 off:
none is kept, the prompt is still fed in the same parts, so the reply does not change)
caps them (each about 650 MB for Inkling-2-Mini with f32 caches, 180 MB with q8; see
[inkling.md](inkling.md)). Qwen3.5 / 3.6 / 3.8 take them too (below).

**What is kept is what a fresh session computes (`prompt_reuse`).** Since December 17 a
session's cache, a checkpoint and a snapshot of the prompt cache are kept only up to a place
the new prompt is cut at too, and that they were read to in the prompt's own passes: after the
head the conversations share, after each earlier turn's prompt less its last token, before
the last token (`generate::prompt_cuts_at`), and every prefill chunk between two of those
(`generate::pass_ends`; a raw prompt, which no message cuts, every chunk from its start). A
snapshot's footer has the ends of its passes, `passes` (one written before December 17 has
none and is not kept), and every end up to the place kept must be the prompt's own: a
snapshot stored with another `prefill_chunk`, or under a `decode_chunk` cap, is not kept past
where the two chunkings part. The footer's `pass_keys` name the renderings behind the ends
(a hash of the chat settings, the system prompt and the messages up to a turn), so a next
turn knows where its earlier turns cut it without rendering each of them again. A pass's kernels follow from its
length and a reply's tokens are computed by the decoding kernels, so the longest shared
prefix, which Gemma, Qwen3 and Llama sessions kept until then, held entries a session reading
the prompt from its start does not compute, and a reply depended on what its session had
served ([server.md](server.md#concurrent-requests),
[the measurements](performance.md#what-a-prompt-keeps-of-its-session-december-17)). A next
turn therefore reads its last reply again. `prompt_reuse=any` (engine / C API / per-model
server key) keeps the longest prefix as before. `prompt_cut_min=N` (the same three, and
`--prompt-cut-min`; 0 by default) makes a cut only where the prompt has N tokens or more
before it, a prefill chunk at most: a system prompt shorter than N is read with the first
message in one pass and a prompt shorter than N whole, without the step for its last token,
which halves the first prompt after a system prompt no session holds on a GPU (Qwen4-35B-A3B
on a DGX Spark: 141 to 145 ms for 217 to 237). Nothing of what is not cut is kept: another
question after the same short system prompt, the same prompt sent again and the turn after
a short conversation read it again (82 to 104 ms -> 125 to 141, 27 -> 143 and 126 -> 186 on
that model; 1 to 3, 8 to 22 and 7 ms more on Llama-3.2-1B and Qwen3.5-0.8B), which is why it
is off by default: it is for a server whose requests each bring a short system prompt of
their own. The replies do not depend on what a session held under any N
([the measurements](performance.md#a-minimum-before-a-prompts-first-cut-december-17)). Mistral, LongCat, Ripple and Amazon Ergo
sessions go back to any position and follow the rule; Kimi's and Raon's (recurrent states that
go back only inside their last pass) and Nemotron's (Mamba states that do not go back) follow
it through checkpoints, as Qwen3.5's do: a copy of the recurrent or Mamba states at the
head's end and at each prompt's last cut (`prompt_checkpoints`; Kimi K3 about 430 MB each,
6.3 MB for each of its 69 KDA layers; Raon-1 Nano about 19 MB, 1.05 MB for each of its 18 RDA layers; Nemotron-H Lightning
about 48 MB, 2.1 MB for each of its 23 Mamba blocks), which they kept nothing of another prompt without.
Of the released models of these families, Raon-1 Nano (KRAFTON/Raon-1-nano, bf16) was run on
December 17 on an M3 Ultra, on Metal and with `device=cpu`: `examples/prefix_check` with a
prompt of 900 tokens and 64 greedy tokens after it, for a session that held nothing, the
whole prompt, or its first 1, 8, 31, 32, 33, 450, 867, 898 or 899 tokens: 64 of 64 tokens and
64 of 64 logits rows bit-equal to the fresh session's in all 12 cases on both, the first
step's largest difference 0 (on the CPU the sessions that held 867 and 898 tokens went back
to the checkpoint at 512 and read 388 tokens, 0.80 s for 1.78 s; on Metal, whose prompt is
one pass, they read it whole, 1.0 s; the one that held 899 read one token on both, 21 ms).
A second turn after a first reply (`examples/chat_turns --turns 2`, 639 prompt tokens of
which 605 cached) gave the reply of a session that reads the two turns as one prompt
(`--turns second`), on Metal and on the CPU, the same reply on both. A checkpoint measured
20.2 MB (`OXINFER_DEBUG`), for the 19 MB computed. Kimi K3, Nemotron-H Lightning and a
Mistral release were not in that machine's cache and were not run.

**`Engine::send`** follows the rule too. On the formats that render a conversation whole
(DeepSeek V4 / V4.1) the conversation is rendered and read as a prompt. On the others the
turn is appended to the session's tokens, and the cache is kept up to where the previous
prompt was cut, before its last token: that token, the last reply as the model wrote it
(thinking included) and the new turn are read as a prompt, so a second and a third reply have
the bits of an engine that held nothing and reads the same tokens (test
`engine::tests::sessions_that_go_on_match_the_conversation_alone`, on eight tiny models; for
the formats that send a reply back as written, Qwen's, Llama's and Mistral's, those are the
bits `Engine::chat` gives for the messages). A session that cannot go back to that cut puts
the turn after the whole cache, as `prompt_reuse=any` does: with `prompt_checkpoints=0` on a
session that goes back only to checkpoints, after `Engine::complete` or a snapshot without
its passes, when the part to read again holds an attachment's soft tokens, and with
interventions active.

**A chunk end before the last cut.** A session that goes back only to checkpoints had none
inside a long last part: a raw completion sent again with more text went back to nothing,
and a long last message edited near its end to the cut before it. With `prompt_reuse=exact`
it now takes one more checkpoint, where the last pass before a prompt's last cut ends, when
the tokens after the cut before are read in several passes; a prompt that grows goes back to
it and reads less than a chunk again. A session then holds `prompt_checkpoints` + 1 (3 by
default: the lowest, the chunk end and the last cut), each of the size above, and only while
its last prompt had such a pass end (`a_raw_prompt_that_grows_keeps_its_chunks` counts them).

**DeepSeek V4 / V4.1: the same checkpoints.** Every layer keeps a sliding window of raw keys and
the compressors keep the rows of the windows still pooling, both trimmed as the session goes on
(64 positions of slack, so speculative rounds can roll back); the compressed keys and the engram
ids only grow. A checkpoint (`DeepSeek4Session::checkpoint`, `reachable`, `cut_to`) holds, per
layer, the window's raw keys and the compressors' pending rows as they were at its position (the
compressed keys are cut back to their count then): about 22 MB for V4.1-Flash, so the default
two cost little. `Engine::chat` takes them as for Inkling-2 (`prompt_checkpoints`, default 2, 0
off), and a next turn whose past reply lost its thinking goes back to the previous prompt but its
last token (the generation prompt's `<think>`: a turn before the last user message is rendered
closed, `<｜Assistant｜></think>reply`, so the prompts part there; with tools declared the turn
keeps `<think>` and its reasoning, and a client that sends the reasoning back extends the cache
through the reply). Snapshots (`--save-session`, `--prompt-cache`) hold the host's session, which stays
authoritative on Metal too (V4.1's GPU decode appends each pass's keys to it); the device's
copies of the caches are rebuilt from it at the first pass after a restore or a cut back
(`deepseek41_gpu.rs`).

**With a draft.** Inkling-2 with its MTP head or DSpark drafter and DeepSeek V4 / V4.1 with their DSpark
drafts keep checkpoints and snapshots too (they used to refuse them: the draft keeps its own
state). The draft's state is its context cache (per position and draft layer, keys computed from
that position's target features alone), the features of positions not yet in it, and for
Inkling-2's drafter its head's context rows. A checkpoint (`DsparkDecoder::checkpoint`, beside the
target's, dropped with it) holds what cutting the draft's session back cannot bring back: the
waiting features, Inkling-2's head rows (it keeps the last 512 positions; the head reads the row
before the anchor) and, for a draft whose every layer has a window, its cache's rows from the
window and 256 positions before the checkpoint (Inkling-2-Mini's drafter has a full-attention
layer and V4's draft keeps every position, so their caches are only cut back). That is a few MB
(Inkling-2-Mini's head rows: 512 of 2304 floats, 4.7 MB). `DsparkDecoder::cut_to` goes back to the
target's checkpoint and puts the draft's state back: the decoder then drafts exactly as one that
ran the same tokens (the same draft logits bit for bit, so the same acceptance) and its greedy
output is that of plain decoding. Snapshots hold the draft's cache, waiting features and head
rows beside the target's session; the drafter's device copy of its cache (Inkling-2 on Metal) is
uploaded again from the host's at its next pass. Re-running the draft from the tokens is not an
option (its context comes from the target's features at every position: a whole prefill).

Measured on Inkling-2-Mini (`thinkingmachines/Inkling-2-Mini` with its MTP head, `mtp=on`, M5 Max,
Metal decode with the drafter on the GPU, other jobs on the machine at load 3) with
`examples/chat_turns.rs`: a 2936-token first turn in thinking mode (160 reply tokens), then a
2956-token second turn whose past reply is sent back as text. "Before" is `prompt_checkpoints=0`,
what a draft got until now (it refused checkpoints and snapshots):

| turn 2 | cached | prefill | wall (160 tokens) | drafts accepted (fixed lengths) |
|---|---|---|---|---|
| before (the conversation starts over) | 0 | 5.2-5.8 s | 9.9 s | 98 of 422 |
| after (in memory, back to the previous prompt but its last token) | 2935 | 0.18-0.23 s | 4.1 s | 98 of 422 |
| a new process, `--prompt-cache` (read in 0.09 s) | 2955 | 0.14 s | 4.7 s | |

The replies are the same tokens in all three (and those of plain decoding without the head); with
fixed draft lengths (`draft_fixed=on`) the second turn drafts and accepts exactly as many tokens
as before (with the cost-aware policy the counts follow its timings: 9 of 39 before, 9 of 13
after). The prompt cache held 2.7 GB (f32 caches: four snapshots of 0.71-0.73 GB). The
first turn takes its checkpoints as without a draft (its prompt fed in three parts: 4.7-5.7 s
against 3.5-5.4 s in one, within the machine's noise). No DeepSeek V4 DSpark draft was at hand;
V4's and V4.1's are covered by the tiny models' tests.

**Qwen3.5 / 3.6 / 3.8: the same checkpoints.** The Gated DeltaNet layers' recurrent and
convolution states cannot be cut back at all (a speculative round rewinds within its own pass
only), so before, any mismatch started the conversation over. A checkpoint
(`QwenSession::checkpoint`, `reachable`, `cut_to`) holds every recurrent layer's two states as
they were at its position; the attention layers' KV caches keep every position and are cut
back. Qwen3.5-4B: 50 MB each (24 layers of 32 heads of 128 x 128), Qwen3.8-27B about 150 MB.
On Metal the states live in the session's own page-aligned buffers, which the decode plans (one
token, verification passes, the device-chained greedy decode with its two alternating copies)
read and update in place and leave up to date after every call; a checkpoint copies them from
there, a cut back copies them back into the same buffers (and tells the plans they changed,
`gpu_states_kept`), and the KV caches' device copies sync from the cut back length at the next
pass. With MTP (`MtpDecoder::checkpoint`) a checkpoint also holds the MTP layer's cache length
(cut back) and pending rows. Dense, MoE and the VL checkpoints (prompts with images in the
reused part start over, as for the other models), on the CPU, on Metal and on CUDA. Qwen4
(Qwen4-35B-A3B and the other models on the `qwen4exp` graph) takes them too since December
17: a checkpoint also holds the n-gram block's convolution state, and the n-gram contexts and
the indexer's keys, which keep every position, are cut back with the KV caches (66 MB each
for Qwen4-35B-A3B, in one allocation that goes back to the system when the checkpoint
goes; a prompt's two cost it under 10 ms on a DGX Spark; `engine` `a_reply_does_not_depend_on_what_its_session_held` on the tiny
Qwen4, plain, with its MTP layer and with a loop adapter, `tests/gpu_qwen4_reuse.rs` on CUDA
and on Metal; [the measurements](performance.md#what-a-prompt-keeps-of-its-session-december-17)).
With a DSpark draft too, as above (`DsparkDecoder::checkpoint` over the
session's own; `engine` `drafts_reuse_the_previous_prompt`'s "Qwen3.5 DSpark" case, on a tiny
random draft from `qwen::tiny::write_draft`). `Engine::chat` takes them as for Inkling-2
(`prompt_checkpoints`, default 2, 0 off). Tests on a tiny random Qwen3.5
(`src/qwen35_tiny.rs`, dense or MoE, with or without MTP): `qwen::tiny` tests
`checkpoint_cut_back_matches_fresh`, `mtp_checkpoint_cut_back_matches_fresh` (the CPU, bit for
bit against a fresh session's same passes), `tests/gpu_chain.rs`
`qwen35_checkpoints_on_the_device` (Metal: one-token steps, a chain and MTP verification
passes after the cut back, bit for bit), `engine` `qwen35_chat_reuses_the_previous_prompt`
(turn 2, a regenerated reply, an edited message) and `tests/server.rs`
`qwen35_chat_reuses_the_cache_after_thinking`.

Measured with `examples/chat_turns.rs` (M5 Max, Metal, warm page cache, load 1-5; best and
worst of two interleaved runs): a first turn of about 3000 tokens in thinking mode (128 reply
tokens, all thinking, so the reply sent back is empty and its tokens differ from the cache's),
then a second turn 20 tokens longer:

| turn 2 | cached | prefill | wall (128 tokens) |
|---|---|---|---|
| Qwen3.8-27B (oxinfer q4), before (master, or `prompt_checkpoints=0`) | 0 | 7.9-8.6 s | 15.7-17.3 s |
| Qwen3.8-27B, after (back to the previous prompt but its last token) | 3046 | 0.56-0.62 s | 8.4-8.9 s |
| Qwen3.5-4B (bf16), before | 0 | 0.68 s | 2.17 s |
| Qwen3.5-4B, after | 3008 | 0.17 s | 1.64 s |

The first turn costs the same within the noise (its prompt is fed in three passes: the system
prefix, the rest but its last token, the last token). The replies are the same tokens before and
after on both models.

Measured on DeepSeek-V4.1-Flash-1017 (ISTA-DASLab GSQ-RCO IQ1_M, M5 Max, Metal decode, warm page
cache, other jobs on the machine at load 4-10) with `examples/chat_turns.rs`: a 2131-token
first turn in thinking mode (160 reply tokens, all thinking, so the reply sent back is empty and
its tokens differ from the cache's), then a 2142-token second turn:

| turn 2 | cached | prefill | wall (160 tokens) |
|---|---|---|---|
| before (`prompt_checkpoints=0`: the cache cannot go back that far, the conversation starts over) | 0 | 17.0 s | 22.1 s |
| after (in memory, back to the previous prompt but its last token) | 2130 | 0.70 s | 5.9 s |
| a new process, `--prompt-cache` (a 36 MB snapshot read in 0.01 s) | 2141 | 0.71 s | 4.6 s |

The checkpoints there took 3.2 MB (the 34-token system prefix) and 21-22 MB (2130 and 2141
tokens); the prompt cache held four snapshots of 35-40 MB. The reply restored in a new process is
the in-memory second turn's token for token (the restored session is the original bit for bit);
against the prompt computed in one pass, the greedy replies part at a near tie after a few
tokens, as any prompt fed in other passes does: the restored prompt's last token runs as a
decode step (on the GPU, at KL 3e-5 from the CPU's), and the tokens agree for 3 of 160 decoding on
Metal (both paths pick the same token at each step: KL 1e-4 at the tie) and 60 of 160 on the CPU
(`stream_gpu=off`).

The directory is created private (0700; an existing one is set to 0700, which fails unless it is
yours, so `/tmp` or `/dev/shm` themselves are refused; a directory of your own on a tmpfs gives
memory-speed restores on Linux), files are written 0600 under a temporary name and renamed into
place, symbolic links are not followed, every section length is checked against the model before
anything is allocated, and a checksum is checked before the state is used. A snapshot of another
model or other options is refused; a corrupted one is removed from the cache and the prompt is
computed.

`Engine::clear_prompt_cache` (C: `oxi_engine_clear_prompt_cache`) removes the engine's own
snapshots (its fingerprint's; other models' stay) and drops the conversation waiting to be
stored. The server's status page lists the snapshots per directory and model and clears them
(`POST /api/web/prompt-cache/clear`, `Api::clear_prompt_cache`; see
[the server](server.md#status-cancelling-and-the-caches)).

Families: Gemma 4 / 3, Qwen3, Qwen3.5 / 3.6 / 3.8 (dense, MoE, Qwen2.5-VL),
[Qwen4 and Qwen4-Exp](qwen4.md#session-snapshots), Llama 3, with DSpark
or MTP drafts and the Gemma 4 assistant drafter, [Nemotron-H](nemotron.md#session-snapshots), Inkling-2 (Small and Mini, with or without the
MTP / DSpark drafter; on
the CPU and on Metal, whose session buffers are read in place, the KV caches in their own f32 /
f16 / q8 format: `src/inkling.rs`, `tests` `snapshot_round_trip_*`; not on CUDA yet), DeepSeek
V4 / V4.1 and ERNIE 5.5 (V4 and V4.1 with or without their DSpark draft; CPU and Metal decode:
`src/deepseek4.rs` tests
`checkpoint_cut_back_matches_fresh`, `snapshot_round_trip`, `deepseek41_gpu.rs`
`gpu_checkpoint_cut_back_matches_fresh`, `gpu_snapshot_round_trip`, `tests/server.rs`
`deepseek_chat_reuses_the_cache_after_thinking`, on tiny random models from
`src/deepseek4_tiny.rs`; with drafts: `inkling.rs` and `deepseek4.rs`
`draft_checkpoint_cut_back_matches_fresh`, `engine.rs` `drafts_reuse_the_previous_prompt`,
`drafts_prompt_cache_restores`, on the tiny drafts of `inkling_tiny.rs` `write_tiny_mtp` and
`deepseek4_tiny.rs` `write_draft`), Mistral 5 (the attention caches, the recurrent blocks'
states, the session's checkpoints and, with `--mtp`, the head's state: `src/mistral5.rs`
tests `mtp_head`, `checkpoint_cut_back_matches_fresh`; on the released Nano a 3687-token
prompt is a 117 MB snapshot restored in 13 ms), GLM-5.3, GLM-5.3-Flash and GLM-5.4 (since
December 24: the latent cache of each layer slot, GLM-5.4's 106 with its looped layers once per
cycle, the indexers' keys and incomplete pools, GLM-5.3-Flash's KDA states, the MTP layer's
state and a DFlash-2 draft's; CPU; not a split model: `src/glm5_snap.rs` tests
`snapshot_round_trip`, `flash_restored_session_takes_checkpoints`, `engine.rs`
`glm_prompt_cache_and_sessions_restore`, `drafts_prompt_cache_restores`; see
[glm.md](glm.md#sessions-and-the-prompt-cache)). Core ML models lack snapshot support.

Mistral Large 4 stores each latent cache once, including where layers share it,
and each indexer's keys. Its DSpark draft can be saved alongside the target.
Ripple and Ergo keep even the rows outside the current sliding window. LongCat
keeps its n-gram history including boundary markers and the index keys of each
attention that owns an indexer. Kimi and Raon restore the recurrent and convolution
states and the latent caches at the saved position. They start a new recording window
there. The tests in `engine.rs` compare generated tokens and log probabilities after
restoring a saved reply, a shared system prompt and a previous turn on tiny models.

Checks (M5 Max, Metal; the machine was shared with other jobs at load 30-95, which slowed the
prefills): `examples/session_check.rs` prefills a ~3000-token prompt, writes the session, reads it
into a fresh session and decodes 32 greedy steps from the original, the restored and a recomputed
session: the restored logits are the original's bit for bit at every step (GPU decoding, whose
device copies of the caches are rebuilt from the restored ones), for Qwen3-8B (2780 tokens, 820 MB
snapshot, written in 0.35 s, read in 0.22 s against a 23 s prefill), Qwen3.5-4B (2909 tokens,
243 MB, 0.06 / 0.07 s against 11.6 s; recurrent states and the attention layers' KV) and
gemma-4-12B-it (3057 tokens, 2.1 GB, 0.53 / 0.31 s against 11.2 s). Through the engine,
`--save-session` then `--load-session` with a second message gives the same reply as one process
holding the conversation (Qwen3-8B with its DSpark draft, Qwen3.5-4B with MTP, gemma-4-12B-it with
DSpark, `--exact-verify`), and `tests/server.rs` (`prompt_cache_across_restarts`) restarts a server
and gets the same reply from a restored prompt. With `--prompt-cache` and the same ~3000-token
prompt twice:

| model | first request: prefill | second request: restore | snapshot |
|---|---|---|---|
| Qwen3.5-4B (bf16, MTP) | 2909 tokens in 9.2 s | 2908 tokens in 0.08 s | 267 MB |
| Qwen3-8B (Q8_0 GGUF, plain) | 2780 tokens in 87 s (load 40) | 2779 tokens in 0.50 s | 824 MB |
| gemma-4-12B-it (Q8_0 GGUF, plain) | 3057 tokens in 60 s (load 37) | 3056 tokens in 0.57-1.9 s | 2.1 GB |

and the same reply both times; a different question after the same document restores the common
prefix on the models without recurrent state (2771 of 2786 tokens for Qwen3-8B). The first decode
step after a restore copies the caches to the GPU, as the first step after a prefill does.
Snapshots hold f32 caches: about 0.3 MB per token for Qwen3-8B, 0.09 MB for Qwen3.5-4B (a quarter
of its layers have a KV cache), 0.7 MB for Gemma 4 12B, whose sliding-window layers keep every
position.

## Sliding-window layers keep every position (design note, December 22)

The Gemma engine (`model.rs`: Gemma 3, Gemma 4, CellGemma, Muse Glimmer) keeps
every position in the caches of its sliding-window layers, though their attention reads the last
`sliding_window` of them only. Inkling-2 (rings of window + 64 rows, prompt checkpoints, see
[inkling.md](inkling.md)) and DeepSeek V4 (above) do not. What the positions beyond the window
hold, f32 keys and values (the host's caches; a CUDA or Metal session holds a device copy of the
same rows beside them, as half rows by default, `gpu_kv=f16`: half these bytes, see
[Half KV copies on CUDA](performance.md#half-kv-copies-on-cuda-december-22)), from the models'
`config.json`:

| model | layers with a cache: sliding (bytes per position) + full | window | at 32,768 positions: all / beyond the window | at the context limit |
|---|---|---|---|---|
| Gemma 3 1B | 22 (2 KiB) + 4 | 512 | 1.74 / 1.45 GB (83%) | 32k: the same |
| Gemma 3 4B | 29 (8 KiB) + 5 | 1024 | 9.1 / 7.5 GB (83%) | 128k: 36.5 / 30.9 GB |
| Gemma 3 12B | 40 (16 KiB) + 8 | 1024 | 25.8 / 20.8 GB (81%) | 128k: 103 / 85 GB |
| Gemma 3 27B | 52 (16 KiB) + 10 | 1024 | 33.3 / 27.0 GB (81%) | 128k: 133 / 111 GB |
| Gemma 4 E2B | 12 (2 KiB) + 3 (20 more share them) | 512 | 1.21 / 0.79 GB (66%) | 128k: 4.8 / 3.2 GB |
| Gemma 4 E4B | 20 (4 KiB) + 4 (18 more share them) | 512 | 3.8 / 2.6 GB (70%) | 128k: 15.0 / 10.7 GB |
| Gemma 4 12B | 40 (16 KiB) + 8 | 1024 | 22.6 / 20.8 GB (92%) | 256k: 180 / 171 GB |
| Gemma 4 26B-A4B | 25 (16 KiB) + 5 | 1024 | 14.8 / 13.0 GB (88%) | 256k: 118 / 107 GB |
| Gemma 4 31B | 50 (32 KiB) + 10 | 1024 | 59 / 52 GB (88%) | 256k: 472 / 428 GB |
| Muse Glimmer 1.5 | 39 (2 KiB) + 13 | 2048 | 3.5 / 2.45 GB (70%) | 128k: 14.0 / 10.3 GB |

(Full layers with keys reused as values counted with both. A ring of window + 1024 rows per
sliding layer, as Inkling-2's checkpoints take, would hold 38 MB for E2B to 3.4 GB for 31B
whatever the context.) The snapshots of the prompt cache hold the same rows: 0.7 MB per token
for Gemma 4 12B, 32 KB of it the full layers'.

**Not done: what depends on a sliding cache that holds every position.** Rings in place of
those caches would change, beside `LayerCache`:

- **The attention code reads positions by index**: the CPU's `attention_ext`,
  `attention_prefill`, `attention_rows` (batched rows of several sessions), the KV-sharing layers
  of E2B / E4B, the Gemma 4 assistant drafter (`drafter.rs`, cross-attention to the target's
  sliding caches), the CUDA and Metal decode, verification, chain and prompt plans (their
  device copies sync from the host by position, `kept` / `synced`, and their kernels index
  `pos - window..pos`), and the image soft tokens of `vision_bidirectional` models, which on
  sliding layers see their whole image ahead of them.
- **Going back.** `Lm::truncatable` is true for Gemma: the engine cuts a session back to any
  earlier position. The prompt cache and `Engine::chat` cut it to the common prefix of the next
  conversation (an edited earlier message, a regenerated reply: anywhere), and snapshots are
  restored at a prefix of their tokens. With rings a session goes back only as far as its spare
  rows (Inkling-2: 64), and further only to a checkpoint taken while the prompt was read (the
  shared prefix, each prompt but its last token), which keeps its window of every sliding layer
  (Gemma 4 26B-A4B: 0.4 GB a checkpoint at 1024 rows; 31B 1.6 GB). A conversation whose common
  prefix ends between checkpoints would be read again from the last checkpoint before it:
  the replies stay the same, more of the prompt is read.
- **Speculative decoding** (DSpark drafts, the assistant drafter, prompt lookup) rejects up to
  a draft block (a few to 16 tokens) and cuts the session back: spare rows of 64 cover it.
- **Snapshots** would write the window (constant size) and the full layers' rows (per token),
  and a restore at a prefix earlier than the window's start would need a checkpoint in the
  snapshot: the prompt cache's prefix matching changes with it.
- **Bit identity**: the attention reads the same rows in the same order from a ring (the window
  never wraps inside one query's range if the ring holds window + spare rows and the chunk is no
  longer than the spare rows, or the prompt's chunks are split at the ring's size), so outputs
  can stay bit for bit; Inkling-2 shows the pattern (`cut_to` gives a session that ran the same
  passes, CPU, Metal and CUDA).

That is the attention functions of three backends, the prompt cache's prefix semantics and the
chat engine's go-back rule, not a change of the cache alone: left for a decision.

**Done: the device copies as rings** (the smaller step, every behavior kept). The host caches
keep every position; the CUDA and Metal copies of a sliding layer's cache hold its window and
1,024 positions more (more when a plan's step is longer: 2,048 for a prompt chunk of a model with
routed experts on CUDA), the full layers' copies every position as before
(`Graph::kv_window`, `gpu::decode::kv_rings`; `OXINFER_KV_RING=0` turns them off, `=N` takes
N spare positions). The window's positions before any step are on the device whatever the step
reads, so outputs are the same bits (`tests/gpu_gemma_ring.rs`: a long session cut back past
what the rings hold, and within it, then verification and greedy steps, against a new session
and against copies of every position, CUDA and Metal):

- **CUDA**: position `p` at row `p % ring`; the kernels that write and read the caches
  (`dqk_rope*`, `dattn*`, `dfattn*`, `dfattn2_*`, and their half rows' `h` variants; the batched
  rows and the greedy chains run them) take the ring in their parameters. A ring holds
  `min(ring, positions)` rows, so a short session takes no more than before.
- **Metal**: rows `p % ring` and `p % ring + ring` both hold position `p` once the ring wraps
  (2 x ring rows), so the window before any step is consecutive rows and the kernels (the
  tiled prefill attention, `pfm_*`'s half rows included) read it unchanged: a step's positions
  are given to them less a multiple of the ring (`MetalPlan::kv_shift`), and the RoPE kernels
  write each key and value twice. Before it wraps, a row per position.
- **Going back** (the prompt cache's common prefix, an edited message, a rejected draft, a
  snapshot restored): a cut back within the spare positions finds the window on the device; one
  past them copies the window's rows from the host at the next step (`sync_kv`), as positions the
  host computed are.

Gemma 4 E4B (window 512: 20 of its 24 caches) at a 38,730-token prompt on an RTX 5080: the
copies hold 1,560 MB instead of 5,021 (docs/performance.md, "Sliding-window rings on the
device").

## Measuring the default disk cache

Use a local model and run the benchmark from the repository root. Adjust the binary path
and device for your build. Set `TMPDIR` to a directory on the disk you want to measure.

```sh
tools/bench/with-lock.sh python3 tools/bench/prompt_cache.py \
    --oxinfer target/ci/oxinfer --device metal --model /path/to/Qwen3-8B-Q4_K_M.gguf
```

After one untimed warm-up, each repetition runs three separate CLI processes. One disables
disk caching, one uses an empty temporary cache and one reuses it. The script checks the
prompt length, the restored token count and the four greedy output IDs. It reports wall
time including startup, model loading, generation and any snapshot write. The temporary
cache is removed after each repetition. For throughput comparisons,
[`bench.py`](../tools/bench/bench.py) disables disk caching so each run processes the full prompt.

Median wall time over three repetitions with the `ci` profile, eight CPU threads and the
first 3,600 characters of `tools/bench/corpus.txt` as a raw prompt follows.

| Model and device | Disabled | Empty cache | Warm restart | Tokens restored | Snapshot |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B Q4_K_M, M3 Ultra Metal | 1.359 s | 1.402 s | 0.689 s | 1,060 / 1,061 | 313.8 MB |
| Qwen3.5-0.8B, Threadripper 9970X CPU | 2.482 s | 2.590 s | 1.213 s | 1,071 / 1,072 | 46.5 MB |
| Qwen3.5-0.8B, RTX 5080 CUDA | 1.284 s | 1.517 s | 1.265 s | 1,071 / 1,072 | 46.5 MB |

All three modes produced the same output IDs on each device. The first write added latency.
Warm restarts took about half as long on the CPU and Metal examples. The CUDA difference
was smaller than the variation between runs on this shared host.

## The default system prompt

The default system prompt (the command line without `--system`, `SystemPrompt::Default` in the
library, a NULL `system` in the C API, `system=default` in a server model spec) says that the model
runs locally with oxinfer, without internet access, and ends with the local date, weekday and
time zone: "The current local date is 2027-01-15 Friday (UTC+09:00, JST)." It does not have the
time of day: the text is the same for every conversation started that day, so a conversation's
next turn finds its cache, and a new conversation the prefix (and the stored snapshots) of the
earlier ones. The time of day is what the built-in `get_current_datetime` tool returns (`--tools`,
`oxinfer::tools::builtin_specs`).

Two chat templates write the date themselves, in every conversation and under any system
prompt: Llama 3.2's (`Today Date: 20 Dec 2026`) and Muse Glimmer's (`Current date: 2026-12-20.`).
(Llama 3.1's and 3.3's templates write a fixed `26 Jul 2024`, and so does oxinfer:
[tool-calling.md](tool-calling.md#llama-3).) Theirs and the default system prompt's are one clock, `oxinfer::clock::prompt_time`: the wall
clock, or `OXINFER_PROMPT_TIME` (seconds since the Unix epoch, read once when the process
starts) to give a request the prompt, and so the reply, it had on another day. The tests run
with it pinned (the library's own to the time of their first prompt, the integration tests and
the servers they start by `tests/isolate`): on December 20, 2026 a CI run compared, at
00:00:00 UTC, Muse Glimmer's reply on a new session with the one computed seconds before, on
December 19, and found another reply, to another prompt.

**A conversation keeps the date of its first turn**: the default system prompt's and the
template's own. Before, a Llama 3 or Glimmer conversation that went on past local midnight was
rendered with the new date, so its prompt differed from the cached one from the first tokens on
and the whole conversation was read again, for every open conversation at once.

A conversation has no name: the server gets its whole list of messages at each request. It is
known by how it starts. The engine keeps, for itself and its forks (so for all the sessions of a
server's model), the time each conversation started at, under a hash of its messages up to some
point: its first turn (the messages before the first reply), its latest request, and that
request with the reply the model gave (8192 hashes, about three a conversation, the least
recently used ones leaving first). A request with no reply among its messages is a new
conversation and is dated now. A request past its first turn takes the date kept for the
longest of its starts, and today's when none is kept. The prompt is then rendered with that
date (`oxinfer::clock::prompt_dated`, which `prompt_time` reads): nothing else of the rendering
changed, and no chat format reads the clock itself. What follows:

- The date does not depend on which session takes the request, on what a session holds, or on
  whether a cache is left: the same request is the same prompt for as long as its conversation
  is known.
- Two conversations that open with the same messages on two days are told apart when the
  client sends a reply back as it was given, or when the earlier one was past its first turn
  before the later one opened. A conversation known by its first turn alone goes on with the
  date of the latest conversation that opened so.
- `Engine::send` renders the first turn once; for a format that renders the whole conversation
  at each turn (Glimmer, DeepSeek V4 / V4.1) it keeps the date the same way.
- The command line dates a whole run when it starts: every turn of `--chat` has the date of the
  first, in each of its decoding loops.
- With a prompt cache, the dates are also written in its directory (`conversation-dates`, a
  line of a hash and a time for each; no text of a conversation) and read by the next engine
  of that directory: a conversation restored from the cache after a restart keeps its date.
  With `prompt_cache=none`, a restart forgets the dates unless the application
  explicitly restores a text chat from a [session snapshot](#resuming-a-pending-tool-call).
- Between servers ([cluster.md](cluster.md)): a request is rendered by the machine that runs
  it. The conversation goes to the machine that holds it (the route is keyed by the request's
  first messages, not by the rendered prompt, so the date does not change it), and that
  machine knows its date. The server that took a conversation's first turn from the client
  remembers when (8192 conversations) and says so with every later request of it that it
  forwards (`X-Oxinfer-Conversation-Time`, read on forwarded requests only): a machine that
  never saw the conversation dates it so, and gives the prompt the first machine would have.

For formats that render the whole conversation, `POST /v1/messages/count_tokens` and
`POST /v1/responses/input_tokens` use the
date the model's session pool remembers for a continuation. Counting a first turn uses
today's date and leaves any earlier conversation with the same opening untouched. A count
takes no session and saves no date. If the pool has no record of the conversation, the
server uses the forwarded start time when available, then its own clock. The frontend
sends that time on follow-up counts, even if a different worker runs the count. A count
can use an existing route without changing where the next generation goes.

The engine extends the request's key with the reply text. This avoids copying
attachments and hashing all the messages again. The keys in existing
`conversation-dates` files still work. In a single-threaded benchmark on
a Threadripper 9970X, building the request and reply keys for 128 messages
of 4 KiB each took 30 µs, down from 186 µs. Inserting a new key into a full
8,192-entry table took 0.11 µs, down from 7.25 µs, with the least recently
used key tracked in order. These are medians of nine batches in memory.
They exclude prompt rendering, file I/O and inference.

What does not hold: a conversation is dated today when nothing knows it any more (8192 other
hashes came since, a restart without a prompt cache, a prompt cache directory that was
replaced), and its prompt is then computed again once; a conversation that moves to another
machine is dated today there when the server the client talks to did not see its first turn
(that server restarted, or the client changed servers) and the day changed since, and with the
date of the latest conversation that opened with the same first messages when there was one
(that server knows a conversation by its system prompt and first message, or by its
`X-Session-Id`, not by its later messages); the date is
the local one of the machine that renders, so two machines in two time zones may write two days
for one time. Each new conversation has the date of its day, so the
stored prefix that conversations share (the system part) is computed once more on each new day.

On the tiny checkpoints of the tests (CPU), the second turn of a conversation two days after
the first reused what it reuses a second after it: 737 of the prompt's 781 tokens for Glimmer
under a system message (0 of 781 before the change) and 915 of 959 under the default system
prompt; 273 of 405 and 458 of 590 for Llama 3 (not measured before the change).

`EngineOptions::prompt_clock` (`ServerOptions::prompt_clock`) gives an engine or a server a
clock of its own for new conversations (`oxinfer::clock::PromptClock`): the tests' change of
day. Tests on tiny checkpoints on the CPU, each comparing a second turn two days later with the
same turn a second later: `engine::tests::a_conversation_keeps_the_date_its_template_wrote`
(Glimmer and Llama 3, under a system message and under the default prompt: the same prompt,
the same count of cached tokens, the same reply with the same log probabilities; a fork;
`Engine::send`; new conversations), `a_conversation_keeps_its_date_across_a_restart` (from the
prompt cache), `tests/server.rs` `a_conversation_keeps_its_date_past_midnight` (both endpoints,
both templates, and a restart) and `tests/cluster.rs`
`a_conversation_keeps_its_date_on_another_machine` (a front server and two machines with the
model: the turn after the first machine is gone has the prompt and the reply of one server
that ran every turn on the first day).

On two tiny checkpoints on the CPU (`default_system_prompt_keeps_a_conversation_cache` in
`src/engine.rs`), the second turn of a conversation under the default prompt a second after the
first reused 281 of the 281 tokens of the first prompt (Inkling-2) and 282 of 283 (Qwen3.5); with
the time of day in the prompt, it reused none (of 301 and 303).
