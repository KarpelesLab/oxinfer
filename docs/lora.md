# LoRA adapters for language models

oxinfer applies LoRA adapters to the language models at run time without merging them: the base
weights stay as they were loaded (bf16, Q8 / Q4, MLX, any GGUF block format), and each adapted
layer adds `strength * scale * B (A x)` to its output. The low-rank products run in f32 after the
base matmul: on the CPU, or in the GPU decode and prefill plans (Metal, CUDA) as side paths of the
matvecs (see [GPU plans](#gpu-plans)). On the CPU an adapter at strength 0 runs exactly the base
model's code path. Three adapter formats work with the same families.

- **PEFT**: a folder with `adapter_config.json` and `adapter_model.safetensors`, as `peft` saves it,
  or a Hugging Face repo id holding one;
- **MLX** adapters use `adapter_config.json` and `adapters.safetensors` in the same folder.
  Pass the local directory, its weights file or a Hugging Face path such as
  `org/repo/subfolder`. See [MLX adapters](#mlx-adapters).
- **llama.cpp GGUF adapters**: `general.type = adapter` and `adapter.type = lora` files, as
  `convert_lora_to_gguf.py` writes them and `llama-cli --lora` / `--lora-scaled` reads them.

The same option accepts a **directional edit**, the
`edit.safetensors` an abliterated release keeps beside its weights
([below](#directional-edit-files)).

```sh
# A GGUF adapter on a GGUF base of the same architecture (strength 1, as llama.cpp's --lora)
oxinfer --model AtomicChat/Inkling-2-Mini-GGUF:AD-IQ2_M \
  --lora AtomicChat/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-LoRA.gguf -p "Hello"
# The same for Qwen4 (rank 1 on every writer, the routed experts and the n-gram embedding's
# value projection, ple.value_proj)
oxinfer --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
  --lora AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-LoRA.gguf -p "Hello"
# An abliterated release's edit alone, on the unedited model in any format (1.3 MB instead of
# the release's 113.7 GB; the repo id, its edit.safetensors, or a local file or folder)
oxinfer --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
  --lora OpenUncensored/Qwen4-35B-A3B-Uncensored -p "Hello"
# A PEFT folder at strength 0.5 (llama.cpp's --lora-scaled FILE 0.5), and a second adapter
oxinfer --model Qwen/Qwen3-8B --lora ./my-adapter:0.5 --lora org/other-adapter
```

`--lora FILE[:SCALE]` is repeatable, and each adapter's updates are added in order. It is the same
flag as the image models' LoRA option: for a diffusion model it still names a kohya or diffusers
LoRA, which is merged as before. `--lora-merge` merges language-model LoRAs into the weights at
load; for MOSS-Image it merges low-rank LoRAs, as before. `FILE` may be a local file or folder,
`org/name/path/file.gguf` on Hugging Face, or `org/name` (or `org/name/subfolder`) holding a PEFT
or MLX adapter.

## Interfaces

| Where | How |
|---|---|
| CLI | `--lora FILE[:SCALE]` (repeatable), `--lora-merge`; also with `--prompt-cache` / sessions and `--decide` |
| Library | `EngineOptions::loras` (`Vec<oxinfer::lora::LoraSpec>`) and `lora_merge`, or `opts.set("lora", "FILE[:SCALE]")` once per adapter (`none` clears the list, a JSON array of specs adds them all) and `opts.set("lora_merge", "1")`; `Engine::loras()` lists the attached adapters (`oxinfer::lora::Attached`: path, format, rank, alpha, updates, merged count, bytes), `Engine::set_lora_strength(i, s)` changes a strength (0: off) and starts the conversation again |
| Lower level | `oxinfer::lora::attach_specs(&mut model, &specs, model_path, merge)` on a `QwenModel`, Gemma `Model`, `Inkling2Model` or `DeepSeek4Model` (the `Adaptable` trait); `LoraAdapter::open` / `load` / `load_gguf` |
| C API | `lora=FILE[:SCALE]` lines (repeatable) and `lora_merge=1` in the options of `oxi_engine_load`; `oxi_engine_loras_json`, `oxi_engine_set_lora_strength(engine, index, strength)` |
| Server, per request | `MODEL@PROFILE` runs with the profile's adapter ([learning from outcomes](learning.md)) |
| Training | `oxinfer lora-train --model M --profile DIR` writes a PEFT folder [trained from episodes and outcomes](learning.md#training-a-lora-from-episodes). The CPU supports dense Qwen3, Llama 3, dense Qwen3.5 / 3.6 / 3.8 and Inkling-2. [`--device cuda`](learning.md#on-cuda) supports the dense Qwen and Llama models listed here, excluding Qwen3.5 GGUF files. |
| Search | `oxinfer heretic --model M --out DIR` writes a rank-1 PEFT folder that orthogonalises attention and MLP output projections against a direction ([Heretic](heretic.md)) |
| Server | the same model options: `qwen=Qwen/Qwen3-8B,lora=./adapter:0.5,lora=./other`; in a JSON config, `"options": {"lora": ["./a", "./b:0.5"]}` (an array) or one string |

The prompt cache keys snapshots by adapter path, loaded factors, scale, strength and merge
state. Replacing an adapter at the same path with different weights changes the key on the
next load, even if the file size and the pool's version string stay the same. A running engine
keeps the key for the weights it loaded until the adapter is replaced or its strength changes.

Forks share the model's gains. Set the strength before calling `Engine::fork`, or wait until
only one session remains. While multiple sessions share a model, `Engine::set_lora_strength`
returns an error and leaves all gains and caches intact. The adapter handles from
`Engine::loras` and `PoolAdapter::info` are read-only, including clones. For different adapters
across concurrent requests, use the pool's named adapters below.

Drop any independent forks before attaching a named adapter. Every session that shares the
weights must be in the pool so the pool can pause all of them during an update. While named
adapters are attached, acquire sessions from the pool. `Engine::fork` becomes available
again after the last named adapter is detached.

## Adapters on a loaded model

`EnginePool::attach_adapter(name, path, strength, version)` puts an adapter on a model that is
already loaded, without reloading its weights, and `detach_adapter(name)` takes it off. Such an
adapter sits behind a switch of its own, off by default: `EnginePool::acquire_with(messages,
Some(name), ..)` turns it on for one request. The server uses this for the profiles of
[learning from outcomes](learning.md) (`MODEL@PROFILE`): one adapter per profile, on the shared
weights. Adapters given at load (`lora=`) are not affected: they stay on for every request.

What it does, and what that costs:

- attaching and detaching wait for the requests in flight on the model to end (none sees the
  change), and requests arriving meanwhile wait;
- every session of the pool then starts again: conversations in memory are read again on their
  next request (or restored from the prompt cache, which keys its snapshots by the adapter's
  path, loaded weights, version and strength as well);
- the GPU decode and prefill plans are dropped and compiled again on their next use, since
  they hold the adapters' side paths (see below);
- the switch is the model's, so the requests running at one time all use the same adapter, or
  none: a request for another one waits for them to end (docs/learning.md, "Requests at the same
  time");
- a detached or replaced adapter is retired, not freed: its updates add nothing on the CPU and
  are left out of the plans compiled from then on, but its factors stay in memory until the model
  is unloaded. An adapter attached and switched off is still in the plans, where its side paths
  add zeros.

Attaching is for Inkling-2 models, drafting with their MTP head or a DSpark draft or not, and for
Qwen-path and Gemma models decoded without MTP or a DSpark draft; not streamed from disk, without
interventions or decision assets; the others return an error and stay as they were. (Inkling-2
has no compiled plans. Its CUDA engine keeps the weights it holds and reads the adapters' side
paths again at its next pass, see [GPU plans](#gpu-plans); its Metal engine is built again for
the new set of adapters. Its drafter reads the target's streams and its head through the model
at every round and is not adapted itself: the drafts of a request with an adapter are made from
the adapted model's streams and verified by it.) Updates are runtime ones (no merge). An adapter
that fails part of the way (a module of another shape) is retired as a whole. MTP-layer modules
of such an adapter are not applied.

Checked (`engine::pool_slots::tests`, tiny Qwen3.5, CPU): requests with the adapter give the
tokens of a model loaded with it, requests without it the base model's, with two adapters
attached, after a replacement, a failed load and a detach; requests with different adapters do
not overlap. The same on the tiny Inkling-2 loop checkpoint (CPU; two adapters, a replacement, a
detach), and with its tiny MTP drafter drafting (the replies of the model loaded with `lora=` or
with none and decoded without drafts, drafts made before and after the attach and with the
adapter on). On the CUDA backend, see [GPU plans](#gpu-plans) and docs/learning.md, "What was
checked" and "Inkling-2". Gemma and Metal were not run (Inkling-2 with a draft on Metal
included: the drafter there holds a product made from the target's head when it was built).

## GPU plans

Qwen-path and Gemma models with runtime adapters keep their GPU decode plans (single-token,
multi-token for MTP / DSpark / lookup verification, Metal and CUDA) and their whole-pass Metal
prefill plans. Each adapted linear op gets two ops in the plan graph (`gpu::decode::Op::LoraDown`
/ `LoraUp`): `u = A x` as partial sums over chunks of 1024 inputs, which only reads the input and
runs beside the matvec, then `y += sum_k u_k S_k B^T_k` after it (with the shared expert's
sigmoid gate where there is one). The matvecs of one input (query / key / value, gate / up, the
Gated DeltaNet projections) are grouped, so their updates add one barrier per group. Gate / up
pairs with an update run as two matvecs and an activation instead of one paired matvec. Chained
adapters are concatenated along the rank (up to 256 per layer on the device; more falls back to
the CPU path).

Vulkan keeps **single-token** decode plans on supported dense models
with runtime adapters. It uploads the f32 factors in buffers of up to 64 MiB
and reads each adapter's strength again at every step. Switching the gain
does not re-upload the weights. The limit is 256 combined rank components
per layer. See [Vulkan measurements](performance-vulkan.md#runtime-lora).

Routed experts get per-expert side paths (`gpu::decode::Experts::lora`, every expert's `A` and
`B^T` stacked and zero-padded to one rank): with a gate / up update the expert pair kernels write
the raw gate and up outputs, the updates of each routed slot are added and the activation taken
from there; the down projections' updates are added to the output with each slot's routing weight.
In the Metal prefill plan the same runs on the grouped expert rows (each row's expert recorded with
the routing). Prefill without a plan (`OXINFER_PREFILL_GPU=0`, models the plan does not cover)
still runs adapted experts on the CPU, the dense matmuls on the GPU.

Qwen4 / Qwen4-Exp (`qwen4exp.rs`) build the same side paths into their decode, multi-token and
prefill graphs (run on CUDA; Metal, whose plans take the same graphs, was not run): every adapted matvec (the hyper-connections' reads and writes,
the n-gram block's key / value projections, Gated DeltaNet, QSA attention, the indexer, the
shared expert with its gate) gets its `LoraDown` / `LoraUp`, and the routed experts their
`Experts::lora`, also over GGUF experts (CUDA: the `mvx_K` pairs write the raw gate / up rows
with `gelu` 2 for `dxlora_act`; the down updates follow `mvxs_K`). Before, an adapted matrix made
the graph builders decline the plan, and AtomicChat's Qwen4 adapter (rank 1 on 122 writers, the
routed experts and `ple.value_proj`) decoded on the CPU. On CUDA multi-token and prefill steps
launch the side paths once for every token (grid z, each token's sums its one-token launch's),
and prefill steps whose routed experts run as GEMMs grouped by expert add the down updates from
the f32 activations (an update of the gate / up rows keeps those steps on the per-token expert
kernels). `tests/cuda_qwen4.rs` attaches a random rank-2 adapter (attention, Gated DeltaNet,
shared expert, `ple.value_proj`, experts' gate / up and down) to the tiny Qwen4 and checks
one-token steps, multi-token passes and the prefill plan against the CPU path.

The MTP layer's device plans (`QwenMtp::gpu_graph`: the dense Qwen3.5 / 3.8 layer, and
Qwen4-Exp's) take the same side paths: the layer's own adapted modules (`mtp.fc`, its attention
and MLP; a gate / up pair with an update runs unpaired) and the shared LM head's update. Before,
an adapted head or MTP-layer module made the layer draft on the CPU while the verification ran
on the device. `tests/cuda_mtp.rs` attaches a random rank-4 adapter to the tiny Qwen3.5's MTP
layer and `tests/cuda_qwen4.rs` adds the LM head to the tiny Qwen4's adapter: with MTP drafting,
the greedy reply is plain decoding's, and every row the layer runs on the device matches its
CPU path's from the same cache (`qwen_mtp::set_device_check`).

The strengths are read on the host before every step and written to the device (`Graph::strengths`
by adapter switch, gain and scale), so `set_lora_strength`, a decision adapter switched per request
or a strength of 0 changes nothing in the plan. At strength 0 the side paths still run (and add
zeros): drop the adapter for the base model's speed.

Inkling-2 has its own Metal engine (docs/inkling.md, "On the GPU") with the same side paths:
the dense updates beside each matmul, the routed experts' down updates per slot, and their gate /
up updates added by the pair kernels before SiTU (prefill passes with those take the per-slot
pair kernels rather than the grouped GEMMs).

Its CUDA engine (`src/inkling_cuda.rs`) has side paths for the dense projections: the
attention's seven (`wq_du`, `wk_dv`, `wv_dv`, `wr_du`, `gate_attn`, `attn_sink_proj`, `wo_ud`),
the dynamic convolutions' `weight_proj`, the loop gates' `controllers.*` and the unembedding.
What it does:

- The weights stay on the device as stored. The factors of every attached update are uploaded
  beside them at the first pass after the set of attached adapters changed (attach, replace,
  detach; retired updates are left out), and nothing else is uploaded again.
- One kernel (`lora_k`) for decode and prefill passes: a block per token computes `u = A x`
  (ranks up to 256) and adds `s B^T u` to the projection's output, up to 8 updates of different
  outputs per launch (the attention's input projections are one launch, its output projection
  another). A token of a pass of several is computed as in a pass of its own, as the rest of
  the engine's passes of up to 16 tokens.
- The strengths are read on the host before each pass and written to the device, and a pass
  launches only the updates whose strength is not 0. An adapter attached and switched off adds
  no launch and leaves the base model's logits bit for bit. Passes of up to 16 tokens are CUDA
  graphs captured per session, for the updates that were on: a session captures them again
  when that set changes (a pool session that changes adapter starts again anyway).
- A message gate with an update on runs its three projections as plain matvecs / GEMMs instead
  of the two fused gate kernels. The embedding's update is the host's lookup.
- Updates of the routed experts have no kernel (nor ranks over 256, which were not tried): a
  pass with such an adapter switched on is run by the CPU, head included (the session moves to
  the host, and back at its next pass without it). The requests without that adapter stay on the GPU. A warning is
  recorded once (stderr, `GET /health`).

Checked on the tiny looped checkpoint in the engine's shapes (`cargo test --lib
inkling::cuda::tests::lora`, RTX 5080): adapters attached as the pool attaches them, one on every
dense module above (rank 4; it moves the logits by up to 7.4), one on `wo_ud`, both on at once:
every position of a 40-token prefill pass, a 7-token pass and 23 one-token passes within 1.5e-4
of the CPU path with the same adapters (the base model: 3.0e-5); switched off, and after a
request with them on, the base model's bits; a 13-token pass the bits of 13 one-token passes
with both on; one of them retired, the bits of the other alone; an adapter with expert updates
switched on runs on the CPU (within the test's bound, 2e-3, of the CPU-only model) while the
requests without it stay on the device with the base model's bits, and the warning is recorded.
Real weights, and the speeds: [inkling.md](inkling.md#with-lora-adapters).

DeepSeek V4 / V4.1 have no side paths on a device. With CUDA the device computes the base
products it computes without an adapter (a prompt's dense products; routed experts with an
update stay on the host, as on the other MoE families' host path) and the host
adds each update after its product; decode steps run on the CPU with either device anyway. The
Metal decode plan of V4.1 reads the matrices themselves, so it declines a model with a runtime
update attached, at any strength, and says so once (`[deepseek v4.1: a LoRA adapter is attached, which
the GPU decode plan does not take: decoding on the CPU]`): the steps then run on the CPU with
the updates. `--lora-merge` keeps the Metal plan when every update merges (the merged weights are ordinary
weights; the embedding's update never merges), at
the cost of the merge: a merged tensor is requantized in its own type and held in memory, which
for the routed experts of a streamed checkpoint means the whole stack of every adapted layer.
Adapters attached to a loaded model (the server's pool) are not taken by this family. ERNIE 5.5,
which shares the code path, refuses adapters. Checked on tiny models:
`deepseek4::tests::lora_runtime_updates_match_merged_weights` (V4 and V4.1, a rank-2 PEFT
adapter on every adaptable module: runtime against merged for a 70-token prompt in passes of
70, 7 and 1 and four steps; strength 0 is the base model bit for bit; a router module is an
error), `deepseek4::tests::gguf_lora_on_a_v41_gguf` (a GGUF adapter in AtomicChat's layout on a
V4.1 GGUF), `tests/cuda_deepseek_lora.rs` (the same on a CUDA device: 7.0e-2 from the merged
model on logits up to 12.5 that the adapter moves by 15, the same figure in passes of 70, 7 and
1, which is the merge's rounding to bf16) and
`deepseek4::v41::gpu::tests::gpu_plan_declines_a_lora` (Metal, run on an M3 Ultra: the base
model gets its plan, the adapted one none, and its CPU step is the merged model's).

## Families and what is adapted

| Family | Layers | Experts | Embedding | Head |
|---|---|---|---|---|
| Qwen3 / 3.5 / 3.6 / 3.8 (dense and MoE), Qwen2 / 2.5-VL, Llama 3, Granite 4, MiniMax, LFM3 (the Qwen code path) | attention `q/k/v/o_proj`, Gated DeltaNet `in_proj_qkv/z/a/b`, `out_proj`, MLP and shared-expert `gate/up/down_proj`; the Qwen3.5 / 3.8 MTP layer (`mtp.fc`, its attention, MLP or experts) | routed experts, per expert | yes | `lm_head` (untied) |
| Gemma 4 / 3 | attention and MLP projections | 26B-A4B routed experts | yes (before the `sqrt(hidden)` scale, as in llama.cpp) | `lm_head` |
| Inkling-2 (`inkling2`, `inkling2_loop`) | `wq_du`, `wk_dv`, `wv_dv`, `wr_du`, `gate_attn`, `attn_sink_proj`, `wo_ud`, the dynamic convolutions' `weight_proj`, the loop gates' `controllers.*` | routed experts (`gate_up_proj`, `down_proj`; interleaved `w13` rows of the release are handled) | yes (before the embedding norm) | `unembed` (as `lm_head`) |
| DeepSeek V4 / V4.1 (`deepseek_v4`, `deepseek_v41`; GGUF `deepseek4`, `deepseek41`) | attention `wq_a`, `wq_b`, `wkv`, `wo_a` (grouped: the update is split by the groups' rows), `wo_b`; the compressors' `wkv` / `wgate`; the indexers' `wq_b`, `weights_proj`, `wk` or `compressor.*`; V4.1's `engram.wkv`; the shared expert's `gate/up/down_proj` | routed experts, per expert (`ffn.experts.E.gate_proj`, `up_proj`, `down_proj`; GGUF stacks `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`) | yes | `lm_head` |

MTP-layer modules (PEFT `mtp.fc`, `mtp.layers.0.*`; GGUF `blk.N.nextn.eh_proj` and the tensors of
the blocks past the main layers) wait in the model until its MTP layer loads (`load_mtp`, when MTP
drafting is on) and are attached there: they change the drafts, not the verified text. Without the
MTP layer they are not used. Qwen4-Exp (Qwen3.8-Flash-Next) MTP layers refuse them, as do the
other families. Other families (Mistral Large 4, GLM-5.3, Kimi, LongCat, Nemotron, ERNIE 5.5,
Core ML models) refuse `lora` with an error. An adapter module that matches no layer, or a layer of another shape,
is an error at load: nothing is skipped silently. A looped Inkling layer is adapted once, so its
update applies in every pass, as with the weights it updates (llama.cpp shares them the same way).

## MLX adapters

MLX-LM and MLX-VLM store a linear layer's factors as `.lora_a` of shape
`[input, rank]` and `.lora_b` of shape `[rank, output]`. oxinfer transposes both at load
and uses `lora_parameters.scale` directly. For example, with rank 32 and scale 2,
`--lora ./adapter:0.5` gives a multiplier of 1. The reported PEFT-equivalent alpha
is 64. The runtime switch, optional merging and prompt cache work as for PEFT.

The loader also accepts token embedding pairs and per-expert stacks from
`LoRASwitchLinear` with shapes `[experts, rank, input]` and `[experts, output, rank]`.
The config must supply `lora_parameters.rank` and `lora_parameters.scale`. Full
fine-tunes and MLX DoRA adapters are unsupported.

For both Ajax-9B MLX releases, all 86,556,672 float32 values across 248 modules
match the base Ajax-9B release's PEFT adapter after transposition.

## GGUF adapters

Tensors are named after the base file's, in ggml's dimension order (fastest first). This is the
reading of llama.cpp's `src/llama-adapter.cpp` and `build_lora_mm`, `build_lora_mm_id` and the
embedding in `llm_graph_context`:

- a linear layer `W` (`ne [n_in, n_out]`): `X.weight.lora_a` `ne [n_in, r]` and `X.weight.lora_b`
  `ne [r, n_out]`, which are PEFT's `A` `[r, n_in]` and `B` `[n_out, r]` in row-major order, with no
  transposes, applied as `y += s * B (A x)`;
- a stack of experts (`blk.N.ffn_down_exps.weight`, `ffn_gate_up_exps`, `ffn_gate_exps`,
  `ffn_up_exps`; `ne [n_in, n_out, n_expert]`): `lora_a` `ne [n_in, r, n_expert]` and `lora_b`
  `ne [r, n_out, n_expert]`, one pair per expert, applied to the tokens routed to it
  (`ggml_mul_mat_id` over both). A fused `gate_up` pair goes on fused or separate gate / up
  weights;
- `token_embd.weight` (`ne [hidden, vocab]`) has A and B "flipped": `lora_a` `ne [r, vocab]` and
  `lora_b` `ne [r, hidden]`. Token `t`'s row gets `s * B a_t`, where `a_t` is row `t` of `lora_a`.
  The tied output head is not adapted. llama.cpp aborts on such an adapter with a tied head, as
  Llama 3.2 1B has (`GGML_ASSERT(ggml_can_mul_mat(a, b))` in `build_lora_mm` for `output`), and
  runs it as described here on a model with its own head;
- the strength is `s = alpha / r * scale`, where `r` is each pair's `lora_b` `ne[0]`, `alpha` is
  `adapter.lora.alpha` and `scale` is the user's (`:SCALE`, llama.cpp's `--lora-scaled`). Without
  an alpha (absent or 0), `s` is just `scale`. With one rank throughout, `alpha / r` is applied as
  the PEFT path applies its scale. With mixed ranks, each pair's `alpha / r` is folded into its `B`;
- `*_norm.weight` tensors (which `mergekit-extract-lora` adds) are skipped, as llama.cpp skips
  them. MTP-layer tensors (`blk.N.nextn.eh_proj`, blocks past `block_count - nextn_predict_layers`)
  go on the MTP layer (see above). Any other tensor is an error, as are activated LoRAs (`adapter.alora.invocation_tokens`)
  and adapters of another architecture than the model's (`general.architecture`, as in llama.cpp).

Names map to the models' module paths through the tables the GGUF loader uses
(`gguf::hf_tensor`): `blk.N.attn_output.weight` is `layers.N.self_attn.o_proj` (Qwen, Llama,
Gemma) or `layers.N.attn.wo_ud` (Inkling-2), `output.weight` is `lm_head`, and so on. The
converter runs the adapter through the base model's tensor transforms: the Llama query / key row
permutation, and Qwen3.5's tiled value heads. So its pairs are in the base file's layout and go on
as they are. A PEFT adapter on the same GGUF base gets its rows reordered to match. A GGUF adapter
therefore needs a GGUF base of its architecture. On a safetensors checkpoint it is refused: use
the PEFT form there.

AtomicChat's Inkling-2 adapter writes its alpha as `adapter.lora_alpha`, a key llama.cpp does not
read. Both engines then run it without an alpha, at strength 1. With rank 1 and alpha 1 that is
the same scale anyway.

## Directional edit files

OpenUncensored's abliterated releases record the edit their weights were made with in
`edit.safetensors`: for each edited weight `<tensor name>.B` (`[n_out, k]`, f32, `k`
orthonormal directions as columns) and `<tensor name>.s` (one value), meaning
`W' = W - s B B^T W`: what the weight writes along the directions is scaled by `1 - s`. The
update is low-rank, `B` times `-s B^T W`, but unlike an adapter's its `A` depends on the
weight. `--lora` (`LoraAdapter::load_edit`, format `edit` in `Engine::loras()`) reads the
file and computes each `A` when the edit is attached, **from the weight as the model holds
it** (`Lin::rows`: a quantized weight as its dequantized values). So:

- it goes on any storage of the unedited model (bf16, Q8 / Q4, GGUF blocks)
  and removes the directions from what that base writes, exactly, whatever its
  quantization: nothing of the edit is lost to a re-quantization of the edited weights
  (a caveat the release's card gives for 4-bit quants of its edited experts);
- from there on it is an adapter: a strength (`:SCALE` scales `s`; 0 is the unedited model),
  `set_lora_strength`, the GPU plans' side paths, `--lora-merge` (which on a bf16 base writes
  the release's weights, to their bf16 rounding), other adapters beside it;
- tensor names are the checkpoint's (`model.language_model.layers.N.self_attn.o_proj.weight`);
  a stack of routed experts (`...layers.N.mlp.experts.down_proj`, `[experts, hidden, inter]`)
  gets one pair per expert, each from that expert's weight (256 of them a layer on Qwen4,
  read in parallel at load);
- `FILE` is the file, a folder holding `edit.safetensors` and no PEFT adapter (the
  release's own folder), or the release's repo id, of which only that file is fetched;
- a weight the model does not have, directions of another width, a tensor that is not of a
  decoder layer and a Hadamard-folded weight (its rows are in another basis) are errors at
  load.

The publisher also gives the edit as a PEFT adapter (`OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA`,
rank 2, 138 MB: `lora_A` is `B^T W` of the bf16 weights, fixed), which loads as any PEFT
folder. On unsloth's UD-Q4_K_M the two give the same first tokens with log-probs within 0.052.

Tests (`lora.rs`): one weight in bf16 and Q8, rows as stored and permuted, at strength 1 and
0.5 (the layer's output is the unedited one minus `s B B^T W x`, and its component along
each direction `1 - s` of what it was); and the tiny Qwen4 checkpoint with the edit written
into six of its weights (Gated DeltaNet and attention outputs, shared expert, the stack of
routed experts; f32, rounded once to bf16) against the unedited checkpoint plus the file,
at run time and merged: logits 2.8e-5 apart where the edit moves them by 8.7e-3. On the
real weights: [Qwen4, OpenUncensored's edit](qwen4.md#openuncensoreds-edit).

## Merging (`lora_merge`)

With `--lora-merge` (`lora_merge=1`), each update is added to its weight at load
(`Lin::merge_lora`). The weight is decoded to f32, updated and stored again:

| Base weight | Stored as | Precision |
|---|---|---|
| bf16, GGUF BF16 | bf16 | the update rounded with the weight (bf16) |
| GGUF F16 / F32 | F16 / F32 | the same, in f16 / f32 |
| oxinfer Q8 / Q4 (`--quant`) | Q8 / Q4 again | re-quantized: the rounding error of a fresh quantization |
| GGUF block formats: Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0, Q2_K to Q6_K, IQ2_XXS / IQ2_XS / IQ2_S, IQ3_XXS / IQ3_S, IQ4_NL / IQ4_XS, TQ1_0 / TQ2_0, Q1_0 / Q2_0, MXFP4 | their own type, same size | re-quantized with `ggml_quant` (llama.cpp's quantizers, no importance matrix): the rounding error of a fresh quantization at that type |
| other GGUF block formats (IQ1_S / IQ1_M, NVFP4, FP8) | oxinfer Q8 (int8 per 32) | re-quantized at 8 bits |

The embedding's update always stays a runtime one. It costs `r * hidden` per token looked up.
Hadamard-folded weights also stay runtime. Merged updates cost nothing per token, but their
strength is fixed (`set_lora_strength` refuses them), and they carry a fresh quantization's
rounding. The merged tensors are new allocations: on a default load (the file copied to memory) the
originals stay in that copy, so memory grows by the merged tensors' size; with `--mmap` the
originals are reclaimable file pages, and a merged model costs about what an unmerged one does.
Use `--mmap` with `--lora-merge`.

Inkling-2-Mini AD-IQ2_M with AtomicChat's adapter (3096 updates, every routed expert of
`ffn_down_exps`): 9.0 GB peak with the runtime adapter, 12.4 GB merged on a default load (18.7 GB
when merges were stored as Q8), 3.8 GB footprint merged with `--mmap`. KL against the runtime
adapter on five raw prompts 1.6e-3 to 8.9e-3, same top 1 throughout; AtomicChat's baked file (the
same merge, re-quantized by llama.cpp) is 2.6e-3 to 1.3e-2 from it, so the merge is as close to
the runtime adapter as llama.cpp's. The Q8 merge was closer (3e-4 to 1.2e-3) at about twice the
memory. Q2_0 (IQ2_M's experts) is re-quantized with a least-squares fit rather than llama.cpp's
absmax rounding, which never uses the `+2d` level that 6% of those weights take (KL 0.13 to 0.18
that way).

The quantizers (`oxinfer::ggml_quant`: `quantize_row`, `quantize_matrix`, with or without an
importance matrix) give llama.cpp's bytes: identical blocks for every type on 352 rows (random
rows with outliers and Llama-3.2-1B weights, with and without a random importance matrix) against
`ggml_quantize_chunk` built with `-ffp-contract=off`; against the stock arm64 build, whose clang
contracts multiply-adds into FMAs, 97.8 to 100% of blocks are identical (near ties) with the same
RMSE to 1e-4. Departures, for inputs llama.cpp cannot take: IQ2_XXS / IQ2_XS without an importance
matrix use all ones (llama.cpp aborts), and IQ3_S rows with an all-zero group of 32 keep their
index and sign pointers moving (llama.cpp's encoder corrupts the following groups there).
`examples/ggml_quant_check.rs` compares against llama.cpp's output. `--save-quantized` still
writes oxinfer's Q8 / Q4 safetensors, not GGUF.

## Verification

**(a) PEFT and GGUF give the same logits.** A random rank-8 PEFT adapter (alpha 12; `q/k/v/o`,
`gate/up/down` of all 16 layers and `embed_tokens`) for Llama-3.2-1B-Instruct was converted with
llama.cpp's `convert_lora_to_gguf.py --outtype f32`. Strength 0.7, CPU, last-token logits of a raw
prompt; the adapter moves them by up to 3.2 (KL 0.22 against the base):

| Base | PEFT folder vs GGUF adapter |
|---|---|
| bartowski F16 GGUF | bit-identical (max diff 0) |
| bartowski Q4_K_M GGUF | bit-identical |
| unsloth bf16 safetensors + PEFT vs F16 GGUF + GGUF adapter | max diff 3.3e-5, KL 1.7e-11 (as the two bases without an adapter) |
| F16 GGUF, runtime vs `--lora-merge` | KL 3.1e-5 (the merged weights re-rounded to f16) |
| Q4_K_M GGUF, runtime vs `--lora-merge` | KL 1.2e-2 to 3.9e-2 on three prompts (re-quantized as Q4_K; 2.1e-3 when merges were stored as Q8. The base Q4_K_M is KL 6.6e-2 from F16) |

The same adapter without the embedding update was run against llama.cpp's `llama-completion
--lora-scaled FILE:0.7` on the F16 file. Three raw prompts, 48 greedy tokens: identical text in
3/3. llama.cpp aborts on the adapter with the embedding update for this tied-head model (see
above).

**(b) Inkling-2-Mini: AD-IQ2_M plus AtomicChat's adapter, against the baked Uncensored AD-IQ2_M.**
The two IQ2_M files differ in exactly the adapter's 49 tensors. The difference of their
dequantized weights lines up with the adapter's `B A` at a best-fit scale of 1.000 on the Q8_0
`attn_output` tensors (cosine 0.95; the rest is the baked file's re-quantization). On the
routed experts the best-fit scale is 0.85 to 0.89, with cosine 0.14 to 0.33: the experts are Q2_0
and IQ4_NL, whose re-quantization moves them by 3 to 6 times the update. On the Q4_K embedding it
is 0.98. This checks the layout, orientation and scale of each kind of site. Logits at the end of
five neutral raw prompts (CPU):

| Prompt | KL(base + adapter, baked) | KL(base, baked) | KL(base, base + adapter) | same top 1 |
|---|---|---|---|---|
| The sky appears blue during the day because | 2.6e-3 | 8.7e-3 | 5.3e-3 | 3/3 |
| Autumn leaves change color when the weather gets colder, and | 1.3e-2 | 1.5e-2 | 1.7e-2 | 3/3 |
| The capital of Australia is Canberra, a city that | 6.0e-3 | 1.7e-2 | 2.0e-2 | 3/3 |
| A bicycle stays upright while moving mainly because of | 9.7e-3 | 4.3e-2 | 4.5e-2 | 3/3 |
| To grow tomatoes at home, the first thing you should do is | 3.3e-3 | 6.2e-3 | 6.0e-3 | 3/3 |

The adapted base is closer to the baked file than the plain base on every prompt, but not equal.
On neutral text the re-quantization of 49 low-bit tensors moves the logits about as much as the
rank-1 update does. Greedy text, 48 tokens: the adapted base follows the baked file's wording
where the plain base goes elsewhere. On the bicycle prompt it is identical to the baked file to
the end. On the Canberra prompt they share the first 14 words, where the base differs from the
first word. On the sky prompt both start "of the scattering of", where the base starts a quiz. On
the autumn and tomato prompts all three share long prefixes and then split at near ties. At the
end of chat prompts, all three put probability ~1 on the reply's first token (KL < 2e-10). Decoding
on the CPU: 10.5 tok/s with the adapter, 11.8 without (128 tokens, a loaded machine).

**(c) Against llama.cpp on the same files.** Run with `llama-completion --lora`, the same IQ2_M
base and adapter, 48 greedy tokens on the five raw prompts. oxinfer and llama.cpp give identical
text on 3/5 (sky, bicycle, tomatoes). The other two split at near ties after 14 words (Canberra:
"for" / "to") and 31 words (autumn). On the baked file without an adapter, the two engines agree
to the end on 1/5 (Canberra). They split on the other four after 4 to 25 words. So with the
adapter they agree at least as closely as they do on a plain file of this quantization.

**(d) The MTP layer.** A random rank-8 PEFT adapter of Qwen3.5-0.8B's MTP layer only (`mtp.fc`,
its `q/k/v/o_proj`, `gate/up/down_proj`), with MTP drafting (3 tokens, greedy): the text is
identical to plain decoding in every case (drafts are verified), and the drafts follow the adapter.
With `B` of std 0.3 acceptance falls from 69% to 0%, with std 0.01 to 63%; `--lora-merge` (bf16)
gives the same acceptance and per-round histogram as the runtime adapter.

**(e) GPU against CPU.** `OXINFER_GPU_DECODE_CHECK=1` runs every GPU decode step on the CPU too
(64 greedy tokens of a raw prompt, `--no-lookup`):

| Model, adapter | max KL per step | greedy text | without the adapter |
|---|---|---|---|
| Llama-3.2-1B F16 GGUF, GGUF adapter of (a) at 0.7 (113 updates) | 9e-12 | identical | 1.3e-11 |
| Qwen3.5-0.8B bf16, rank 8 on attention, Gated DeltaNet and MLPs | 6e-12 | identical | 6.6e-12 |
| Gemma 4 12B bf16, rank 16 on the MLPs, strength 0.5 | 1.8e-9 | identical (40 tokens) | |
| Llama-3.2-1B Q4_K_M | 9e-4 | identical | 9.5e-4 (the CPU's int8 activations) |
| Qwen3.5-35B-A3B oxinfer Q4, rank 4 on every expert of 5 layers, shared experts, attention (2298 updates) | 4.8e-3, same argmax at every step | splits at a near tie after 9 lines | 2.9e-3 |

Prefill plan, last-token distribution after a 2358-token prompt (Qwen3.5-0.8B bf16, the adapter
above at 0.3): KL 2.8e-7 against the CPU (8.8e-8 without it), 0.21 s against 0.18 s. The routed
experts' side paths in exact arithmetic are checked by `tests/gemma_moe_gpu.rs`: a tiny Gemma 4
MoE with an adapter on its attention, dense MLP and every expert (gate / up only, down only, and
both), prefill plan and decode steps against the CPU, at two strengths on the same plans (the
same error as without the adapter: 2.4e-3 prefill and 1.6e-3 decode in bf16; strengths 1 and 0.4
are further apart than 0.1).

Decode speed on Metal, tok/s (M5 Max, a loaded machine, so +-10%; 128 to 256 tokens):

| Model, adapter | base, GPU | adapter, GPU | adapter, CPU decode (before) |
|---|---|---|---|
| Llama-3.2-1B Q4_K_M, rank 8, 113 updates | 300-360 | 235-310 | 80-180 |
| Qwen3-8B Q4_K_M, rank 16 on all 252 projections | 80-87 | 61-73 | 12-35 |
| Qwen3.5-35B-A3B oxinfer Q4, 2298 updates (experts of 5 layers) | 155 | 139 | 60 |

The cost is mostly the extra barrier after each group of adapted matvecs and the `B` reads (the
adapter's f32 factors are read once per token: 175 MB for the Qwen3-8B adapter).

Unit tests: `moe::tests::expert_lora_matches_merged_weights` checks expert updates against
weights merged in f64 for the three expert layouts: PEFT stacked, PEFT per expert, and the
per-expert fused `gate_up_proj` of GGUF stacks. It covers fused and split storage, and decode,
short passes and grouped prefill. `lora::tests` checks the low-rank product and the name mapping.

**(f) DeepSeek V4.1: AtomicChat's adapter against its baked release, by range reads.**
`AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF` is
`AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` with
`lora/DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf` merged at scale 2 into 82 Q5_K tensors (40
`attn_output_b`, 40 `ffn_down_shexp`, the two `engram_kv`); the adapter also holds pairs for
the 40 `ffn_down_exps` stacks (384 experts each), which the release leaves unmerged. The base
is 138 GB of backbone and was not downloaded: the check reads the same rows of both
repositories and the adapter's pairs over HTTP ranges (256 rows a tensor, an independent
decoder written from `ggml-quants.c`). A Q5_K block stores each weight as a code on a grid
given by its sub-block's scale and minimum, and the quantizer's last step takes the nearest
code; so if the baked rows are `base + s B A` requantized, the baked codes are the nearest
codes of `base + s B A` on the baked file's own grid:

| Tensor (rows) | codes equal at s = 0 | 1 | 1.5 | **2** | 2.5 | 3 |
|---|---|---|---|---|---|---|
| `blk.0.attn_output_b` (0-255) | 93.75% | 96.55% | 98.20% | **100.00%** | 97.86% | 95.25% |
| `blk.39.attn_output_b` (4000-4255) | 92.70% | 95.99% | 97.90% | **100.00%** | 97.54% | 94.58% |
| `blk.27.ffn_down_shexp` (2000-2255) | 92.15% | 95.52% | 97.70% | **100.00%** | 97.46% | 94.43% |
| `blk.1.engram_kv` (25000-25255) | 93.47% | 96.43% | 98.16% | **100.00%** | 97.90% | 95.36% |

Every code of the 256 x 8192, 2304 or 6144 weights matches at scale 2 and at no other, which
fixes the pairs' layout, the orientation of `A` and `B` and the scale: `--lora FILE:2` on the
base repository is the release's merge before its rounding. (The update is small against that
rounding: its RMS is 4.6e-4 to 6.3e-4 where the grid's rounding error is 5.8e-4 to 8.9e-4, so
the baked rows are 3.8e-4 to 5.9e-4 RMS from `base + 2 B A`, 2.5% of the weights' RMS, and a
least-squares fit of the scale on the dequantized difference gives 1.53 to 1.70, not 2.) The
adapter's `engram_kv` pair is zero on the first 20,480 of the 25,600 output rows, and those rows
are byte-identical in the two repositories, as are the routed experts and the other tensors
sampled (`ffn_down_exps` of layers 0 and 39, `ffn_gate_shexp`, `attn_output_a`). The adapter
writes its alpha as `adapter.lora_alpha`, like the Inkling-2 one, so both engines run it at
`alpha / r = 1` times the given scale. Not run: the base repository with the adapter
attached, on the weights (the tiny-model tests above cover the code path; this check covers
the real file's layout and scale).
