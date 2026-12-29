//! MAGI-2 (full, `sand-ai/MAGI-2`): how its checkpoint differs from the preview's, as read
//! from its public weight index and safetensors headers (its code is under the MAGI license and
//! was not read). [`crate::magi2::config::DitConfig::from_files`] reads the sizes, and the
//! loaders in [`crate::magi2::dit`] take both layouts:
//!
//! | preview | MAGI-2 | read as |
//! |---|---|---|
//! | `mhc_phi_fused_{attn,mlp}` `[nC, k]`, `mhc_alpha_*`, `mhc_bias_*`, `mhc_norm` | `mhc_{attn,mlp}.proj.weight` `[nm k, nC]`, `mhc_{attn,mlp}.bias` `[k]` | per-modality `proj` on the weightless RMS norm (norm weights, alphas and `1/sqrt(nC)` folded in), bias = pre, post, mixing (**inferred**) |
//! | `mlp.up_gate_proj` | `mlp.gate_up_proj` | interleaved gate / value like `swiglu7` (**inferred**, [`GateUp`](crate::magi2::config::GateUp)) |
//! | `moe_mlp.gate` `[HE, d]`, `W_gate`, `W_up` `[HE, d, de]`, `W_down` `[HE, de, d]` (`x @ W`) | `moe_mlp.router.weight` `[HE, d]`, `W_gate_up` `[HE, 2de, d]`, `W_down` `[HE, d, de]` (`W x`) | the same routing; gate / value rows interleaved (**inferred**) |
//! | `shared_expert_fc1/2`, `modality_specific_shared_expert_fc1/2` | `shared_gate_up_proj` / `shared_down_proj`, `modality_gate_up_proj` / `modality_down_proj` | renames |
//! | `split_linear` `[C, C]` | `split_linear` `[8192, 6144]` | the MoE heads are wider than the hidden size: 16 heads of 512 |
//! | 24 query heads of 128 (= hidden) | `linear_qkv` `[nm (8192 + 2 x 1024), 6144]`, `linear_g` `[nm 64, 6144]` | 64 query heads of 128 over 8 key / value heads |
//! | `attention.sinks` `[1, H]` | `[64]` | one sink per head |
//! | `post_adapter.final_norm_{video,audio}` | none | weightless RMS norm before the heads (**inferred**: weights folded in) |
//! | `pre_adapter.rope.bands` | none | the default bands (the preview's stored ones are the default) |
//!
//! Not in the checkpoint at all and taken from the preview: `route_scale` (4.9), the time
//! embedding's 64 channels, the Sinkhorn iterations, the sampler's shift. The model card gives 16
//! steps without guidance.
