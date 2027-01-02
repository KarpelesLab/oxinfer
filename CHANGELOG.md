# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.4](https://github.com/KarpelesLab/oxinfer/compare/v0.2.3...v0.2.4) - 2027-01-02

### Other

- preview and control Stable Diffusion edit dimensions and denoising
- read multi-page Unlimited OCR documents and review static SVG drawings
- Share symmetric Q4 projections over two groups of eight GB10 sessions
- Bound SNAC intermediate memory with context-aware windows and reuse encoder buffers
- Exercise planned Metal matvec fallbacks when matrix tests exceed the device limit
- Count prompt conditioning time only on the first image of a high-resolution batch
- Reject excessive SD schedules before allocating either image pass
- Keep unverified Stable Diffusion catalog options separate from loaded capabilities
- Tile NEON Gated DeltaNet updates over 16 value columns and check single-token parity
- Document SD sampler aliases, CLIP skip and high-resolution replay
- expose Stable Diffusion samplers, Hires fix and CLIP skip in the server and WASM apps
- Check two-pass RGB replay, seed wrapping, CLIP caching, cancellation and signed MCP results
- Expose SD refinements, replay settings and sampler discovery in HTTP, MCP and cluster listings
- Match Diffusers step-grid rounding and check epsilon and v trajectories
- Refine SD 1.x images at a configurable scale and CLIP depth across Rust, CLI, C and WASM
- Expose the SD sampler list and accept DPM++ and Spot's SDE spellings
- Run each SD sampler with per-image history, guided midpoint calls and cancellation
- Add stateful Stable Diffusion DPM++ 2M, Karras, SDE, UniPC, DDIM and KDPM2 solvers
- Read paired Q4_K and Q5_K scales on Metal and tune M3 Ultra row grouping
- Stage grouped Inkling IQ and NVFP4 prompt fragments on GB10
- identify spoken languages and ask Nemotron questions about recordings
- configure Whisper fallback, token controls and ZONOS3 transcription sampling
- Identify spoken languages, answer questions about audio and expose recognition settings through API and MCP
- Reduce SNAC activation copies and fuse residual passes
- Parallelize SNAC codebook search across frames and cache squared lengths
- validate isolation ranges and preserve downloads while adjusting settings
- Reuse native Q8 weights across 16 exact GB10 decode rows
- Reuse Cohere word boundary buffers across dilated convolutions
- Expose isolation controls, skip redundant audio conversions and publish WAVs directly
- Downmix WAV files in place and borrow native-rate samples for voice isolation
- choose isolation checkpoints, single-track outputs and smaller WAV formats
- trim WAVs before transcription and isolation and retain isolation results
- Borrow authorized media for local audio, OCR, segmentation and depth requests
- find speech regions, review probabilities and open clips in Transcribe
- Expose speech timestamps, probabilities and transcription-ready WAV clips in HTTP and MCP
- Catalog the standalone GigaAM speech detector with a pinned download plan
- Project only transcript classes for Cohere word alignment
- Offer scoped local prompt and expert cache management to API and MCP administrators
- Run the Cohere encoder on 128-thread Metal groups
- Pack ARM i8mm partial sums by active token pairs, halving default scratch
- Accept ordered load options and repeated LoRA settings in MCP placement and loading
- Fuse Cohere Transcribe decoder head transforms with Metal attention
- Extract GigaAM windows on demand with progress and bounded feature memory
- Precompute small FFT butterflies and skip empty Whisper filter bins
- Vectorize Kaiser audio conversion across phases and bound tables for unusual rates
- configure fixed and selectable LoRAs, prepared mixes and adapter caches
- send only the selected WAV range and estimate separation limits
- Validate Cohere Metal decoder buffers across steps and failed starts
- Benchmark native Q8 and Q4 weight loads in rows_bench
- configure speculative decoding, prompt reuse and streaming during model setup
- separate recordings into Demucs stems with one shared player and reusable WAV files
- Serve Demucs separation through HTTP and MCP with signed tracks and background jobs
- Share native BF16 projections across up to 32 GB10 sessions
- Measure warm speech-to-text passes and batches in the transcribe example
- Fuse Qwen4 hyper-connection writes and norms during Metal prefill
- Run only the Demucs networks that contribute to requested stems
- Share Qwen sparse-attention block scores across four Metal lanes
- Plan and verify individual Demucs checkpoint bags in the curated catalog
- opt into chat profiles and review logged episodes and outcomes
- Expose opt-in chat profiles and episode feedback to authorized MCP clients
- Skip one-shot GB10 expert uploads and offer prompt-only Vulkan overrides
- Use Vulkan for batched expert prompts and the CPU for expert decode on GB10
- Share the last wave of short ARM i8mm prompt jobs across the pool
- carry Chat attachments and recognized text into background drafts with review
- use UTF-8 text files and signed file IDs in Chat and Compare replies
- Fit two grouped Inkling expert blocks per GB10 SM during batched decode
- configure stored reply sampling and export constrained JSON without changing numbers
- Try a second permitted address before HTTPS delivery and send the callback in one write

## [0.2.3](https://github.com/KarpelesLab/oxinfer/compare/v0.2.2...v0.2.3) - 2027-01-02

### Added

- *(metal)* chain sampled decoding and recover broad draws on the host

### Fixed

- *(ocr)* preserve OcrSession unwind safety with the private GPU cache

### Other

- time background media jobs and page through notification and model filters
- Show how to verify a callback and recover missed media notifications
- attach text and media to stored replies and count them in follow-ups
- Find missed notifications and page through timed media jobs in HTTP and MCP
- batch recordings and resume transcription, translation, emotion and OCR jobs
- Size resolved multipart requests once and skip copying untouched uploads
- Run transcripts, translations and OCR in the background with HTTPS completion events
- stream raw text completions and retain partial answers and delayed token scores
- Keep routed GGUF experts on Vulkan and batch each layer into one submission
- Balance short ARM i8mm prompt jobs on large Linux thread pools
- carry DeepSeek V4 tasks through token counts, retries and edits and suggest conversation titles
- Read pre-split Inkling expert prompts as tensor-core fragments on GB10
- browse stored Responses inputs one page at a time and reuse prior prompts safely
- show per-job notification delivery and server callback policy across video, media and text
- List the current WAI-illustrious-SDXL v17, Hassaku XL v3.4 and AlbedoBase XL v3.1
- Load SDXL conversions saved by transformers 5: flat text encoder names and tokenizer.json
- run speech batches and voice isolation as background jobs and defer loading large clip lists
- Copy growing CUDA session caches in bounded batches on the CPU pool
- Advertise the local HTTPS callback policy without exposing private receivers
- Report HTTPS callback delivery independently of job completion
- run segmentation, depth and 3D jobs in the background and find recent media by task or status
- Defer Metal media shaders until the first operator of each family
- Skip unused warps in short GB10 IQ expert prompt tiles
- List recent background media jobs by caller, endpoint and status in HTTP and MCP
- Extend background callbacks and file results to depth, segmentation, 3D, speech and audio isolation
- Load Metal GGUF prompt kernels per format and warm mixed files on Ultra
- show pending cancellation and recover unexpired files in image batches
- reuse PNG blobs for previews and skip duplicate signed image downloads
- Measure accelerated prompt accuracy at configurable sampling intervals
- Time model loading and first-token latency in parity_bench
- queue image generations and edits and resume jobs by ID
- Run image generation and edits as key-scoped jobs with callbacks, cancellation and MCP controls
- run and resume stored text replies in the background
- Keep aligned GB10 sweeps branch-free and use three groups for 17–24 rows
- Keep server-only builds warning-free without a hub client
- coalesce streamed chat updates per frame after the first token
- give Omni spoken replies image inputs and expose Haru silence controls
- Expose background Response availability for each authenticated web client
- Compare decode logits on an explicitly selected accelerator
- List nine community Stable Diffusion checkpoints in the catalog and document running them
- Accelerate BF16, native Q8 and symmetric Q4 prompt passes on Metal Ultra
- Expose fresh-prompt logits for Ergo, Unlimited-OCR and Unlimited-SVG
- stream spoken chat transcripts and play PCM replies at the codec rate
- report spoken chat sample rate on streamed PCM and completion chunks
- request a one-time video job callback without retaining its address
- inspect the exact prompt and reply token IDs of chat requests
- Notify HTTPS receivers when video jobs and background Responses finish
- Use narrower dense GGUF grids for short prompts on M-series Ultra GPUs
- show vision models in Chat and verify Ajax-9B search and setup
- Give Ajax-9B its own catalog row and hardware recommendation
- choose the first browser tool per chat turn and retain parallel calls
- Tile low-bit Qwen4 expert pairs and down sums on GB10
- Compare last-position logits across model families in parity_bench
- reuse dense document embeddings across queries with bounded session storage
- Play speech as PCM arrives and keep a sample-accurate WAV from the stream
- Load Stable Diffusion VAEs saved with the attention names of older diffusers
- Report the serving speech model sample rate on streamed PCM chunks and completion
- Keep the active tool visible on one swipeable navigation row on phones
- Embed token arrays and document files, export packed vectors and rank structured records
- Use the uncapped reply rate for elapsed times in routing previews
- Specialize Vulkan projections for resident GGUF formats and reuse the compiled pipelines
- Preview new chat routing on demand from a loaded model in Cluster
- Set image token budgets per message and bound Clef record processing
- Preview fresh request routing with live queues, session counts and finish estimates in the API, CLI and MCP
- Fetch LoRAs from CivitAI by model and version and share the API key across a cluster
- *(metal)* prune filtered token draws using per-block maxima
- Run Glimmer Q8_0 and Q4_K with up to 32 independent GB10 sessions
- Use GB10 tensor cores for up to 32 Q8_0 decode rows
- Replay image runs with original inputs and compare individual batch members
- Reorder, mix and export transparent Qwen image layers in the browser
- Build a focused local placement view without copying the catalog or advancing the cluster sequence
- Draw and refine image edit masks locally with pointer, touch and keyboard controls
- Inspect paged token ranges and complete exact ID sequences without re-encoding
- Share three-plane Q4_K, Q5_K and IQ4_XS projections on GB10
- Share immutable peer announcements across concurrent route and replica lookups
- Show session rates and manage individual model replicas on the Cluster page
- Benchmark seeded sampling and compare chain output at each prompt depth
- Compare two streamed chat replies with shared media and independent controls
- Exercise full request planning with both Glimmer GPU replicas and legacy telemetry
- Expose per-model session capacity, queues, replica status and VRAM for each cluster member
- Prefer a ready GPU over a close queue estimate for new chat requests
- Identify the serving host and support page-only API keys in the web UI
- Start cached chat replicas on idle GPUs after two seconds of sustained queueing
- Load ExLlamaV3 EXL3 exports of Muse Glimmer by decoding to bf16
- Inspect per-token scores and alternatives in chat and raw completions
- Use recent per-reply decode rates for cluster placement and queued transfers
- Show cache reuse and device fallbacks in Status and contain wide tables on phones
- Show prompt reuse, token limits and device memory fallback on chat replies
- Compare catalog checkpoints and load precisions side by side with estimates for this machine
- Support Back and Forward between native tools and keep catalog filters in the current tab
- Time GGUF weight uploads separately from resident device products and document layout costs
- Switch between the old and revised chat locally with exact media and tool history
- Open segmented objects and backgrounds in an inpainting model with their original image
- Coalesce Vulkan weight uploads and restore interleaved rows in parallel before locking the queue
- Send image, video and audio results directly to compatible tools without another upload
- Expand a shared Q4_K or Q5_K header once in SIMD for AVX-512 token pairs
- Preserve video drafts, replay exact jobs and follow background progress without redundant streams
- Return reproducible video seeds and worker details through HTTP, MCP and cluster jobs
- Read seven packed IQ1, IQ2 and IQ3 GGUF formats directly in Vulkan matmuls
- Coalesce partial sums on short CUDA int8 prompt tiles
- Unpack pairs of AVX-512 K-quant headers together and reuse interleaved row scratch
- Detect i8mm at runtime on aarch64 Linux GNU builds
- Prefetch the next attention keys in Cohere’s CUDA encoder on GB10
- Keep Japanese and Chinese Cohere streaming deltas free of extra spaces
- Share aligned dense GGUF projections across 32 exact sessions on GB10
- Benchmark long prompts in bounded CPU chunks with cumulative hashes
- Reduce Q4_K and Q5_K decode products four sub-blocks at a time with AVX-VNNI
- Specialize the eight-way Qwen4 packed hyper-connection transform on Metal
- Check the chat draft against the model context with full text history and tools
- Support count-only tokenization through HTTP and MCP without building token arrays
- Include the English Distil-Whisper checkpoint in speech option discovery
- Stream transcripts, expose decoder controls and review searchable timings with local subtitle export
- Advertise the available transcription head, styles, word aligner and GigaAM lookahead across the cluster and MCP
- Use GB10 tensor cores for exact concurrent Q4_K, Q5_K and IQ4_XS projections
- Reuse GGUF decode scratch and share AVX-VNNI corrections across four rows
- Guard Qwen4 packed GPU transforms at hyper-connection stream boundaries
- Unpack four Q4_K and Q5_K values per aligned Vulkan word and benchmark resident projections
- Pass text between native tools and keep OCR and transcription jobs available during navigation
- Cancel stale microphone, voice list and temporary file requests across the audio tools
- Measure greedy generation after each prompt and verify full logit hashes
- Decode native Q4 and Q8 in four-row tiles on AVX-VNNI and batch Q4 scales on AVX2
- Reduce Stream-K tail overhead for CUDA half-precision GEMMs
- Quantize ARM routed tokens once and recycle prompt activation buffers across layers
- Open external model routes and guide local Fermion, SkyCUA and Joi setup
- Use signed two-token AVX-VNNI panels for short routed expert groups
- Chain Unlimited-SVG decoding on the device when no guide is needed
- Keep SAM and CLIP feed-forward activations on Metal
- Parallelize large staged Vulkan prompt transfers outside the device queue lock
- Read Cohere BF16 gate and up weights in coalesced vectors on GB10
- Compare recent images and recover prompts, LoRAs and signed outputs within a tab
- Transpose AVX-VNNI prompt inputs and partial output tiles with AVX2
- Run Unlimited-SVG prompts and decoder steps on the GPU
- Share mixed GGUF weights across sixteen exact sessions on GB10
- Keep a late image decode from replacing a newer edit or undoing Clear
- Share CPU input packing and pool scheduling between routed gate and up projections
- Support copying results and setup commands on LAN HTTP pages
- Benchmark grouped GGUF prompts and native quantization with reproducible output hashes
- Retry Windows cluster-state replacement when a reader briefly holds the file
- Preview pasted and dropped chat media, defer reads and check model compatibility
- Reuse packed Q4_K and Q5_K codes between GB10 prompt steps
- Enable 256-bit AVX-VNNI prompt GEMM on x86 CPUs without AVX-512
- Use signed activations and compact VNNI panels for one to four routed tokens
- Size Cohere Metal attention scratch by head width
- Schedule expensive IQ2 format compilers early on large GB10 hosts
- Benchmark warm prompt passes and hidden-state checksums on named devices
- Use the same engine option interface for cache and device in split tests
- Pack mapped GGUF rows straight into ARM SMMLA tiles for K and IQ formats
- Share ARM Q4_K and Q5_K code expansion across decode, prefill and dequantization
- Continue image and speech requests across tool changes and pause hidden audio
- Subsample Cohere mel features on Metal
- Build Cohere cross-attention caches directly on Metal
- Tune chat concurrency, prefill, streaming and memory from model setup
- Overlap Metal value loads in Cohere decoder attention
- Report session capacity, active batch limits and server defaults alongside measured throughput
- Start split and whole chat comparisons with equally cold disk caches
- Separate CUDA speech timing stages and test decoder failure recovery
- Load secondary web tools on demand and cancel abandoned file navigation
- Bound streaming reply nodes and render completed Markdown as inert Vue elements
- Prefer loaded workers over catalog estimates across model discovery and web pickers
- Use scalar quantization rounding in the activation-plane and boundary oracles
- Open saved files in compatible local and cluster tools without resending the media
- Interleave ARM SDOT prompt scales with four-way NEON stores
- Keep Q5_K expert banks in file order under automatic CPU repacking
- Vectorize ARM SMMLA scale packing and prompt result stores
- Interleave Q5_K on ARM and expand K-quant weight tiles straight to float
- Count locked CUDA weights when budgeting later model and KV allocations
- Apply rustfmt to the MinGW rounding branch
- Pack short routed VNNI inputs in two lanes at quantization time
- Ship the lighter model picker and refreshed native controls
- Keep MinGW tie correction intact under optimized scalar code generation
- Pack one- and two-token expert groups into AVX-512 VNNI pairs
- Match quantization ties and fused references under MinGW without relaxing bit comparisons
- Snapshot embedded UI assets in Cargo's build directory for tests and rustdoc
- Close quantized file mappings before removing the Windows test directory
- Index member snapshots and reuse memory totals for full catalog placement
- Keep Cohere subsampling and encoder inputs on CUDA
- Project Cohere cross-attention caches directly on CUDA
- Poll cluster model controls without planning a load for every checkpoint
- Edit or retry native turns with their media and show per-reply timing
- Run greedy Cohere Transcribe 2 decoder groups on CUDA
- Batch sixteen MiniCPM5 sessions on M3 and GB10 and widen M3 attention batches
- unpack GGUF Q5 high bits four at a time
- Keep the workspace in reach on phones with folding model controls and compact navigation
- wrap long session prompts without duplicating their start offsets
- Pack interleaved Q4_K and Q6_K directly into ARM SDOT and SMMLA prompt tiles
- Find tools by task, model and node and switch between a model’s capabilities
- Interleave CPU GGUF weights four bytes at a time without a byte map
- Keep public voice, control and context requirements with cluster capabilities
- Preview curated operations before loading aliased models in HTTP, MCP and the web UI

## [0.2.2](https://github.com/KarpelesLab/oxinfer/compare/v0.2.1...v0.2.2) - 2027-01-01

### Added

- *(minicpmo)* encode whole images with the native 5.5 vision GGUF

### Other

- Ask Small to describe sounds and voices for captions without a question
- Clarify Small server threads, exact mode and native audio sample rate
- Exercise Small speech, sound, history and access through MCP and HTTP on a tiny bundle
- Stop cancelled Small batches and validate sound, chat and translation options before loading
- Refresh embedded catalog and voice controls
- Document ZONOS3-Small hardware requirements, voices and multimodal requests
- Plan and verify every Small component when selecting a backbone by filename
- Check ZONOS3-Small CPU logits against the upstream PyTorch reference offline
- Check for disconnected clients during ZONOS3-Small generation and audio encoding
- Refresh embedded web UI for ZONOS3-Small
- Serve speech, sound, transcription, translation and audio chat from one ZONOS3-Small lease
- Fuse GGUF unpacking with ZONOS3-Small's f32 decode products on AVX-512
- Quantize ZONOS3-Small's latent decode input once for all selected experts
- Catalog ZONOS3-Small Q4 and Q8 and route local speech, sound and audio questions from the CLI
- Generate speech and sound, transcribe, translate and answer audio questions with ZONOS3-Small
- Encode ZONOS3-Small voice references and user audio as model rows
- Run the ZONOS3-Small hybrid MoE backbone from memory-mapped GGUF on CPU
- Resolve and inventory complete ZONOS3-Small GGUF bundles per quantization
- Use distinct files for the two mapped SD LoRAs in the tiled merge test
- Move the lockfile off yanked serde and pin-project-lite patches
- Describe the CUDA and Metal image passes controlled by the C API
- Help users choose an Ajax bundle and identify supported GPTQ checkpoints
- Transfer staged Vulkan recurrent states directly to alternating host pages
- Prefetch native Q8 blocks in the 512-row GB10 prompt tile
- Warm selected Stable Diffusion blends at load within the host cache and server budgets
- Handle proxy buffering uniformly for depth maps, masks and other signed media
- Revert "Keep packed MLX8 opt-in during verification of narrow Metal prompt projections"
- Preserve signed image references for chunked JSON and buffered worker events
- Reject unsupported Ajax chat and media before loading and expose choice limits
- Let Linux checkpoint readers and quantization workers fault their output pages in parallel
- Use Arm BF16 narrowing in the host MLX8 reader
- Prefetch native Q4 scales and unpack pairs as halves in GB10 CUDA prompt tiles
- Keep Metal MLX8 verification on exact four-token sweeps
- Quantize BF16 and F32 weights to Q4 and Q8 with AArch64 NEON
- Keep packed MLX8 opt-in during verification of narrow Metal prompt projections
- Match BF16 reductions for packed MLX8 CPU checks and Metal prompts
- Keep quantized CUDA prompts on device with live LoRA adapters
- Budget Ajax MLX for the selected Metal path and include the GPTQ repack at peak
- Refresh the embedded decisions view with polling fix
- Convert GPTQ scales in the parallel repack and fault output pages on demand
- Keep Qwen3.5 MLX 8-bit projections packed on early Metal GPUs
- Bundle Ajax Router controls in the native web interface
- Guide Ajax tool and thinking decisions in the web UI and API docs
- Score choices with Ajax Router and the pinned Jeff v1.3 backbone
- Reuse Vulkan descriptor sets across decode steps in the same session
- Recommend Vulkan plans for dense Ajax and record paired adapter measurements
- Name adapter layouts consistently with their low-rank, Hadamard and Kronecker updates
- Apply stacked runtime LoRA in whole Vulkan decode steps with live per-adapter strengths
- Reuse LoRA factors across eight GB10 prompt rows at a time
- Document Ajax model IDs, offline layouts and adapter checks
- Account for Ajax expansions and companion weights when admitting a model to the server
- Report BF16 for Qwen models expanded from all-eight-bit MLX projections
- Budget Ajax MLX for measured M3 peak memory and expanded projections
- List the two MLX and mixed GPTQ editions alongside both Ajax GGUF sizes
- Respect folded RMSNorm, mixed-width projections and vision in MLX Qwen3.5
- Resolve standalone safetensors draft heads in CLI, server and library
- Rebuild the embedded Image Studio with SDXL conditioning controls
- Offer SDXL framing controls in Image Studio and load both encoders in wasm
- Condition SDXL images and edits on per-request original, crop and target pairs
- Load MLX language LoRAs with native scale, dense, embedding and switch factors
- Load symmetric groupwise compressed-tensors GPTQ as native Q4 and retain uncompressed layers
- Project narrowing SD shortcuts before reusing CPU activation buffers
- Load Ajax-9B with its required agent adapter and share complete download plans across CLI and server
- Apply dense, factored and convolutional LoKr adapters without expanding the Kronecker product
- Unpack pairs of IQ expert blocks into GB10 half GEMM tiles
- Prefetch wide Qwen4 Q8_0 projection operands on GB10
- Merge LyCORIS LoHa and Tucker LoCon adapters in tiles for fixed and selectable SD
- Decode authenticated image file IDs in place and inline only for remote workers
- Describe CPU Stable Diffusion paths and record SD-Turbo timing and memory checks
- Reuse consumed VAE and UNet frames for CPU GroupNorm and SiLU
- Read upsampled UNet and VAE pixels inside convolution panels
- Evaluate SD GELU polynomials in batches while retaining the f64 exponential
- Fuse the Q8_0 projection and four-stream read in Qwen4 CUDA prompts on GB10
- Reuse empty SD conditioning and offer opt-in bounded prompt caching per CLIP encoder
- Save generated PNGs directly for local image file references
- Move UNet activations onto the skip stack after their final down-path use
- Normalize SD layers in groups of independent rows directly into the output
- Share CPU inputs for UNet and VAE attention projections
- Honor --num-images for Stable Diffusion batches and number CLI images consistently
- Use stream-ordered CUDA frame allocations for convolutional VAEs
- Keep UNet cross-attention projections bound to their prompt across cache eviction
- Write PNG scanlines directly into one exactly sized IDAT buffer
- Make room for SDXL adapter switches by evicting inactive CUDA copies under memory pressure
- Share CPU CLIP projections and apply their biases in the matmul jobs
- Parallelize exact CLIP GELU and QuickGELU on long activations
- Skip zero residual weight products in CUDA diffusion GEMMs after an exact fit check
- Skip unused SD graph uploads when a backend has no whole-pass session
- Use the four-step LCM sampler for browser LCM-LoRA presets and offer it per request
- Support latent consistency sampling for LCM-LoRA in SD, CLI, C, HTTP and MCP
- Bound SD convolution row scratch on wide images
- Rebuild the native bundle with shared Image Studio changes
- Expose named Euler samplers, Compel and per-call instruction guidance in wasm
- Reuse CUDA UNet and CLIP workspaces across selectable SD adapter blends
- Read large SD 1x1 projection inputs without a frame-sized pack
- Expose sampler controls and resolved image settings in native Image Studio
- Apply per-request SD samplers and instruction guidance and report replay settings in HTTP and MCP
- Run SD 1.5 as a whole CUDA pass with 160-channel flash attention
- Use four-pixel NEON tiles for large SD convolutions
- Tile RGB and latent input convolutions over output channels
- Count cached SD matrices against the model budget and reclaim idle blends before unloading
- Size the Metal LAMQ test arena from its padded offsets and bind unused strengths safely
- Apply direct SD convolutions to stride-two downsamplers
- Rebuild embedded Image Studio for adapter controls
- Support per-image SD LoRAs in wasm and reclaim evicted WebGPU weights
- Specialize the split bf16 GEMM for CUDA UNet and encoder passes
- Keep RGB convolution scratch local on SIMD CPUs
- Bound the selectable SD cache by changed matrix bytes as well as blend count
- Use direct 3x3 SD convolution on AVX2 with FMA
- Normalize SD activations directly into the next frame
- Bound CUDA UNet activation storage across resolutions by planning tensor lifetimes
- Merge DoRA magnitudes and load standalone PEFT adapter folders for Stable Diffusion
- Keep MAGI CUDA filters model-local and VAE cache keys stable across moves
- Run Stable Diffusion UNet and VAE passes on SIMD-group Metal devices
- Run large SD 3x3 convolutions directly on AVX-512
- Keep aligned SD VAE attention on CUDA with bounded score storage
- Merge SD adapters and convert FP16 checkpoints a tile at a time
- Keep CLIP and T5 text passes on SIMD-group Metal devices
- Improve input reuse in CUDA VAE convolutions and group normalization
- Select registered SD adapters and generate or edit batches through the C API
- Index cluster and peer inventories by model, alias and preset source
- Encode prompts, source images and masks once per Stable Diffusion batch
- Validate SD LoRA matrix sizes before resolving and applying patches
- Run SD CLIP text encoders in a single CUDA pass
- Widen SD half weights by slice on aligned and unaligned input
- Load unpatched f32 and bf16 diffusion weights directly into the final layout
- Accumulate four keys per scalar attention pass without changing rounding
- Document fixed and selectable adapters and add a repeatable SD switching benchmark
- Reject LoRA requests before automatic repository admission
- Route image requests only to nodes advertising every selected LoRA
- List registered image adapters across peers and cluster members
- Test adapter selection across MCP generation and signed-file edits
- Discover and select Stable Diffusion LoRAs through MCP
- Keep CUDA VAE filters with their SD or FLUX model
- Select and scale registered LoRAs for each web image request
- Register SD adapters and apply ordered per-request blends across image, edit and stream responses
- Read rank-stabilized SD LoRAs and match PEFT patterns once per file
- Select and cache SD LoRA blends while sharing unchanged layers and device weights
- Tile SD LoRA merges across SIMD rows and reuse worker scratch
- Hide empty SkyCUA action fields while preserving zero-valued arguments
- Document SkyCUA setup, signed screenshots and reviewed multi-step proposals
- Review SkyCUA action proposals on screenshots in the web UI
- Serve SkyCUA action proposals via a local policy from the CLI, API, peers and MCP
- Catalog SkyCUA-27B as a screenshot action policy with a separate Qwen backbone
- Fix a CUDA race between recurrent state initialization and prompt uploads
- Advertise MCP file tools and media references only when the caller can use them
- Gate panorama export on media decoding and keep depth fixtures on CPU
- Direct OmniGen2 visual questions to the separate cached mllm chat alias
- Rebuild native bundle with multi-clip references and video capability controls
- Preserve the loaded chat modalities when a decision head is attached
- Serve BAGEL interleaved text and image chat with streaming and native token accounting
- Refresh embedded native web UI for signed files and model controls
- Report loaded audio and video inputs by checkpoint and expose LTX retakes to MCP
- Export HunyuanWorld meshes, viewers and radial distances from uploaded panoramas over HTTP and MCP
- Serve MAGI-2-preview as cancellable audio-video jobs and discover its actual cached components
- Include owner-scoped forwarded jobs in paginated video listings
- Route video jobs, event streams and owner-only controls over cluster links
- Document signed media handoff, cluster behavior and model-specific endpoints
- Advertise file limits to agents and restrict active download types on the web origin
- Serve JEV and GEV decisions and share the calibrated head across pooled sessions
- Check owner-scoped Janus image references across a reverse cluster link
- Run MCP generation and multipart editing through signed outputs on a local tiny CPU fixture
- Pass Nemotron image guidance, layout and source prompts through the media adapter
- Check typed file inputs, signed masks, streamed audio and rollback on a full store
- Serve native Janus multi-turn vision and text chat on the image model load
- Expose signed file transfers, reference media results and native model actions through MCP
- Resolve temporary media before dispatch and return signed references for generated files and streams
- Wire configured Qwen ControlNet and FLUX control, img2img and mask inputs into media routes
- Accept uploaded voice references for native speech synthesis, batches and streams
- Exercise owner checks and signed file transfers on direct, reverse and two-hop links
- Reserve, sign and relay temporary uploads and downloads over cluster links
- Explain when CUDA uses DFloat11 and document CPU and decoder measurements
- Cache boundary-aware DFloat11 lookups and prefetch CUDA BF16 fractions
- Check Vulkan cache size and heap budget before allocating a whole session
- Use lossless BF16 compression selectively to avoid CUDA layer splits
- Decode and verify DFloat11 checkpoints across CPU workers
- Describe supported Vulkan decode plans in the advisor, placement and documentation
- Choose Vulkan whole-token decode automatically and isolate optional pipeline failures
- Count the CUDA decompression workspace once per plan across verification rows
- Bound competing key-store test writes so Windows cannot starve the CLI writer
- *(minicpmo)* pack audio attention keys and values once per CPU layer
- Count MiniCPM-o media without loading encoders and preserve image budgets in Responses history
- Reuse GB10 expert weights across MiniCPM-o decode sessions
- Reject duplicate source tensors before DFloat11 packing renames them
- Reuse MCP image IDs in vision conversations, token counts and video frame inputs
- Support f16 KV in Vulkan whole steps with paired storage and f32 attention
- Honor --kv-cache in Gemma and Glimmer CLI runs without prompt caching
- Batch up to 16 exact resident Qwen3.5 MoE rows on GB10
- Align DFloat11 encoder jobs at 64 bytes and look up two pairs at a time
- Bound sliding KV and score buffers by each Vulkan layer's attention window
- Scope the MiniCPM-o hub constant and avoid a Windows-only unused mut in music
- Reduce Qwen3.5 Vulkan recurrent state readback with direct mapping and parallel copies
- *(metal)* share Q8_0 input loads on M3 for 2048-wide models
- *(metal)* keep partial Qwen batches on as few matrix tiles as possible
- Run dense Qwen3.5 Gated DeltaNet on Vulkan with recoverable session state
- Expose per-image detail settings through chat, MCP and the native web UI
- Encode optional MiniCPM-o detail slices on a shared M-RoPE canvas
- Reduce four 256-wide Q8_0 rows together for single-column VNNI decode
- Support Gemma 4 per-layer inputs and shared KV layers in Vulkan whole steps
- Accelerate partial F16 tiles on Vulkan including MiniCPM-o vision projections
- Fuse GB10 Q4_K expert gates and round directly into grouped int8 prompts
- *(metal)* batch up to sixteen Qwen3.5 MoE sessions on exact plans
- Run eligible Vulkan decoder graphs in one submission with session KV reuse
- *(metal)* save a Glimmer matrix tile on partial multi-pass batches
- Share the ordered VNNI reduction across split Q3_K, Q6_K and IQ4_XS rows
- Prefetch wide Q4_K and Q5_K rows in multi-column VNNI products
- run AtomicChat 5.5 GGUF with local image, audio and frame inputs
- Retain MiniCPM-o convolution context in trailing chunks and check audio embeddings
- *(minicpmo)* check the released vision sidecar against reference projections
- load published groups and pack, verify or restore native safetensors
- Load MiniCPM-o 5.5 Whisper GGUF and encode audio into text embeddings
- Use the CPU pool to encode CUDA DFloat11 uploads
- Encode large DFloat11 tensors in parallel on a supplied CPU pool
- *(metal)* fuse paired GGUF expert projections during prefill
- Pair sequential Q4_K and Q5_K row streams for one-column VNNI decode
- Cache DFloat11 code lookups and reconstruct aligned CUDA words
- *(metal)* split Qwen4 logits on the host pool from five sessions
- Use wider CUDA GEMM tiles for long GB10 BF16 expert prompts
- Write two DFloat11 codes at once and count common exponents independently
- Store BF16 projections as DFloat11 on CUDA with an opt-in lossless decoder
- Accept unused DFloat11 EOF slots inherited from the preceding LUT
- Decode common DFloat11 exponents four at a time
- *(metal)* tune exact Qwen4 Q8_0 projections above eight rows
- Encode and validate lossless DFloat11 BF16 streams on the host
- *(metal)* reuse short exact Q5_K matvecs for wide Qwen4 steps
- Reduce Q4_K and Q5_K activation columns in pairs on AVX-512 VNNI
- connect GroovaMusic Producer to a local CUDA research runtime
- Reuse native BF16 expert rows across CUDA sessions on GB10
- *(metal)* run Glimmer NVFP4 batches of nine to sixteen in one pass
- read packed GGUF matrices for prefill and generation
- *(metal)* batch up to sixteen Qwen4 sessions on exact plans
- Decode partial groups of 32-weight GGUF blocks with AVX-512 VNNI
- accelerate resident decode matmuls with a packed-weight GEMV shader
- select the accelerator explicitly and skip unsupported uploads

## [0.2.1](https://github.com/KarpelesLab/oxinfer/compare/v0.2.0...v0.2.1) - 2026-12-31

### Added

- *(server)* share checkpoint capabilities across model lists, aliases, cluster and MCP
- *(images)* serve Qwen-Image-Layered and return ordered RGBA layers through MCP
- *(web)* connect decisions, reports and supporting components in the native UI
- *(mcp)* edit and inspect recent images by caller-scoped image ID
- *(mcp)* compact model pages with shared actions and unambiguous node names
- *(qwen-image)* run Pottokao Heretic GGUF with the 2.1 transformer and verify both sources
- *(bench)* compare Gemma and Qwen GPU decoding directly with reference logits

### Fixed

- *(advisor)* preserve the published numeric values of Cap variants
- *(web)* wait for role before opening admin views and contain the keys table on mobile
- *(cache)* preserve GigaAM CDN IDs and admit only complete local checkpoints
- *(web)* keep decision-only models out of OpenCode chat configuration
- *(web)* route model selection to matching tools and refresh the native UI
- *(discovery)* use text and image-input consistently for live models and catalog filters
- *(cli)* explain missing vision projectors on direct GGUF image and video input

### Other

- *(web)* ship the updated transcription and emotion views
- *(catalog)* allow bare IDs for composed Qwen Image GGUF pipelines
- Flow matching: keep one-step samplers finite with a terminal shift
- *(mcp)* exercise image ownership across admin and user credentials
- report exact seeds, step counts, timings and worker for each output
- Carry image capabilities from cached pipelines through cluster and MCP discovery
- *(cache)* use one pipeline manifest for download, repair and offline readiness
- Keep catalog load options on pasted specs and show each cached checkpoint’s size
- Separate supporting components from inference IDs and expose the local cache to MCP admins
- Recheck cached Qwen-Image pipeline files during MCP discovery
- preserve interleaved image rotary sections for Qwen3-VL
- Look up MXFP4 block scales in the AVX2 GGUF fallback
- Reuse MiniCPM5 routed expert weights across GB10 sessions
- Reuse Q4_K weights across sixteen independent Glimmer sessions on GB10
- Catalog HauhauCS Qwen3.5 2B and 9B Aggressive GGUFs with vision and the original 2B
- Extract all eight Q4_0 and IQ4_NL scales from two AVX-512 loads
- Share a cache snapshot across MCP model IDs and distinguish checkpoint bytes from folder totals
- Use fixed-size blocks in the AVX-512 prefill rounding test
- Compute ordered activation sums in 16 independent AVX-512 lanes
- Skip unused activation sums in mixed AVX-512 prefill batches
- Score Qwen4 pooled keys with eight lanes per key on GB10
- Share exact ties-away rounding in AVX-512 int8 prefill packing
- Select complete cached GGUF variants and report their sizes per cluster member
- Transpose AVX-512 int8 prefill outputs in 16-row tiles
- Share Q8_0 weight tiles across up to 32 independent rows on GB10
- Share Glimmer NVFP4 weights over up to 16 single-plane rows on GB10
- Pack AVX2 and AVX-512 activations in groups of four blocks
- *(metal)* prepare Nano command buffers during device work
- Batch AVX-512 Q4 weight scales and mask NaNs on byte conversion
- Extract Q8_0 scales and codes together from five AVX-512 loads
- Share GGUF cache scans across quants within a catalog request
- Run up to 32 independent Qwen4 sessions per exact GB10 plan step
- *(metal)* use narrower NVFP4 prompt tiles for Glimmer
- Resolve large BPE merge lists on the existing compute pool
- Batch cache verification records and check file identity before saving
- *(metal)* choose Nano prompt products by occupied expert groups
- Reduce four dense AVX-512 row products in parallel
- Compare selectable GGUF files in web setup and MCP from one hub listing
- Allow five resident blocks for Qwen4's GB10 expert down projection
- Share AVX-512 NVFP4 inputs for paired decode rows
- *(metal)* group Mistral 5 sparse index projections across sessions
- *(cuda)* reuse MXFP4 tiles across partial nine- to fifteen-row groups
- Pack exact AVX-512 four-product dots before scaling Q4_K and Q5_K
- Verify cached model files from the web UI and MCP without replacing weights
- Pair MXFP4 weights inside AVX-512 lanes for ordered expert dots
- *(cuda)* read aligned dense BF16 inputs directly on GB10
- Release cached GGUF tokenizer settings with the last live tokenizer
- *(metal)* reuse BF16 weights across exact SIMD-group decode tiles
- Reduce paired VNNI Q4 and Q8 rows together in AVX-512 registers
- *(cuda)* score short Nano groups and selected tails on GB10
- Flag same-size weight revisions and distinguish partial files in download plans
- Share live GGUF tokenizer tables across aliases and matching quantizations
- *(metal)* batch Mistral 5 attention over independent session caches
- Transpose packed BF16 pairs and prefetch short AVX-512 prompt tiles
- Load scaled Muse Glimmer NVFP4 GGUF matrices and catalog the CHiPS edition
- *(cuda)* fetch four input groups per single-token Nano expert iteration
- *(metal)* project all eight Mistral 5 session heads in one pass
- Catalog Kujirachan CHiPS Abliterated V2 Glimmer GGUFs and check all 16 file selectors

## [0.2.0](https://github.com/KarpelesLab/oxinfer/compare/v0.1.0...v0.2.0) - 2026-12-31

### Added

- *(cuda)* run streamed Glimmer prompts and batched sessions on mapped units
- *(catalog)* add Enpitsu JA and its Unbound base to Muse Glimmer
- *(glimmer)* load Ora 1.9 bpw root weights and budget for expanded projections
- *(schema)* constrain JSON tuples with prefixItems and closed array tails
- *(server)* accept Anthropic structured outputs and reasoning effort
- *(server)* page through the input items of a stored response
- *(server)* continue, retrieve and delete explicitly stored Responses
- *(world)* embed GLB scenes in an interactive offline WebGL viewer
- *(server)* serve all four HunyuanWorld panorama adapters on the image routes
- *(advisor)* list HunyuanWorld panorama and inpainting capabilities
- *(metal)* run FLUX and HunyuanWorld passes on SIMD-group GPUs
- *(world)* offer wrapped RealESRGAN 2x upscaling before scene extraction
- *(world)* upscale panoramas with native RealESRGAN x2plus and wrapped RGB boundaries
- *(cuda)* keep HunyuanWorld attention adapters on device in FLUX passes
- *(cli)* generate HunyuanWorld panoramas and export layered GLB and PLY scenes
- *(world)* segment labelled objects and compose occlusion-aware scene layers
- *(flux)* denoise and decode HunyuanWorld panoramas with wrapped PanoDiT and PanoInpaint conditioning
- *(world)* resolve Tencent adapters and align 12 depth views on the sphere
- *(flux)* validate HunyuanWorld panorama adapter shapes before loading the base
- *(flux)* project perspective views and masks for HunyuanWorld PanoDiT
- *(tools)* time Mistral 5 through the first greedy token and skip zero-step rewinds
- *(lamq)* report cold expert traffic by phase and count warm GPU prompt hits
- *(nemotron)* run ShimQuant GGUF matrices on the CPU with padded activations
- *(tools)* trace every Mistral 5 prompt hidden row and device weight lock
- *(cuda)* support exact Mistral 5 GDP prompt scans over unified memory
- *(server)* serve stateless OpenAI Responses with streaming and function replay
- *(metal)* run mixed nvfp4r LookAtMyQuant prompt experts on device
- *(metal)* preload split LookAtMyQuant experts and route entirely on device
- *(cuda)* run Mistral 5 sparse prompt attention over host KV pages

### Fixed

- *(qwen4)* keep serial logits copies on Metal and in small groups
- *(cuda)* honor host prompt selection for mapped Glimmer weights
- *(metal)* keep kernel-local pragmas out of format libraries
- *(glimmer)* show one consistent estimate on low-memory Ora loads
- *(catalog)* distinguish text and vision editions within a model family
- *(cuda)* compile native row products on Turing without Ampere instructions
- *(cuda)* guard direct row products against unaligned float4 inputs
- *(metal)* include packed code readers in every GGUF shader library
- *(metal)* release replaced staging buffers and keep prior storage on resize failure
- *(ios)* limit mapped expert offsets and Whisper test helper to macOS
- *(metal)* narrow mixed nvfp4r prompt projections with the pack grid
- *(cuda)* check host page access on the backend running each operation
- *(cluster)* forward conversation dates on counts without changing routes
- *(server)* include lazily uploaded world models in GPU eviction
- *(world)* preserve distant skies with bounded depth predictions and far-plane rendering
- *(world)* plan the CLIPSeg BPE files and MoGe archive for offline use
- *(world)* cover GLB mask and depth cuts with a removable panoramic backdrop
- *(world)* guard layer exports against overwriting masks and other outputs
- *(world)* isolate Fill weights, protect scene inputs and skip empty mesh layers
- *(build)* compile device KV views only for CUDA, Metal and tests
- *(cuda)* account for locked file pages absent from Linux unevictable counters
- *(lora)* preserve per-session rounding for packed Qwen4 ARM adapters
- *(hf)* explain missing Qwen-Image-3.5 weights on offline cache misses
- *(cuda)* reserve Mistral 5 prelocks for eligible experts and honor memory caps
- *(cpu)* handle grouped int8 projections with no live input rows
- *(lamq)* assign complete rows to CUDA warps and Metal SIMD groups
- *(cpu)* keep mixed BF16 projections exact in wide decode batches
- *(cuda)* keep GGUF expert uploads on pinned staging memory
- *(hf)* explain the local checkpoint requirement for Qwen-Image-3.5
- *(metal)* complete pending expert reads before waiting in the LookAtMyQuant profiler

### Other

- Report prompt reuse, snapshot restore time and checkpoint size per model load
- Expose paged local prompt and expert cache counters to MCP administrators
- Share each AVX-512 value load across up to six attention rows
- Index prompt snapshots by path and fingerprint for linear status scans
- Reuse the AVX-512 packed transpose for attention key tiles and separate full tiles
- Share the prompt cache index across session forks until it changes
- Score up to three shared attention heads per AVX-512 group and align key tasks
- Compare prompt prefixes in blocks and reuse the session match across scheduling
- Pack VNNI activation planes four tokens at a time and transpose their packed words
- Keep LongCat clip checks and H3 frame tests clean on Rust 1.100
- Find served MCP models by observed features, context limit and video pipeline
- Convert H3 video to RGB8 clip by clip and bypass stitching for single tiles
- Specialize VNNI 32-weight blocks and share packed inputs across GGML row pairs
- *(cuda)* share Qwen4 expert gate and up weights in shorter GB10 strips
- Build web cache status from a single inventory and skip work on non-GGUF shards
- Release H3 and LTX weight mappings at unload and share monolithic LTX files
- *(cuda)* spread narrow Qwen4 projections over more GB10 blocks
- *(metal)* unpack Nano MXFP4 step weights directly and reuse prompt weights
- Share VNNI activations across Q8_0 and MXFP4 rows and sum adjacent products in registers
- Transpose NVFP4 block sums across paired VNNI rows
- *(cuda)* prefetch GB10 BF16 prompt tiles into registers
- Reuse bounded H3 and LTX conditioning across repeated server jobs
- Pair Q2_K products and offsets and prefetch both VNNI streams ahead
- *(metal)* share NVFP4 activation scales and rounded quotients across lanes
- Encode local video, frame folders and optional soundtracks as H3LT
- *(cuda)* prefetch routed weights and handle 16-row prompt tiles on GB10
- Normalize H3 reference frames inside each encoder tile
- Pair VNNI scaled row products and run eight-column grid decodes together
- Move sampled video frames into the clip and copy only repeated indices
- *(metal)* preserve Q6_K quarter sums in batched SIMD-group projections
- Start the chosen accelerator on first H3 or LTX load and scope CPU aliases
- Offer TAEH3 for H3 text, keyframe and reference video pipelines
- *(metal)* load short NVFP4 prompt tiles directly into SIMD-group matrices
- Share VNNI activations across paired IQ1, IQ2 and IQ3 rows
- *(cuda)* interleave Qwen4 expert down projections across GB10 sessions
- Transpose AVX-512 BF16 output tiles and reuse weights for up to twelve tokens
- Render saved MiniMax-H3 video and audio with standalone VAEs
- Reuse AVX2 inputs across six in-place MXFP4 rows
- Add a streaming TAEH3 video autoencoder for CPU and CUDA
- Sum eight x86 attention scores together and keep wider value rows in registers
- *(cuda)* share packed MXFP4 weights across sixteen expert rows on GB10
- Release uploaded media after staging and avoid copying large HTTP bodies
- Share float prompt weights across six AVX-512 panels and transpose output tiles
- *(metal)* process Glimmer NVFP4 step chunks in pairs
- Match web video controls and MCP discovery to each local or cluster pipeline
- Limit register spills in multi-plane VNNI prompt products
- *(metal)* batch Qwen4 hyper-connection reads on Q8_0 matrix tiles
- Serve LongCat talking avatars with reusable text and speech encodings
- Transpose prompt weights for sparsely routed x86 experts
- *(qwen4)* reuse GPU row logits and split them across the CPU pool
- *(cuda)* share Q8_0 tiles across sixteen Qwen4 decode rows on GB10
- Batch VNNI prefill weight offsets over 256 bytes on AVX-512
- Move decoded LongCat frames into the output without cloning clip buffers
- share matrix tiles and token sweeps across step sizes
- Build Tencent's verified Joi Qwen layer cache in bounded parallel tiles
- *(cuda)* tile Qwen4 float routers over prompt and session rows on GB10
- *(metal)* preserve both IQ4_XS dot products in batched SIMD-group projections
- Pair Lloyd-Max output rows in AVX-512 LookAtMyQuant products
- Run Joi Turbo through an opt-in local service from the CLI, video jobs and MCP
- Catalog Tencent Joi C1-Avatar Turbo with its external upload dependencies
- Index the new model and MCP guides and document concurrent CUDA compilation
- Parallelize four-tap Mistral 5 GDP convolutions across short rows
- Advertise image generation and editing for local pipeline aliases before loading
- Reuse each expanded weight across three trailing AVX-512 prompt panels
- *(cuda)* reuse Qwen4 expert weights for six- and seven-session GB10 batches
- Survey matching catalog families and count only their cache files once per search
- *(cuda)* scan grouped expert tile offsets in parallel across a warp
- Convolve Qwen DeltaNet taps in place and retain history without allocating
- Filter MCP models by inference tool and cluster member, and catalog variants by speed and memory
- *(cuda)* align Glimmer stream-K activation reads across GB10 blocks
- Share packed BF16 pairs across 32-token AVX-512 prompt products
- *(cuda)* unpack Glimmer NVFP4 weight tiles into half pairs on GB10
- Expand IQ1, IQ2 and IQ3 prompt weights straight from AVX-512 grid tiles
- Share identical in-flight NVRTC images across independent CUDA backends
- Let unrelated model downloads look up Hub file metadata concurrently
- Broadcast paired BF16 weights for short AVX-512 prompt products
- *(cuda)* reduce Glimmer NVFP4 activations by half warp and emit GEMM inputs
- Connect Neutrino-2 to CLI, HTTP chat and MCP through an opt-in loopback Fermion runtime
- *(cuda)* simplify GB10 Glimmer tensor-core loads across NVFP4 token planes
- Require exactly zero native recommendations for the external-only Neutrino family
- *(metal)* stage four LookAtMyQuant codebook entries per thread
- Identify FermionResearch Neutrino-2 and explain its local runtime before a native download
- *(metal)* batch MXFP4 prompt experts with exact SIMD-group products
- Resize SAM3 mask probabilities directly into thresholded output bytes
- *(metal)* isolate concurrent LookAtMyQuant fold benchmark outputs
- *(cuda)* reuse GB10 Qwen4 expert weights across groups of sessions
- Map SAM3 projections and keep consecutive local blocks in window order
- Preview, select and export SAM 3 objects in the web UI
- Segment still images with SAM 3 from the CLI, HTTP and MCP and export masks and cutouts
- Run text-prompted SAM3 instance segmentation on the native Rust CPU kernels
- *(metal)* load BF16 prompt weights directly into SIMD-group matrices
- *(cuda)* pipeline packed MXFP4 expert sweeps and share warp reductions on GB10
- Search the curated catalog with any API key over MCP and HTTP, keeping host details admin-only
- *(cuda)* pipeline GB10 Mistral 5 GDP updates over thirty-two value channels
- Catalog OBLITERATUS Qwen4 and check each download independently in mixed GGUF and safetensors repositories
- *(metal)* unpack NVFP4 signs together in batched projections
- Pipeline GB10 Mistral 5 router tiles and vectorize index loads
- *(cuda)* bound split attention grids and scratch by visible keys
- Pack IQ3 grid codes for VNNI and share decoded grids across seven tokens
- Preserve frequent cold routes in saturated LookAtMyQuant caches
- Decode IQ1 and IQ2 directly into packed VNNI words on x86
- Apply rustfmt to the base64 encoder and round-trip test
- Expose dense, sparse and token scoring controls in the web reranker
- Rank documents with embedding models, including hybrid BGE-M3 scoring through HTTP, MCP and CLI
- Share reference-image KV between CPU guidance passes on Qwen-Image 2.1 edits
- *(cuda)* reuse grouped activation rows and size pair scratch to its outputs
- Run stored Responses in the background with owner-scoped polling and cancellation over HTTP and MCP
- *(cuda)* use GB10 integer tensor cores for three-plane Q8_0 sweeps
- Keep BF16 weights compact in batched Metal projections
- Reduce the Q4_K and Q5_K integer sums together on x86
- *(cuda)* split GB10 Gated DeltaNet prompt recurrence over state columns
- Share large cold expert reads across idle CPU workers
- Decode base64 directly from the upload and encode whole triples at a time
- Accept inline JSON inputs and masks on image edits, including a previous generation result
- Borrow multipart media and use memmem for upload boundary searches
- Reuse Qwen-Image-2.1 prompt and reference prefixes across image variations and preserve PNG alpha
- Bound groups of cold CPU expert reads during LookAtMyQuant prompts
- *(cuda)* batch QSA cache updates, selection and attention across sessions
- *(cuda)* right-size short and joined Q8_0 projections on GB10
- *(metal)* share IQ4_XS codebook lookups and tune batched Q5_K rows
- Add Chatrlabs Omni v0.2 as a local Qwen-Image-2.1 generation and editing pipeline
- Count dense LookAtMyQuant CPU table jobs alongside routed projections in --profile
- Shuffle packed Lloyd-Max input groups and use mirrored LM8 tables on AVX-512F
- Serve BGE-M3 lexical and ColBERT outputs and reuse identical inputs within embedding batches
- *(cuda)* round prompt hyper-connections and expert activations in place
- *(metal)* reuse warm split weights within numeric GPU budgets
- Offer lightweight cluster inventory and member views for pickers and MCP
- *(cuda)* reuse scratch across prompt operations and expert projections
- Vectorize Nemotron-H 128-wide Mamba-2 state updates on x86-64
- Index live model aliases and check user availability without cloning the registry
- Mark role-dependent MCP discovery results private for 2026 clients
- Keep served aliases discoverable and cover MCP cluster routing and image round trips
- Offer copyable MCP and model commands in Connect apps and one-click local MCP setup
- Allow direct loopback admins to add and remove local MCP client settings
- Serve MCP over HTTP with API-key roles, cluster discovery, inference and model management
- Show the matching checkpoint when searching for a catalog version
- Offer HunyuanWorld panorama sizes, photo inputs and masked edits in the local web UI
- Batch affine Q4 offset corrections on AVX-512F in BF16 dot order
- Specialize affine Q4 expansion for common group sizes on x86
- Expand GGUF Q4, Q5 and IQ4_NL prompt blocks directly to floats with AVX-512F
- Widen BF16 prompt tiles at the detected CPU vector width
- Project just two class rows for host Q8 and symmetric Q4 rerankers
- Keep reranking prefix reuse on the original prompt kernel at chunk boundaries
- *(metal)* complete partial read-ahead hints before preloading experts
- *(minimax)* expand sparse attention blocks directly in position order
- *(sampler)* rank bounded top-k cuts with packed keys and block masks
- *(metal)* accelerate exact batched Q8_0 projections on M3
- *(cuda)* vectorize Mistral 5 index scores on GB10
- *(mistral5)* reuse prompt score buffers in the device index benchmark
- Rank passages in the local web interface with Qwen3-Reranker
- Identify rerankers in model discovery and keep them out of chat sessions
- Benchmark scaled and LookAtMyQuant CPU prompt products on synthetic weights
- Enable cache-blocked GEMM for scaled NVFP4, int8, FP8 and MXFP8
- Decode LookAtMyQuant column tiles across reverse trellis windows
- *(metal)* parallelize Mistral 5 route ordering and reuse expert inputs
- *(metal)* preload split Qwen4 files in place for explicit all
- *(dspark)* use SIMD top-k for DSpine candidate refinement
- *(cpu)* use packed route selection for Mistral 5 and LongCat biases
- Specialize Qwen gated delta state updates for 128-wide heads
- *(metal)* group Mistral 5 prompt routes in two passes and specialize each expert batch
- *(moe)* select experts by packed score and ID
- Cache-block AVX2 quantized and bf16 prompt products
- Compile CUDA multi-token Q4 sweeps only for the active weight layout
- Compile CUDA attention modules for the KV formats in use
- Reuse common query tokens and read only the two BF16 class rows for reranking
- Share AVX-512 prompt weight loads across 32-token tiles
- *(mistral5)* accumulate complete four-tap windows in one pass
- Rank local documents with Qwen3-Reranker via Rust, CLI and the server
- *(cuda)* share packed MXFP4 tiles across four output rows on GB10
- Build a standalone local server cleanly without hub, update or media features
- Include all prompt rows in chunked Qwen logit dumps
- Share Q4 scales and offset corrections across packed VNNI row pairs
- *(cuda)* warm the exact Nano gates with a quantized trunk
- *(cuda)* compile native Q8 and Q4 decode products separately on GB10
- Support literal fill-in-the-middle suffixes for Qwen and StarCoder tokenizers and completions
- Scan QSA top-k histograms in one CUDA warp and stop at a complete boundary bin
- *(cuda)* compile native Nano row and prompt kernels concurrently on GB10
- *(cuda)* keep wide prompt products for batches with a 64-row tail
- List AtomicChat/MAGI-2-W3A8 with its published size and catalog-only status
- *(metal)* trim dense prompt tiles to their useful SIMD-group rows
- Merge LookAtMyQuant expert outputs in parallel token ranges
- Pack long LookAtMyQuant expert batches across up to 24 columns
- Share Qwen4 sparse index keys across 16 CUDA prompt queries
- *(cuda)* target three resident blocks for GB10 packed MXFP4 expert sweeps
- *(mistral5)* overlap host activations with CUDA packed expert projections
- *(metal)* batch Qwen4 sparse prompt selection across queries
- Add raw and chat tokenization and sequence decoding endpoints using the model tokenizer
- Reuse routed expert inputs and gate storage for LookAtMyQuant
- Share Qwen4 prompt scratch across disjoint mixer, attention, n-gram and MLP operations
- Bound CUDA Qwen4 prompt score storage and launch only the visible QSA blocks
- *(cuda)* reuse native BF16, Q8 and Q4 projections across 128 tokens on GB10
- Pair LookAtMyQuant trellis rows on AVX-512F
- Decode Q2_K, Q3_K and IQ4_XS straight into VNNI columns
- *(metal)* parallelize large full-precision GEMM transfers
- *(macos)* let the full Qwen4 GPU cache reuse warm expert files
- *(metal)* send Qwen4 packed prompt projections with adapters to the GPU
- Account for routed LookAtMyQuant table products and profile CPU expert phases
- Run host-driven Qwen4 prompt recurrence on CUDA with ordered sums and checked fallback
- *(macos)* read cold NVFP4 ranges ahead of parallel repacking
- Scope a Clippy workaround for already-const thread locals to Android
- Share Mistral 5 CUDA key tiles across query heads and overlap attention checks
- Reuse transposed activation groups in multi-token GGUF VNNI kernels
- Expose server throughput, model residency and expert cache traffic to Prometheus
- *(metal)* skip empty NVFP4 prompt rows in the final SIMD-group tile
- *(metal)* share packed Qwen4 code loads across prompt projections
- *(cuda)* prefetch the next GDP token and overlap host checks with the scan
- Decode Mistral 5 and Ergo MXFP4 in AVX2 byte planes and AVX-512 word groups
- Read ahead through VNNI GGUF rows for Q2_K, Q3_K, IQ4_XS, Q6_K, Q8_0 and MXFP4
- *(cuda)* bound unified-memory upload staging to 16 MiB
- *(metal)* cache the LookAtMyQuant kernel library across launches
- *(cuda)* compile just the short row products for packed MXFP4 and native BF16
- *(metal)* decode Qwen4 pack windows with byte-aligned 32-bit loads
- Exercise native packed MXFP4 in the synthetic Mistral 5 CPU benchmark
- *(cuda)* free more mixed expert slots for reuse in small Qwen4 caches
- *(cuda)* write full dense prompt tiles directly to unified output buffers
- *(qwen4)* recycle wide projection buffers across prompt layers
- *(cuda)* compile graph attention only for active head widths
- Vectorize LookAtMyQuant Lloyd-Max projections on AVX2 and expand scaled rows directly
- *(metal)* keep Mistral index keys mapped across prompt groups
- Accumulate NVFP4 groups in VNNI lanes and prefetch packed Glimmer rows
- *(metal)* score Mistral 5 prompt positions with the host's rounding order
- *(cuda)* load graph kernels on demand and cache dense kernels separately
- Specialize the small Hadamard butterflies for folded checkpoints and ConvRot
- *(cuda)* shorten packed Mistral 5 expert sweeps for partial token groups
- *(attention)* reuse sparse prompt keys and values across query heads
- Speed up Qwen4 LookAtMyQuant trellis products and tile larger expert batches on x86
- *(world)* link the panorama API and offline viewer from the model list
- *(server)* reclaim idle device memory before loading another HunyuanWorld base
- *(world)* share panoramic RGB, depth and GLB textures between masked layers
- *(world)* document checkpoint access, generation, scene layers and export
- *(world)* bound RealESRGAN dense intermediates on large panoramas
- *(world)* reuse unchanged depth views between foreground removals
- *(world)* distinguish cache-only and offline RealESRGAN errors
- Fuse MoGe output convolutions and match the camera shift trust-region fit
- Expose the native MoGe depth backend for world reconstruction
- Run the MoGe v1 ViT-L depth model on HunyuanWorld perspective views
- Read fixed-width mesh test records as arrays for strict Clippy
- Share ViT blocks, transposed convolution and bicubic resizing for world models
- Reconstruct layered panoramic scenes and export textured GLB or coloured PLY
- *(cuda)* reuse each Mistral 5 index key across four query heads
- *(qwen4)* reuse packed n-gram reads within CPU and GPU prompt passes
- *(cache)* grow long indexer keys with the KV cache policy and parallel moves
- *(lamq)* release NVFP4 expert input buffers after repacking on CPU
- Limit grouped NEON prompt jobs to 192 KiB of packed weights
- Avoid allocating a whole-row fallback after blocked CPU products finish
- Balance Mistral 5 CPU MXFP4 expert jobs by token count
- Benchmark complete Mistral 5 CPU passes on a local checkpoint
- Skip unused NEON prompt accumulators on short expert segments
- *(cuda)* fall back to grouped host experts when packed weights cannot be locked
- Widen bf16 inside short NEON prompt products
- *(cuda)* wait once per round of packed Qwen4 expert uploads
- *(cuda)* enable verified Mistral 5 prompt attention, GDP and indexing on unified memory
- Fuse Mistral 5 Nano CPU state updates with the next GDP projection
- *(hf)* control partial download growth between cache checks
- *(cuda)* specialize Qwen4 hyper-connection transforms for four 2048-wide streams
- Benchmark synthetic Mistral 5 CPU expert batches and check every hidden state
- *(cuda)* overlap Mistral 5 index scoring and position selection within 32 MiB
- Vectorize Q8_K scales on x86 and reuse sub-block scales across residual lanes
- Batch Mistral 5 CPU expert decode for GGUF and repacked weights
- *(mistral5)* read GDP convolution inputs directly and recycle layer buffers
- *(lamq)* fit mixed GPU caches in smaller budgets and retain frequent decode routes
- *(qwen4)* share CPU LookAtMyQuant expert loads across concurrent requests
- *(metal)* page in the Mistral 5 trunk with its routed experts
- Prepare Mistral 5 ARM expert inputs once for packed MXFP4 nibbles
- Quantize only activation layouts read by the CPU expert batch
- Recycle quantized expert inputs by size and gather directly into cached storage
- *(arm)* skip empty groups when collecting sparse top-k positions
- *(metal)* keep eight fixed state entries per Nano recurrence thread
- *(arm)* score sparse Mistral 5 and Qwen4 keys in NEON groups of four
- *(mistral5)* reuse attention, index and feed-forward prompt buffers
- *(cuda)* transpose Qwen4 Hadamard tiles in shared memory and unroll attention reads
- *(stream)* retain frequent experts across changes in batch size and routes
- *(qwen)* measure expert cache hits at fixed budgets on tokenized prompts
- Reuse contiguous buffers for batched MoE gate and down projections
- *(mistral5)* select independent prompt routes in parallel
- *(metal)* request Mistral 5 expert residency in parallel at load
- *(metal)* use packed NVFP4 code loads for batched decode too
- *(cuda)* compute prompt router logits in exact f32 tiles on unified memory
- *(cuda)* normalize Qwen4 prompt streams in the hyper-connection update
- Use SMMLA for multi-plane ARM prompt GEMMs while preserving SDOT rounding
- Reuse CPU Mamba work buffers and convolve Nemotron history in place
- *(mistral5)* sum expert outputs across independent tokens and gather the selecting suffix once
- Time and verify whole CPU prompt passes with pass_bench
- Share compact expert row segments with CPU training
- Fuse Nemotron-H Mamba state updates with the CPU readout
- Run CPU head and audio band projections directly on compact input rows
- *(metal)* unpack four NVFP4 code bytes at a time in decode matvecs
- *(metal)* benchmark NVFP4 matvecs against scaled reference rows
- *(cuda)* isolate the split Qwen4 backend and routing counters
- *(metal)* exercise split rows in LookAtMyQuant additive projections
- *(bench)* compare every Glimmer and Gemma row with solo logits
- *(gemma)* share CPU projections across concurrent Gemma 3 and 4 sessions
- *(mistral5)* compact positive activations before squaring the smooth clamp
- *(attention)* filter sparse index scores and pack selected positions with NEON
- Transpose full and short CPU prompt panels with AVX2 and NEON
- Check grouped CPU matrix shapes and disjoint output segments before dispatch
- *(metal)* reuse warm split expert files on Macs with room to spare
- Keep CPU prompt expert rows compact through grouped projections
- Share MXFP4 activations across two CUDA expert rows and specialize full prompt groups
- Read residual activation planes in place for wide CPU projections
- *(ggml)* use vectorized expansion before applying external row scales
- *(qwen)* decode up to fifteen BF16 sessions in one CPU pass
- *(qwen4)* hold the streamed final mixer through the language head
- *(qwen4)* gather n-gram and word rows across independent sessions
- *(qwen4)* share streamed layers and expert reads across CPU sessions
- Quantize CPU expert activations only in the form the down matrix consumes
- *(mistral5)* reuse prompt buffers for routed expert passes
- Fill each routed down projection directly during fused CPU decode
- *(cuda)* group Qwen4 stream norms across prompt rows
- Expand native and affine Q4 using exact NEON float byte tables
- Group CPU routes once and share activation rows among experts
- *(cuda)* copy aligned GGUF expert banks directly on GB10
- *(arm)* interleave MXFP4 and NVFP4 codes with NEON during load
- Decode Mistral 5 MXFP4 rows with one AVX-512 table per scale
- *(cuda)* handle Mistral 5 dense prefix chunks directly on GB10
- *(cuda)* compile repeated GGUF formats in parallel on DGX Spark
- *(metal)* specialize LookAtMyQuant Hadamard butterflies for register reuse
- *(metal)* pack mixed-size LookAtMyQuant expert cache slots
- Respect the CPU decode width in the per-expert MoE fallback
- Share packed MXFP4 weight expansion across Mistral 5 CPU rows on ARM
- Reuse ARM integer matrix tiles for three-plane GGUF decode
- Gather quantized MoE rows by contiguous slices
- Batch Nemotron-H routed CPU decode across experts and sessions
- Expand low-bit and Q2_K GGUF rows with NEON
- *(glimmer)* read each streamed host layer once for a decode batch

## [0.1.0](https://github.com/KarpelesLab/oxinfer/compare/v0.0.56...v0.1.0) - 2026-12-30

### Added

- *(bench)* compare serial and batched Glimmer rows on CPU and CUDA
- *(cuda)* allow hybrid plans to use currently free memory
- *(status)* show batch sizes, shared prompts and streamed read waits
- *(stream)* support opt-in expert prediction for Qwen4 and Nemotron-H on CPU
- *(constrain)* enforce inclusive and exclusive integer bounds in replies and tools
- *(cuda)* keep streamed Glimmer layers on discrete cards and split to free memory
- *(capi)* keep immutable conversation snapshots across engine lifetimes
- *(status)* report live CUDA and Metal expert slots separately from host usage
- *(engine)* save and restore in-memory sessions in one shared allocation
- *(cuda)* set the LookAtMyQuant expert cache separately for each model
- *(constrain)* support Unicode string length bounds in schemas and tool calls
- *(save)* quantize F16 and F32 tables, projections and expert banks in bounded batches
- *(cuda)* preload split packs on request and route resident experts on device
- *(qwen4)* save MLX weights for mapped loading and CPU streaming
- *(cuda)* run mixed nvfp4r expert prompts on the GPU
- *(qwen4)* load mixed-bit MLX switch projections and sharded n-gram tables
- *(bench)* stream native Q4 and Q8 rings and time multiple input rows
- *(glimmer)* save and map NVFP4 blocks with their original activation scales and vision tower
- *(nemotron)* expose weight streaming through the CLI, engine and server
- *(nemotron)* stream mapped CPU layers and routed experts on demand
- *(metal)* warm mixed GGUF kernel libraries concurrently on request
- *(bench)* time native q8, q4 and activation quantization
- *(cuda)* add opt-in int8 prefill for IQ1 and IQ2 GGUF matrices
- *(session)* checkpoint Kimi, Raon and LongCat, sharing validated latent cache state
- *(server)* show cold expert traffic and free split pack host caches without unloading
- *(cli)* report cold expert reads and cache hits with --profile
- *(engine)* expose split pack cold expert traffic and cache hit ratio
- *(session)* save and reuse Mistral Large 4, Ripple and Ergo attention caches
- *(qwen4)* persist n-gram and sparse attention sessions including MTP and loop adapters
- *(cuda)* allow parallel NVRTC compilation with OXINFER_NVRTC_THREADS
- *(nemotron)* save and resume Mamba sessions and share cached prompts
- *(bench)* accept NVFP4 in kernel_bench and gemm_bench

### Fixed

- *(cli)* append to the saved context without replacing system instructions
- *(engine)* forget earlier chat messages when raw completions reuse the context
- *(session)* restore text messages and pending tool calls with explicit snapshots
- *(cuda)* count reclaimable weights when retrying hybrid plans
- *(stream)* count waits for in-flight predictions and evictions on cache hits
- *(tools)* preserve typed bare XML strings through local schema references
- *(metal)* unwind failed expert bindings and batch streamed cache checks
- *(stream)* exclude gaps between heap copies from unmapped weight counts
- *(mlx)* decode affine codes spanning packed words
- *(cuda)* roll back failed pack uploads and recover interrupted state downloads
- *(gguf)* invalidate replaced files and bound cached headers
- *(cpu)* preserve compatibility for external Load8 implementations
- *(lamq)* count bytes fetched separately from host buffer and NVFP4 allocations
- *(session)* fingerprint LookAtMyQuant packed layers, cold experts and n-gram data
- *(lamq)* handle empty hit counters explicitly under Clippy
- *(gguf)* read metadata from the first shard when given a later one

### Other

- *(loader)* skip cache metadata when selecting released media checkpoints
- *(glimmer)* compare serial and batched CPU and split CUDA decode on NVFP4
- *(session)* clarify snapshot lifetime and memory cost from a Cascade 3 C client
- *(glimmer)* share CPU projections across independent decode sessions
- *(cuda)* retry automatic splits when the host prompt plan just misses the reserve
- *(glimmer)* measure mapped CUDA prompts through 8,192 tokens
- *(glimmer)* reuse attention buffers for prompt MLP activations
- *(session)* distinguish append and chat restores and record tool and date checks
- *(cache)* skip formatted prompt keys for attachments and later turns
- *(chat)* extend conversation dates from request keys and evict in use order
- *(session)* cover both explicit DeepSeek chats and snapshots without messages
- *(session)* explain pending tool results and what explicit snapshots contain
- *(stream)* time warm lookup requests including residency checks
- *(stream)* gather prompt embedding spans without allocating for each token
- *(web)* include live expert and scheduler metrics in the embedded status page
- *(cuda)* coalesce adjacent expert transfers and grow staging on demand
- record K-quant prompt and packed MLX table measurements
- *(cuda)* group native Q4 and Q8 expert uploads by layer
- *(nemotron)* compare automatic and required calls on Cascade 3 Q4
- *(stream)* probe scattered single-page rows once and reuse the miss list
- expand packed rows without allocation and parallelize dense unpacking
- explain mixed MLX affine dtypes, packed lookups and Q5_1 experts
- guide cache and split choices for recent models
- *(ngram)* gather mapped rows without per-row allocation and extend Qwen4 hashes in place
- respect FP16 scales and biases throughout affine loading and saving
- expand Q2_K, Q4_K and Q5_K float prompt tiles in registers
- *(stream)* sort scattered lookup pages once per prompt and combine overlaps
- record Cascade 3 engine tool roundtrip and long n-gram memory use
- correct Qwen4 MLX support and report CPU float prompt costs
- time float tile expansion and native MLX4 in gemm_bench
- *(stream)* wrap read-ahead at Glimmer's last CPU layer
- *(sampler)* vectorize logprob reporting with a scalar rounding safeguard
- *(lookup)* chain earlier bigrams by token position and keep draft windows on stack
- *(sampler)* share no-repeat n-gram history with speculative drafts
- *(cache)* serialize recurrent prompts once for waiting sessions and disk
- vectorize float GGML expansion for FP4, IQ4_XS, Q3_K, Q6_K and Q8_0
- *(stream)* prioritize Glimmer's CPU layers and reuse the CUDA output projection
- reuse packed Q4 and Q5 tiles for GGML prompt products
- expand native Q8 and affine Q4 directly into float prompt tiles
- *(engine)* compare shared prompt coverage before reading a disk snapshot
- Record x86 weight conversion and streaming matrix measurements
- *(save)* release completed tensor mappings during one-shot conversions
- Batch native Q4 unpacking for x86 int8 prompt GEMM
- *(metal)* stage grouped expert routes and tile grids directly
- Prefetch large BF16 CPU projections during AVX-512 decode
- Benchmark MLX and packed Q4 conversion and affine matrix products
- Unpack eight Q4 and Q5 GGML blocks in three AVX-512 loads
- *(cuda)* run packed Qwen4 prompt projections, rotations and LoRA on device
- Reuse activation sums and batch affine Q4 offset correction
- *(save)* plan Qwen, Nemotron and Gemma conversions using mapped weight views
- Document Qwen4 LookAtMyQuant CPU table products and split-pack checks
- *(constrain)* share byte transitions and apply grammar masks by word
- *(cuda)* overlap cold expert reads with pinned uploads in prompt batches
- *(save)* quantize BF16 weights in stripes and stream codes across output shards
- *(metal)* transfer Mistral 5 host work and GDP records directly by row
- *(cuda)* keep frequently routed prompt experts in crowded size groups
- *(stream)* compare cold expert caches on Qwen4 and Cascade 3
- *(qwen4)* convert dense MLX weights in parallel with an 8 MiB buffer
- *(models)* record mapped Glimmer startup and Qwen4 mixed-bit conversion checks
- Read ahead across native Q4 and Q8 rows during VNNI decode
- *(mlx)* expand dense bytes in parallel and borrow packed lookup rows
- Repack MLX and Glimmer affine Q4 by range and fuse expert rows in place
- *(sampler)* filter nucleus candidates in blocks and rank only the needed prefix
- *(sampler)* interleave independent block sums and draw without prefix arrays
- *(sessions)* quantify partial KV restores across three precisions
- *(tokenizer)* load implicit Tekken and tiktoken ranks without expanding splits
- *(cpu)* pre-scale native MXFP4 tables and stream four expert rows together
- *(cuda)* overlap packed recurrent state downloads with later layers
- *(sampler)* rank large nucleus lists by packed logit and token id
- *(glimmer)* describe NVFP4 conversion and streaming checks
- *(stream)* retain frequently routed experts in caches smaller than a decode pass
- *(cuda)* vectorize grouped prompt products in LookAtMyQuant packs
- *(cuda)* vectorize packed LM and trellis matvecs and share expert inputs
- *(cuda)* keep packed Hadamard butterflies in registers and load GDN state later
- *(cpu)* score four sparse index heads together on Qwen4 and Mistral 5
- *(performance)* measure native model indexing and Mistral GDP session memory
- *(mistral5)* defer physical allocation of idle GDP state pages
- *(attention)* share exact sparse top-k and partition index scores with AVX-512F
- *(nemotron)* check CPU streaming across session restores
- *(tokenizer)* scan common ByteLevel splits directly on ASCII runs
- *(cache)* restore only shared KV rows from indexed snapshots
- *(cpu)* pack Q8 and Q4 with AVX-512F and vectorize activation sums
- *(metal)* resolve format libraries without temporary strings
- *(cuda)* reuse LookAtMyQuant recurrent states across consecutive steps
- *(cpu)* shorten exact half-away rounding for packed Q8 and Q4
- *(cuda)* fit mixed-size LookAtMyQuant experts in a fixed cache budget
- *(mistral5)* index native MXFP4 tensors under their final names
- *(tokenizer)* skip the added-token table outside its id range
- *(tokenizer)* borrow merge spellings from JSON and deserialize existing values directly
- Fuse LookAtMyQuant table lookup with AVX-512F token products
- *(cuda)* distribute narrow bf16 gates and f32 routers across the device
- *(lamq)* recycle cold read buffers after the last active pass
- *(tokenizer)* merge short byte-alphabet pieces without a heap
- *(tokenizer)* feed ByteLevel splits directly from normalized prompt ranges
- *(cpu)* quantize q8 and q4 weights and activations in AVX2
- *(qwen4)* measure CPU expert reads for both split-pack routers
- *(safetensors)* collect unique shards while parsing the index
- *(safetensors)* parse mapped headers directly into checked tensor descriptors
- *(cuda)* unpack Q3_K scale pairs and fuse Q3_K and Q2_K field shifts
- *(lamq)* keep busy Qwen4 experts through more passes in the host cache
- *(cpu)* reuse AVX-512 nibble and Q3_K decoding during int8 prefill
- *(cpu)* decode native q8 and q4 row pairs with AVX-512 VNNI
- *(cuda)* share concurrent kernel loads and precompile mixed GGUF formats on request
- *(mistral5)* check CPU MXFP4 and BF16 kernels against native Nano
- *(performance)* measure idle sessions and real tokenizer loading and decode
- *(cpu)* stream four BF16 and FP32 rows at once on AVX-512F
- *(cpu)* sum Q2_K products and offsets eight blocks at a time on VNNI
- *(sessions)* explain new families and the CPU cost of reloading Cascade 3
- *(tokenizer)* reuse regex state and scan Tekken number runs once
- *(tokenizer)* index dense vocabulary text by token id
- *(mistral5)* read Tekken ranks and token bytes without a JSON tree
- *(tokenizer)* build tiktoken merges from ranks while finding the pairs
- *(cpu)* use VNNI for Q3_K, IQ4_XS and MXFP4 rows on AVX-512
- *(cuda)* read process prefill settings without spawning helper threads
- *(qwen4)* record 35B IQ2_S state restore and independent recomputation
- *(session)* allocate large recurrent states on demand-zero pages
- *(nemotron)* record Cascade 3 restore timing and logit parity on the NVIDIA release
- *(constrain)* build the token trie from borrowed vocabulary entries
- *(glimmer)* measure the NVFP4 loading and CPU kernels on real weights
- *(cpu)* multiply Mistral 5 and Ergo MXFP4 experts directly from the mapped codes
- *(sampler)* bound top-k scratch and vectorize full-vocabulary weights
- *(qwen4)* explain disk snapshots, prompt sharing and cache controls
- *(tokenizer)* decode byte-level tokens into a single buffer
- *(gguf)* skip duplicate vocabulary tables while opening weights
- *(weights)* repack MXFP4 and NVFP4 in parallel from adjacent code pairs
- *(cpu)* decode NVFP4 in 256-value groups on AVX-512 VNNI
- *(constrain)* build the vocabulary trie once across model sessions
- *(engine)* share the loaded tokenizer with all sessions and pools
- *(snapshot)* restore directly into attention and recurrent buffers
- *(cuda)* cache the main module across backend starts

## [0.0.56](https://github.com/KarpelesLab/oxinfer/compare/v0.0.55...v0.0.56) - 2026-12-29

### Added

- *(gigaam)* serve the SSL embeddings and the emotions
- *(gigaam)* read the community GGUF conversions (transcribe.cpp, audio.cpp)
- *(gigaam)* the Zapformer glue, server streaming and tiny fixtures the merge carried
- *(gigaam)* the Zapformer models end to end, streamed transcriptions in the server
- *(gigaam)* Zapformer streaming transcription API
- *(gigaam)* GigaAM in the Transcriber, the CLI and the server
- *(gigaam)* the Zapformer encoder and its language conditioning
- *(gigaam)* the shared GigaAM pieces and the Conformer encoder
- *(magi2)* whole-pass CUDA session for the preview transformer
- *(magi2)* the refiner's whole forward on CUDA
- *(advisor)* MAGI-2 variants per --quant, honest sizes
- *(magi2)* image to video (--image) for MAGI-2-preview
- *(magi2)* the video VAEs wired in; a real MAGI-2-preview run on CUDA
- *(magi2)* MAGI-2 (full)'s checkpoint layout, config read from its shapes
- *(magi2)* accelerator paths for the preview's experts and sink attention
- *(magi2)* the MAGI-2-preview CLI, release pipeline and catalog entries
- *(magi2)* port MAGI-2-preview's transformer, refiner and sampler to the CPU
- *(magi2)* Wan2.2 VAE and TurboVAED decoders
- *(magi2)* the audio VAEs, Stable Audio Open's Oobleck and εar-VAE

### Fixed

- *(qwen_image)* exact text-encoder matmuls scoped to the calling thread
- *(gigaam)* check the CDN checkpoints against the reference's md5
- *(gigaam)* fetch the repositories' SentencePiece models, a tiny Transcriber test, docs
- *(gigaam)* CDN checkpoints' OmegaConf configs, word starts after a lone piece, faster rel_pos
- *(magi2)* the reference's real tokenizer split; text encoder checked against transformers
- *(cuda)* routed experts past 65535 gathered rows; MAGI-2 experts on the card

### Other

- *(magi2)* read the prompt fixture with LF line ends on Windows too
- *(magi2)* 40-layer parity on real weights, the full 10 s two-stage run
- *(magi2)* the parity probe through the session's device adapters
- *(magi2)* whole-transformer parity against the reference, one layer at a time
- *(magi2)* the sessions' new kernels, their speeds and drift
- *(magi2)* the session's row chunks of 8192 (128-entry expert tiles)
- *(magi2)* m2_fa256 attention, the session's bf16 projections on m2hg
- *(magi2)* refiner GEMMs with fused epilogues, FA2 attention, tight rows
- *(magi2)* FA2 attention, fused expert SwiGLU, adapters on the card
- *(gigaam)* the GGUF conversions, served embeddings and emotions, md5, long-form batching
- *(gigaam)* the Zapformer models, streaming, speed; advisor entries for v4 and multilingual v2
- *(gigaam)* Zapformer encoders on the real checkpoints vs the reference
- magi2 device tests no longer declined by qwen_image's exact switch
- GPU tests no longer leave the CUDA backend active for the others
- *(magi2)* the Wan2.2 VAE on CUDA, its tiled decode, new speeds
- *(magi2)* Wan2.2 VAE encode and decode whole on CUDA, tiled decode
- *(magi2)* the transformer's CUDA session, its step times and drift
- *(magi2)* the refiner on CUDA, verified and timed at 1920x1088
- *(magi2)* the CLI's real run writes the clip, deterministic across runs
- *(magi2)* structured prompts read as the reference's compact markdown, CJK split
- *(magi2)* the video VAEs on Metal, what is left
- *(magi2)* TurboVAED's CUDA decode against the host, speeds
- *(magi2)* the audio VAEs on real weights match PyTorch to 120 dB
- the conversations read under load each keep a session of their own

## [0.0.55](https://github.com/KarpelesLab/oxinfer/compare/v0.0.54...v0.0.55) - 2026-12-28

### Fixed

- *(advisor)* LookAtMyQuant packs decode on Metal and CUDA, at their measured speed

### Other

- *(glimmer)* a prompt read without the features leaves the decoder drafting
- *(changelog)* 0.0.54 lists the 43 commits its release PR missed

## [0.0.54](https://github.com/KarpelesLab/oxinfer/compare/v0.0.53...v0.0.54) - 2026-12-27

### Added

- *(cuda)* FP8 E4M3 matrices read in place on a unified-memory device
- *(ltx)* --profile prints each part's device and time
- *(metal)* greedy chains read IQ2_XXS and IQ2_S embedding tables
- *(serve)* SIGHUP restarts serve / web into the binary on disk
- *(server)* a restart asked for, without the update's idle wait
- *(web)* the Models page lists one row per model, with filters and a sort
- *(advisor)* group the catalog's entries by model family
- *(ltx)* DubIt (--dubit), its audio reference rows
- *(ltx)* IC-LoRA's tiled stages (--tile)
- *(ltx)* IC-LoRA in the server API and the C API
- *(ltx)* IC-LoRA's attention masks, strengths below 1 and source audio
- *(metal)* the LTX vocoder's whole pass on GPUs without matrix units

### Fixed

- *(deps)* the oxideav crates on their latest releases, all on oxideav-core 0.3
- *(engine)* a prompt read under load keeps its prompt checkpoints and snapshots
- *(qwen)* a prompt pass without the draft's features on the prefill plan
- *(inkling)* a second cut back goes no further than the rings hold
- *(test)* the FP8 tiny-model CUDA test runs in its own process
- *(ltx)* ltx23_ref.py's float64 stage keeps the denoise mask's value table
- *(advisor)* CUDA takes FP8 weights, MXFP8 too, and decodes them
- *(gemma)* a prompt pass without the draft's features on the device's plan
- *(cuda)* routed experts' up rows read with their own FP8 block scales
- *(ltx)* DubIt's reference in the VAE's default tiles, at the clip's rate

### Other

- *(dspark)* prefill_plain's docs name private items without links
- *(cuda)* the KV room test's default run counts waits, its types compile
- *(spec)* a prompt read under load keeps its prompt, its drafter's work pending
- *(cuda)* the KV room test's waiting request reads its prompt with the draft
- a conversation read under load keeps its prompt on the next turn
- line tables only in local debug builds, none for dependencies
- *(glimmer)* NVFP4's attention on the tensor cores, the INT4 folder's launches, the Spark again
- *(cuda)* the int8 sweeps take one row a warp on a unified-memory device
- *(cuda)* NVFP4's attention projections take their integer sums from the tensor cores
- *(cuda)* the INT4 folder's q / k / v in one launch, its norms round x
- *(glimmer)* the bf16 form on the Mac's server, with and without its drafter
- *(glimmer)* Q4_K's and the INT4 folder's rows on SIMD-group matrices
- *(metal)* few-row matrices on the SIMD-group matrices up to 8 tokens only
- *(metal)* Muse Glimmer's rows are its one-token steps, bit for bit
- *(metal)* Muse Glimmer's Q4_K verifies up to 8 rows on the exact kernels
- *(metal)* the INT4 folder's 2- and 3-row steps on packed blocks
- *(metal)* NVFP4's 2-row steps on packed codes, fewer rows on the matrices
- *(metal)* Q4_K and oxinfer Q4 rows on SIMD-group matrices, exactly
- *(spec)* prompts beside other requests skip Qwen's and Inkling-2's drafters
- *(server)* prompts under load skip Qwen's and Inkling-2's drafters
- *(engine)* Qwen's MTP and DSpark, and Inkling-2, read prompts plainly under load
- *(mtp)* a prompt read beside other requests skips the MTP layer's rows
- *(dspark)* prompts read without the features on checkpointed targets
- *(glimmer)* NVFP4's rows, the INT4 folder's steps and the norms on CUDA
- *(cuda)* affine Q4 (the INT4 folder) decodes on int8 rows of x
- *(cuda)* NVFP4 matvecs read an MLP's quantized input as exact integers
- *(glimmer)* NVFP4 rows on SIMD-group matrices, the drafter on Metal again
- *(metal)* why the fast verification matmuls of 8 and 16 tokens split rows alike
- revert: the 16-token fast verification matmuls split rows as the 8-token ones
- *(metal)* the 16-token fast verification matmuls keep 4 SIMD-groups
- revert: NVFP4's first quantizer back in a dispatch of its own
- *(metal)* decode_mvk_bench times fast verification pairs as pairs
- *(metal)* NVFP4's multi-token matvecs on SIMD-group matrices, exactly
- *(metal)* fast verification matmuls split short matrices over 8 SIMD-groups
- *(metal)* quantize an NVFP4 MLP's input in the AddNorm before it
- *(metal)* chain a DFlash-2 drafter's plain rounds as plain decoding
- *(ltx)* ltx23_ref.py dit in float64 with REF_F64 (its inputs cast too)
- *(glimmer)* the default with the drafter's prompts skipped under load
- *(cuda)* FP8 read in place on the GB10, measured
- *(engine)* the shared head keeps the drafter's features under load
- *(dspark)* OXINFER_DRAFT_PLAIN_PROMPTS=0 computes the features as before
- *(dspark)* a prompt read beside other requests skips the drafter's features
- *(glimmer)* the CUDA figures again on the tree with the drafter's plans
- *(cuda)* a fast prefill plan over affine Q4 is made now
- *(glimmer)* the RTX 5080's AD-IQ2_V2 decode with the new kernels
- *(glimmer)* CUDA on an RTX PRO 6000, before and after, long contexts, rows
- *(cuda)* the decode norms load a thread's values at once
- *(cuda)* the int8 sweeps over a step's tokens take 2 rows a warp, NVFP4's 4
- *(cuda)* affine Q4 (the INT4 release) on the prefill plans' GEMMs
- *(cuda)* GQA attention kernel, plain gate / up pairs, faster add-norm and combine
- *(server)* the Glimmer drafter test in a directory of its own
- *(glimmer)* the drafters on the device's plans, measured on three machines
- *(server)* Muse Glimmer's drafter with four requests at once
- *(dspark)* no probes where no draft round could beat plain steps
- *(dspark)* DFlash-2 block on CUDA's GEMMs, its head over the drafted slots
- *(dspark)* probes take a longer block where its verification costs no more
- *(dspark)* DFlash-2 drafter's block pass on the device's decode plans
- *(glimmer)* Metal decode, rows and long contexts of December 27
- *(metal)* Q4_K matvecs make their nibbles through half precision
- *(metal)* batched Q4_K gate / up pairs unpack their quants through halves
- *(metal)* long-context decode attention on M3, more threadgroups
- *(metal)* batched Q4_K rows of several chunks a lane on two packed rows
- *(metal)* IQ2_XXS / IQ2_S decode matvecs on their own dots
- *(metal)* fuse Glimmer's post norm with the norm after it in decode plans
- SIGHUP restarts oxinfer serve / web
- *(cuda)* FP8 on Qwen3-30B-A3B and Qwen3.8-27B-Heretic, the experts' fix
- *(cuda)* FP8 E4M3 weights on CUDA, every layout, what ran on real weights
- *(cuda)* tiny FP8 checkpoints through the decode plans against the CPU
- *(cuda)* first FP8 uploads from eight threads at once
- *(cuda)* FP8 weights on the device against the CPU, layout by layout
- *(ltx)* the dev pipeline's gap is float rounding, amplified (the reference's own float32 run is 0.15 off)
- *(ltx)* OXINFER_LTX_LOAD takes stage 1's audio too; per-step x0 dumps
- *(ltx)* per-call dumps of the reference's pipeline, oxinfer's per-step states
- *(ltx)* IC-LoRA's masks, source audio, tiles and DubIt against the reference
- *(ltx)* comparisons without the text encoder (OXINFER_LTX_FEATURES, REF_CTX)
- *(ltx)* ltx_check videoin, the reference's DubIt on oxinfer's decoded video
- *(ltx)* IC-LoRA's masks, source audio, tiles and DubIt; the reference's float64 stage
- *(ltx)* the vocoder's Metal pass on M1-M4, its numbers on the M3 Ultra
- *(glimmer)* AtomicChat's Uncensored :Q8_0 served with CUDA on an RTX PRO 6000

## [0.0.53](https://github.com/KarpelesLab/oxinfer/compare/v0.0.52...v0.0.53) - 2026-12-27

### Added

- *(cuda)* LTX's weights read in place on unified memory (no device copy)
- *(ltx)* the audio VAE decoder as a whole CUDA pass
- *(ltx)* LTX-2.5's DiffVAE blocks as whole CUDA passes (NaSession)
- *(ltx)* LTX-2.3's x1.5 latent upsampler as a whole CUDA pass
- *(cuda)* FP8 E4M3 weight upload with block scales (LTX-2.3's -fp8 files)
- *(advisor)* AtomicChat's Muse Glimmer 1.5 Uncensored GGUFs in the catalog

### Fixed

- *(ltx)* free the transformer session's device buffers before the decoders
- *(gguf)* read padded tensor records and the llama4 pre-tokenizer

### Other

- *(ltx)* LTX-2.3 end to end on CUDA, FP8 / NVFP4 / LoRA runs, the new whole passes
- *(cuda)* the VAE engine's weights prepared across the threads; a one-product flag
- *(cluster)* automatic_split asks for the split again after a whole-model fallback
- *(glimmer)* AtomicChat's Muse Glimmer 1.5 Uncensored GGUFs, what was checked and run
- *(glimmer)* glimmer_check --logits, --kl and --ppl, with --lora
- *(hf)* AtomicChat's Muse Glimmer 1.5 Uncensored repository resolves

## [0.0.52](https://github.com/KarpelesLab/oxinfer/compare/v0.0.51...v0.0.52) - 2026-12-26

### Added

- *(cuda)* ConvRot's input rotation in the CUDA plans (LTX-2.5's int8 text encoder)
- *(ltx)* the vocoder's generators as whole CUDA passes
- *(ltx)* the video VAE decoder, encoder and latent upsamplers as whole CUDA passes
- *(ltx)* whole LTX transformer and connector passes on CUDA
- *(ltx)* IC-LoRA runs (ICLoraPipeline): reference videos for an in-context LoRA
- *(ltx)* whole Metal passes of the VAE and upsamplers on M1-M4, x1.5 included

### Fixed

- *(hybrid)* the room probe of Qwen and Gemma from the last layer of each kind
- *(cuda)* kernel cache files written under a temp name of their own

### Other

- *(perf)* the room probe of every layer kind, split KV copies, cache growth
- *(hybrid)* a split's KV copies made for the positions its room counted
- *(kv)* a large KV cache grows over the thread pool, not realloc's copy
- *(ltx)* the CUDA path, its numbers against the CPU and the DGX Spark runs
- *(ltx)* the CUDA session's module notes name lt_rms_half and the gate GEMM
- *(ltx)* rustfmt ltx_cuda_check
- *(ltx)* ltx_cuda_check text and the CPU's own sensitivity (LTX_JITTER)
- *(ltx)* norms and modulations straight into the GEMMs' f16 input rows
- *(ltx)* GEMM input rows without the f32 write-back when not rotated
- *(ltx)* gates as f16 GEMMs and per-head value scales in the CUDA pass; ltx_cuda_check
- *(ltx)* LTX-2.3: whole-pipeline comparison, IC-LoRA, the files run, M3 VAE passes
- *(ltx)* ltx23_ref.py's streamed LoRA on direct Linear children; LTX_LORA_FLIP
- *(perf)* x86 CPU q8 decode against half caches on a quiet 9970X
- *(cuda)* q8 decode rows of 512 take 4 keys at once, whole lines on the GB10

## [0.0.51](https://github.com/KarpelesLab/oxinfer/compare/v0.0.50...v0.0.51) - 2026-12-26

### Added

- *(ltx)* the LTX session on Metal GPUs without matrix units; LTX-2.3 tests
- *(ltx)* LTX-2.3 (Lightricks/LTX-2.3, -fp8, -nvfp4)
- *(ltx)* the rational spatial resampler (LTX-2.3's x1.5 upsampler)
- *(stream)* OXINFER_STREAM_THREADS and OXINFER_STREAM_KEEP
- *(cuda)* streamed prompts as device prefill plans on the GB10
- *(cuda)* Nemotron-H splits send the host blocks' weights to the card for long prompts
- *(cuda)* a split's long prompts send the host layers' weights to the card
- *(cluster)* members say GLM-5.4's layer work to the others
- *(cli)* GLM-5.3 / GLM-5.4 through the engine's session path
- *(glm5)* repack MXFP4 / NVFP4 experts when routed to, not at the load

### Fixed

- *(split)* Nemotron-H's room measured on a block of each kind
- *(gpu)* put back the exact-matmul setting itself, not exact()
- *(ltx)* --transformer distilled is each release's default distilled file
- *(mxfp8)* keep E8M0 scale bytes in place under CUDA too
- *(stream)* whole runs of page-table entries where the GB10 reads the mapping
- *(cluster)* catalog models on no disk estimated as the loader counts them
- *(stream)* map only the experts the GB10 reads, not the streamed units
- *(stream)* the GB10's in-place reads find their pages mapped
- *(glm5)* GLM-5.4's images go to its tower, not to Qwen's loader

### Other

- card-plan KV copies kept between prompts, what sending them costs, Nemotron-H's room
- *(cuda)* the decode trace times the KV rows a step sends up
- *(cuda)* a split's session keeps its card plan's KV copies between prompts
- *(inkling)* kernel tests take the split GEMMs whatever the process says
- clippy 1.101's unnecessary_lazy_evaluations and needless_borrows_for_generic_args
- *(ltx)* LTX-2.3: files, flags, what differs, verification and runs
- *(ltx)* LTX-2.3 reference dumps (tools/ltx23_ref.py) and ltx_check text23
- GLM-5.4 MXFP8 on its real weights, streamed on a DGX Spark
- *(stream)* device-map test checks only what device maps promise
- *(cohere_asr)* device tests use the process's device, never install one
- Gemma 4 E4B decoding with q8 rows of 512 read ahead
- *(kv_q8)* NEON widening and register value sums for CPU q8 decode
- *(cuda)* q8 decode rows at heads of 512 load the next key ahead
- streamed MoE decode, the next layer's experts read ahead (measured, not kept)
- *(cuda)* 1024-token prompt chunks for streamed dense models that do not fit held
- split decode as without the card plan, long prompts still on the card
- *(cuda)* card plans send routed experts in pieces of experts
- *(cuda)* a split's card plan shares the device layers' prompt plan's arena
- *(stream)* the unmapped-part check runs where the kernel maps only what is touched
- Qwen3-30B-A3B streamed prompts measured on the final code
- streamed prompts on the GB10's device, its page tables, the routing thread
- *(cuda)* no read-ahead hint of the next layer's experts in prompts
- CPU q8 attention over widened chunks, before and after
- *(kv)* CPU q8 attention widens key and value chunks into L1 for the f32 kernels
- split prompts on the card, the host layers' weights sent to it
- *(cuda)* the prompt length a card plan pays back from is the model's own
- *(cuda)* card plans keep a layer's routed experts alone in a slot; staged copies where no pages register
- *(cuda)* a card plan sends its weights in units of the largest op, not of a layer
- *(bench)* parity_bench measures on a smaller CUDA card (OXINFER_BENCH_CARD_MB)
- *(glm5)* the lazy-expert test runs where the pool reserves memory lazily
- heads of 512 two to a decode block; q8 prompt tiles a row a thread
- *(cuda)* q8 prompt tiles a row's run a thread, widened between the MMAs
- *(cuda)* heads of 512 two to a decode block over f32 and half rows
- *(metal)* gemma_moe_gpu skips half copies without matrix units
- *(glm)* the CLI's GLM path is the engine's; images reach GLM-5.4's tower
- *(glm)* RadixArk 4-bit releases' lazy experts measured; GLM-5.4 on Metal
- *(glm5)* glm5_check --prompt-tokens N for the steps' prompt
- *(glm5)* repacked experts keep an eighth of RAM by default, not a sixteenth
- *(glm5)* glm5_check streams, runs steps from a load and measures perplexity

## [0.0.50](https://github.com/KarpelesLab/oxinfer/compare/v0.0.49...v0.0.50) - 2026-12-23

### Added

- *(cluster)* placement counts GLM-5.4's work per layer slot
- *(glm5)* session snapshots and the prompt cache for GLM-5.3, -Flash and GLM-5.4
- *(engine)* GLM-5.3 / GLM-5.4 drafts: Inferact's GLM-5.4-DFlash2
- *(glm5)* GLM-5.4's indexer rotates queries and keys (Hadamard)
- *(split)* GLM-5.4's cut outside its loop, looped layers weighed per cycle
- *(metal)* q8 KV copies on the device (gpu_kv=q8)
- *(glm5)* GLM-5.4 video input
- *(model)* compressed-tensors int8 rows and MXFP4 codes in a U8 .weight
- *(glm5)* GLM-5.4's vision tower, image processor and MRoPE image positions
- *(engine)* GLM-5.3 / GLM-5.4 MTP drafting (mtp=1), loop and MTP unit test
- *(glm5)* the MTP layer (DeepSeek-V3.2 predictor) and quantized kv_b_proj
- *(glm5)* GLM-5.4's loop (glm_loop): cycles, damp gates, later cycles' two banks
- *(examples)* rows_bench streams the model with OXINFER_ROWS_STREAM=GB
- *(batch)* a streamed model's batched rows on CUDA's streamed units
- *(cuda)* bf16 matrices 8 bytes off 16 read in place
- *(cuda)* streamed MoE layers in decode plans, experts entered as routed

### Fixed

- *(devcheck)* out of use, compare with a load that never saw the device
- *(split)* measure the whole model's plans before keeping them near the card's size
- *(split)* a split counts its own sessions' KV copies, not another model's
- *(metal)* streamed-unit plans hold the streamer weakly

### Other

- GLM sessions and the prompt cache
- GB10 q8 decode rows asked into L2 by whole lines
- *(cuda)* q8 decode rows' lines asked into L2 whole on the GB10
- the Metal q8 note's references made like for like
- *(gemma)* gemma_moe_gpu's reference on the device's KV precision
- *(metal)* metal_families skips half copies without matrix units
- *(nemotron)* the host's passes on the device's KV precision
- *(glm5)* GLM-5.3's own MTP layer against a reference
- 8-bit KV caches on Metal, measured on the M3 Ultra
- *(metal)* q8 host caches keep the device bits; q8 rings in gpu_gemma_ring
- whole or split near the card's size
- *(split)* whole or split near the card's size on the three paths
- *(glm)* GLM-5.4's device checks (CUDA on a DGX Spark; Metal not run)
- GLM-5.4 in the thread-count, CUDA and Metal products checks
- GLM-5.4 (loop, MTP, vision), its checkpoints and agreement
- *(glm5)* a split GLM-5.4 matches the whole one; advisor entries for GLM-5.4
- *(glm5)* GLM-5.4's vision tower on its real weights; template diff with images
- *(gemma3)* CUDA tower heads padded to 80, as run
- *(gpu)* Gemma 3's tower heads of 72 padded to 80 on CUDA, not 96
- a split's own KV copies, Gemma and Nemotron-H splits checked, KV rows down packed
- *(cuda)* KV rows down as the copies hold them on decode, chain and rows steps
- *(split)* what a Gemma or Nemotron-H split holds, and where it grows
- q8 KV caches with their own kernels, and against llama.cpp's q8_0
- *(cuda)* q8 prompt tiles widened beside the MMAs, a barrier a tile
- *(cuda)* q8 decode attention stages its rows by cp.async, a lane a key
- *(streaming)* streamed decode on Metal after the weak hold, as run
- *(gemma3)* Metal multi-token passes are the one-token steps' bits
- *(gemma3)* Metal image rows again with the float32 tower products
- *(platforms)* the GB10's streamed units take MoE layers, 8-bytes-off bf16, rows
- streamed MoE layers, 8-bytes-off bf16 and batched rows on the GB10

## [0.0.49](https://github.com/KarpelesLab/oxinfer/compare/v0.0.48...v0.0.49) - 2026-12-23

### Added

- *(examples)* kv_q8_check --half measures half rows against f32 the same way
- *(cuda)* q8 KV copies on the device (gpu_kv=q8)
- *(kv)* q8 host caches and CPU attention over them (kv_cache=q8)
- *(cuda)* streamed units in decode plans where the GPU reads host pages
- *(snapshot)* record the KV caches' precision; f32 entries round into half sessions
- *(gemma3)* pan-and-scan
- *(gemma3)* image input
- *(resample)* Pillow's bilinear filter
- *(kv)* half host caches beside half device copies
- *(gguf)* load llama.cpp's Gemma 3 files
- *(qwen3_moe)* routing without renormalization (norm_topk_prob false)
- *(chat)* Qwen3 Thinking-2507 and Qwen3-Coder chat templates
- *(qwen3_moe)* run Qwen3 MoE from safetensors and qwen3moe GGUF files
- *(examples)* kv_half_check --gpu compares the device's f32 and half KV copies

### Fixed

- *(split)* a growing split leaves its KV copies their room
- *(split)* a layer that goes to the host frees its weights on the card
- *(cuda)* streamed-unit plans hold the streamer weakly
- *(split)* a split that finds room, and a model without one waits for it
- *(gemma3)* the vision tower's products in float32 on Metal without matrix units
- *(cuda)* decline graphs with streamed weights up front, and say why
- *(arktts,fish)* the codecs' encoders check that their layers chain
- *(server)* a server that stops waits for its prompt-cache writes
- *(gpu)* f32 host caches where a model's steps stay on the host
- *(split)* size a split's room from its plans, not a fixed 1.5 GiB
- *(cuda)* grow a KV copy in the old one's place when both do not fit
- *(glimmer)* raw prompts start with <|begin_of_text|>
- *(devcheck)* the CPU's half of a comparison on the device's cache precision
- *(gpu)* the hybrid prompts' timings build for the browser module
- *(gemma3)* the first mmproj files' MLP names; the tower's MLP on GPUs
- *(nemotron)* a session's cache precision can be set, the hybrid test's reference as the device's
- *(kv)* f32 host caches without device copies
- *(cuda)* count a sliding layer's whole ring in a split's room
- *(model)* hint a KV cache's room onto huge pages as the allocator does
- *(metal)* one-token attention fused with RoPE reads no stale row
- *(gemma3)* raw prompts start with <bos>; read the old multimodal layout
- *(gpu)* retry a plan without room only once the device has more free
- *(pool)* a panicking job reaches the caller instead of hanging the process
- *(chat)* pick Thinking-2507 and Coder formats from unsloth's GGUF templates
- *(model)* half KV accessor not dead code on macOS builds
- *(fish)* check the codec decoder's layers chain to one channel
- *(longcat_avatar)* refuse a 1x1x1 VAE kernel of another rank
- *(vision)* bound a Qwen or MiniMax vision tower's depth
- *(ltx)* refuse token ids past the text encoder's vocabulary
- *(arktts)* check the codec's layers against each other
- *(ltx, haru)* check the audio decoders' layers chain
- *(longcat_avatar)* check the video VAE's and the DiT's layer widths
- *(janus)* check the VQ decoder's layers and bound the token grid
- *(flux2)* check the embedders, modulations and blocks against the width
- *(kandinsky_sr)* check the blocks' attention and feed-forward widths
- *(sd)* check the UNet's blocks chain along the pass and its skips
- *(qwen_image)* check the VAE's layers chain from image to latent and back
- *(depth_pro)* check the decoder's and the focal estimator's layers chain
- *(bagel)* refuse token ids past the language model's vocabulary
- *(nemotron_image)* refuse an image tokenizer whose patches are not 16 pixels
- *(flux)* bound a SentencePiece T5 tokenizer's sentinel count
- *(cohere_align)* read a tokenizer normalizer that is not an object
- *(tokenizer)* refuse token ids past the model's embedding table

### Other

- *(cuda)* q8 one-token kernel bits against f32 rows below 1,024 keys
- 8-bit KV caches, measured (opt-in gpu_kv=q8 / kv_cache=q8)
- *(cuda)* q8 decode attention a lane a key up to 2048 keys on the GB10
- *(kv)* a q8 prompt group's values read once, not per column block
- *(cuda)* q8 prompt attention tiles staged by cp.async, 8 values a thread
- *(kv)* q8 rows rounded in vector code (AVX-512, AVX2, NEON)
- *(kv)* q8 device copies in the ring test, q8 references under gpu_kv=q8
- *(performance)* what a split gives back, the room its copies keep
- *(split)* what a split holds on the card, and where a growing one stops
- CUDA streamed units on the DGX Spark, measured
- *(tiny)* the dense tiny Qwen3 as a GGUF file
- *(performance)* a split that finds room
- *(split)* a split decided on a card with little room
- *(gemma3)* the vision tower's hidden states layer by layer
- *(gemma3)* the tower's heads padded to 96 on CUDA, flash on Metal
- *(metal)* heads of 65 to 127 on the flash kernel, zero-padded to 128
- *(gpu)* Gemma 3's tower heads of 72 padded to 96 on CUDA, not 128
- *(loader)* fuzz Qwen-Image-Edit and the LFM3 codec, bounded by their seeds
- *(loader)* the shape sweep reshapes every tensor of a big file
- *(gpu)* CPU references on the device's cache precision
- *(gemma3)* the image prompt's KL on CUDA is the half KV copies
- *(performance)* a split's measured room, copies grown in place, half KV rows down
- *(cuda)* prompt steps' KV rows down as half rows, staged by several threads
- *(gemma3)* the tower on CUDA, pan-and-scan, the 12B and 27B
- *(gemma3)* the vision tower as whole passes on CUDA; images together
- *(glimmer)* f32 device caches for the checkpoints held to the CPU's logits
- *(gemma3)* image input
- *(gemma3)* reference script and check for images
- *(performance)* half host caches beside half device copies
- *(cuda)* half host caches keep the device's bits, save and fall back
- *(performance)* long prompts of a split model, and Nemotron-H split
- *(cuda)* split a Nemotron-H model too large for the card between host and device
- *(performance)* the fused one-token attention's masked keys
- *(gemma3)* ring test's Gemma 3 part on Metal again
- *(weights)* Gemma 3 GGUF files
- *(gemma3)* ring test's Gemma 3 part on CUDA only for now
- *(gemma3)* GGUF file in the ring test and the metadata sweep
- *(performance)* sixth round, PairFolds in the grid i-quants, not Q6_K
- *(cpu)* IQ3 rows compiled once per format
- *(cpu)* grid i-quant row pairs sum both rows in one PairFolds
- *(cpu)* no closures in add_groups_by_column
- *(performance)* the Gemma path, recurrent layers and a moving split
- *(cuda)* split a Gemma model too large for the card between host and device
- *(cuda)* split Gated DeltaNet models too, and look at the split again
- *(performance)* decode attention at long contexts on CUDA
- *(cuda)* decode attention reads whole key rows at long contexts
- *(performance)* Metal round 11, the norms' x sums measured, not landed
- *(performance)* models larger than the card, split between host and device
- *(cuda)* split a Qwen-path model too large for the card between host and device
- *(performance)* the third round's UD-IQ3_XXS decode loss found
- *(cpu)* IQ3 row pairs sum both rows' super-blocks in one fold
- *(qwen3_moe)* unnormalized routing and dense-layer layouts checked
- *(qwen3_moe)* the 2507 and Coder releases' templates and runs
- *(qwen3_moe)* Qwen3 MoE support, checks and measured speed
- *(qwen3_moe)* device decode, rows and chains on CUDA and Metal
- half KV copies on CUDA, measured
- *(cuda)* half KV copies on the device (gpu_kv=f16)
- *(performance)* NEON i-quant rows; the x86 IQ3_XXS decode re-measured
- *(neon)* IQ3_S, IQ2_S and IQ2_XS unpacked faster for 2 to 8 tokens
- *(neon)* one-token IQ3_XXS, IQ3_S, IQ2_XS and IQ2_S rows with table signs
- *(loaders)* keep the Fish codec's reshaped tensors
- *(loaders)* keep the vision depth and 1x1x1 kernel cases, skip slow fixtures in the fuzzer
- *(loaders)* sweep tokenizers carried inside weights files
- *(loaders)* keep the tensor shapes that crashed, sweep the new fixtures
- tiny SDXL, Qwen-Image-Edit, Janus understanding, JanusFlow and codec fixtures
- *(loaders)* sweep tokenizer files and tensor shapes
- *(performance)* i-quant rows of one to three tokens, IQ1 in the f32 GEMM
- *(cpu)* no memcpy call and no re-zeroed sums per row pair
- *(cpu)* IQ1_S and IQ1_M rows dequantized with SIMD for the f32 GEMM
- *(cpu)* IQ2_XXS, IQ2_XS and IQ3_XXS signs by a VBMI table lookup
- *(cpu)* IQ3 rows unpack both rows of a pair before their products
- *(cpu)* grid i-quant signs by a masked subtraction
- *(cpu)* sum one to three tokens' super-blocks eight at a time
- *(performance)* prompts' recurrent states and the chunked rule on the GB10
- *(cuda)* the chunked delta rule on unified-memory devices too
- *(cuda)* prompt steps' recurrent states up and down under the kernels
- *(metal)* why rows_bench had no Qwen3-30B-A3B rows; the x sums bounded
- *(cuda)* the ring test's half pass is f32 rows on CUDA, asserted

## [0.0.48](https://github.com/KarpelesLab/oxinfer/compare/v0.0.47...v0.0.48) - 2026-12-22

### Added

- *(model)* cap KV room at the context of Qwen, Mistral 5 and Nemotron-H
- *(metal)* sliding-window caches' device copies as rings
- *(cuda)* sliding-window caches' device copies as rings
- *(chat)* Llama 3.x tool calling, as Meta's chat template writes it

### Fixed

- *(nemotron_image)* refuse a visual vocabulary that ends before it starts
- *(fish)* read a codebook's and a ConvNeXt's sizes from shapes of their rank
- *(lfm3_omni)* check the speech codes, placeholders and codec settings
- *(haru)* bound the latent head's flow steps
- *(arktts)* check the codec's rate and file name in config.json
- *(janus)* refuse a VQ decoder that does not give 384-pixel images
- *(zonos)* check the codec's stages and the speaker encoder's front end
- *(qwen_image)* refuse a VAE config without levels
- *(flux)* refuse T5 token ids past its embedding
- *(sd)* bound the scheduler's timesteps and the CLIP tokenizer against its encoder
- *(chat)* MiniMax-M1 writes each tool result as its own turn
- *(chat)* Llama 3's template date and two calls in one reply
- *(cuda)* the chunked Gated DeltaNet rule on discrete cards by default
- *(flux)* require three rotary axes
- *(lfm3_omni)* refuse head counts, roundings and sizes that divide by zero
- *(omnigen2)* refuse a feed-forward rounding of 0
- *(zonos)* check the condition count before allocating its buckets
- *(haru)* check the codec's latent width and ratios against its weights
- *(arktts)* keep the semantic and end tokens within the vocabulary
- *(bagel)* refuse a SigLIP head count that does not split its width
- *(moss_image)* check the transformer's config against its weights
- *(nemotron_image)* bound the tokenizer's layer count and clamp range
- *(sd)* check the UNet's config against its weights
- *(flux)* check FLUX.1, Chroma and Step1X-Edit transformers against their configs
- *(demucs)* bound the checkpoint's context, norm groups and sample rate
- *(snac)* refuse a codebook stride of 0
- *(depth_pro)* tap four different blocks, in order
- *(whisper)* refuse special tokens past the vocabulary
- *(cluster)* hold a peer's whole answer up to what its endpoint may answer
- *(config)* a Pixtral tower's heads split in four for its 2-D RoPE
- *(media)* refuse a JPEG whose header claims more than its data holds
- *(cluster)* search a held answer's events once, and hold at most 1 MB
- *(gguf)* bound DeepSeek V4.1's hyper-connection and engram metadata
- *(media)* check the image, video and audio families' configs against their weights
- *(cli)* read Llama 3 replies with the declared tools, on the command line and in the browser
- *(cluster)* bound the request counts read from a member's state
- *(media)* refuse images whose header claims more than their data holds
- *(snapshot)* refuse a turn count past the snapshot's tokens
- *(config)* bound the families' sizes and check what they divide by
- *(torch)* bound pickle copies and nesting, check zip and tensor arithmetic
- *(server)* report the prompt's usage in Anthropic's message_start
- *(chat)* declare and call tools with Qwen2.5 as its template does
- *(chat)* LongCat's results before a user message, and its kept reasoning
- *(chat)* Inkling-2's results before a user message, its and Glimmer's past turns
- *(chat)* keep Mistral Large 4's reasoning in past replies
- *(chat)* keep Gemma 4's reasoning in the current tool loop
- *(chat)* keep Ripple's, MiniCPM5's and Ergo's reasoning in past replies
- *(chat)* keep Raon's reasoning in past replies
- *(chat)* keep GLM-5.3's reasoning in past replies
- *(chat)* MiniMax M3 / M3.1 system turn and past replies as their templates
- *(chat)* keep MiniMax M2's reasoning in the current tool loop
- *(chat)* keep Granite 4's reasoning in the current tool loop
- *(chat)* keep LFM3's reasoning in the current tool loop
- *(chat)* a line break between Qwen3's reply text and its first call
- *(chat)* write a past reply's reasoning where Qwen's templates keep it
- *(chat)* take back Gemma 4's open thought channel after tool results
- *(chat)* write Mistral's past tool call arguments as its template does
- *(chat)* no </s> between Mistral's tool results and a following user message

### Other

- *(metal)* barrier between K-quant q/k/v matvecs in steps of 6+ rows
- *(metal)* sliding-window rings with half KV copies, steps across the wrap
- *(sessions)* Llama 3.1 and 3.3 keep their template's fixed date
- *(tool-calling)* Llama 3 date and calls, the differences left
- *(performance)* RTX 5080 prompts, chunked delta rule and the down GEMMs' input
- *(cuda)* int8 GEMMs of 128 outputs and fewer take the 64-row tile
- *(cuda)* prompt gate / up pairs round their output for the down GEMM
- *(cuda)* the int8 GEMM's activation rows copied a sector at a time
- *(cuda)* the prompt's Gated DeltaNet rule in chunks of 32 tokens
- *(membench)* usage line in code so rustdoc does not read a link
- *(loaders)* do not remove a configuration file's top level
- *(loaders)* load released checkpoints of the families checked against their configs
- *(loaders)* fuzz the image, video and audio folders' configs too
- *(loaders)* sweep the Janus language model's config
- *(loaders)* sweep the Orpheus speech model's configs
- *(loaders)* sweep the LFM3 config
- *(loaders)* sweep the Fish Audio tower's config
- *(loaders)* sweep the Qwen-Image transformer's config
- *(loaders)* sweep the Demucs checkpoint's constructor arguments
- *(loaders)* sweep Whisper, Depth Pro, SNAC, the voice isolator and OCRia
- *(gguf)* sweep the Nemotron GGUF's metadata, its tokenizer included
- *(cuda)* attention kernel tests pass the ring in their parameters
- *(performance)* RTX 5080 rounding in the epilogues, cut draws past 8192 candidates
- *(cuda)* no gate / up pair rounding its output on unified memory
- *(cuda)* batched rows' logits come down in pieces, copied on meanwhile
- *(cuda)* rank a cut draw's candidates past the first 8192 on the device
- *(cuda)* round the attention's and the gate / up pair's outputs in their own launches
- device rings for sliding-window caches, KV room at the context limit
- *(kv)* no KV room past the context length
- *(loaders)* change a copy of the media folder for each bad-size case
- *(performance)* IQ2 / IQ1 grids in registers, IQ3 at 8 tokens, aarch64 key tiles
- *(cpu)* score key tiles in the aarch64 prompt attention
- *(cpu)* IQ2 and IQ1 rows with grid codes looked up in registers
- *(performance)* RTX 5080 launches that wait less, 8192 candidates
- *(cuda)* no programmatic edges into matvecs and GDN kernels on unified memory
- *(cuda)* rank up to 8192 candidates of a sampled pass on the device
- *(cuda)* programmatic dependent launch in recorded decode steps
- *(cuda)* a norm and its matvec's int8 rounding in one launch
- *(cuda)* expect declined Qwen3.5 chains where states update in place
- *(tool-calling)* Llama 3's calls, and the template table with images
- *(chat)* compare images' real markup with the templates'
- the chat formats against the models' templates, message_start's usage
- *(chat)* a differential check of the chat formats against the models' templates
- *(sessions)* sliding-window caches keep every position, a design note
- *(kv)* grow KV caches by an eighth, not to the next power of two

## [0.0.47](https://github.com/KarpelesLab/oxinfer/compare/v0.0.46...v0.0.47) - 2026-12-21

### Fixed

- *(hf)* refuse hub file names that leave the repository's cache folder
- *(config)* refuse implausible layer counts and an overflowing engram size
- *(tokenizer)* bound tiktoken / Tekken vocabularies that would not finish loading
- *(safetensors)* check header lengths, entries, shard names and MLX parts
- *(gguf)* refuse damaged headers instead of panicking or over-allocating
- *(server)* watch only streamed bodies for a client that left on Windows
- *(metal)* keep matrices under 256 rows on one row in the batched rows
- *(chat)* render a user message after tool results without an empty reply
- *(chat)* close the thinking block before a past reply in thinking mode
- *(chat)* read the CLI's and the browser build's tool calls outside the reasoning
- *(server)* cancel a generation when its client leaves, written to or not
- *(generate)* keep a raw completion's text after a call token
- *(ocr)* hold streamed text until a byte run reads again
- *(server)* take more than 16 stop_sequences on /v1/messages
- *(tokenizer)* match the first of added tokens that read the same
- *(server)* report the logprob of a token a stop sequence cuts
- *(chat)* read tool calls only outside the reasoning
- *(generate)* hold streamed text until a byte run reads again
- *(server)* reject a repetition penalty that is not positive
- *(sampler)* never draw a zero-probability token from pairs
- *(tools)* end Gemma call parsing at an unclosed list

### Other

- a bounded loader fuzzer over the families' tiny fixtures
- *(performance)* measure several-token passes, IQ3 / IQ2_XXS rows and aarch64 half caches
- *(cpu)* half KV caches in the aarch64 NEON prompt attention
- *(cpu)* IQ2_XXS rows with VNNI
- *(cpu)* IQ3_XXS and IQ3_S rows with VNNI, grid entries looked up in registers
- *(cpu)* Q8_0 and Q6_K row kernels on 3 to 7 tokens, pairs for every format
- *(cpu)* decode 3 to 7 tokens of blocks of 32 with the VNNI row kernel
- *(cuda)* less host time after batched steps
- *(cuda)* faster sampled picks, keep chains through host picks
- *(cuda)* chain sampled replies on the device
- *(metal)* correct the barrier count in the column ranges' comment
- *(performance)* record Metal round 8 (batched rows, fewer stages)
- *(metal)* place multi-token decode plans' barriers by columns
- *(metal)* run the batched rows' MoE blocks in three stages
- *(performance)* record Metal round 7 (batched rows) on the M3 Ultra
- *(metal)* pick the batched rows' matvec kernels measured on the M3 Ultra
- *(performance)* measure x86-64 int8 GEMM scaling, prompt attention and blocks of 32
- *(cpu)* decode blocks of 32 with VNNI on x86-64
- *(cpu)* split the int8 GEMM's last wave of row blocks in halves
- *(cpu)* vector exp, side-by-side softmax sums and KV-head order in prompt attention
- *(cpu)* align the int8 GEMM's activations to cache lines
- *(cpu)* round the int8 GEMM's activations inline and in more tasks
- *(performance)* record Metal round 6 (fewer stages) on the M3 Ultra
- *(metal)* check the three-stage MoE blocks against the separate stages
- *(metal)* run a MoE block's routing and shared expert in three one-token stages
- *(performance)* record Metal round 5 (routed experts) on the M3 Ultra
- *(metal)* spread the routed experts' gate / up rows over a SIMD-group per chunk round
- *(metal)* stage the grouped GEMM tiles' token rows in threadgroup memory
- *(cuda)* bring step logits down through page-locked memory
- *(cuda)* chain greedy decoding passes on the device
- *(performance)* measure x86-64 i-quant decoding, Q2_K prompts and prompt attention
- *(cpu)* block prompt attention and score key tiles on x86-64
- *(cpu)* take Q2_K rows into the int8 prefill GEMM on x86-64
- *(cpu)* unpack the grid i-quants and IQ1 in registers on x86-64
- *(generate)* decode only the new tokens of a streamed reply
- *(performance)* record Metal round 4 on the M3 Ultra
- *(metal)* run Inkling's short gate rows on the short-row matvec
- *(metal)* read large Q4_K and Q5_K matrices two rows a threadgroup on M3

## [0.0.46](https://github.com/KarpelesLab/oxinfer/compare/v0.0.45...v0.0.46) - 2026-12-20

### Fixed

- *(tokenizer)* keep vocabulary exports deterministic

### Other

- *(performance)* measure Qwen4 expert reuse and prompt encoding
- *(lamq)* retain frequent decode experts in small GPU caches
- *(lamq)* favor frequently routed experts across prompt chunks
- *(lamq)* protect batched expert hits in CUDA and Metal caches
- *(tokenizer)* reuse BPE results within long prompts
- *(cuda)* specialize the Gated DeltaNet recurrence for 128×128
- *(qwen4)* report batched Metal throughput on both M3 checkpoints
- *(tokenizer)* build Tekken and tiktoken tables directly from ranks
- *(performance)* measure Q8_0 decode on x86-64
- *(cpu)* decode eight GGUF Q8_0 blocks at once with VNNI
- *(metal)* use both halves of each SIMD group for Qwen4 expert sums
- *(metal)* trim empty SIMD groups from batched Qwen4 Q8_0 projections
- *(cuda)* use smaller tiles for lightly routed int8 experts
- *(performance)* measure Q6_K decoding on two Q4_K_M models
- *(cpu)* decode Q6_K rows with AVX-512 VNNI
- *(gguf)* build tokenizer tables directly from the header
- *(changelog)* render the start token as inline code

## [0.0.45](https://github.com/KarpelesLab/oxinfer/compare/v0.0.44...v0.0.45) - 2026-12-20

### Added

- *(nemotron)* requests at once read the weights once on the CPU too
- *(nemotron)* requests at once share a device step, on CUDA too
- *(advisor)* Cascade 3 in the catalog, Nemotron-H as decoding on CUDA
- *(cuda)* Nemotron-H decodes on CUDA plans
- *(chat)* Nemotron-H conversations are rendered as each release's template

### Fixed

- *(mistral5)* stop prelocking experts when memory gets tight
- *(server)* poll before retryable TCP reads on Windows
- *(cluster)* stop waiting for a missing split worker at load
- *(split)* release the listener when its worker is dropped
- *(server)* count prompt tokens with the saved conversation date
- *(engine)* report CPU for Nemotron-H kept off the GPU
- *(nemotron)* a unified-memory device takes the model only if it fits
- *(nemotron)* decode steps round activations in three planes, not one
- *(cuda)* staged matvecs read a Q8_0 row that ends inside a superblock
- *(nemotron)* the image and speech models' loads check the device
- *(advisor)* Nemotron-H's --quant q4 reads 2.85 GB a token, not 1.81
- *(server)* no empty text block after a /v1/messages thinking block
- *(nemotron)* a copy saved with --quant q4 keeps its table in q8
- *(nemotron)* --quant q4 keeps the matrices every token reads in q8
- *(cli)* --raw on Nemotron-H starts with `<s>` too
- *(nemotron)* a raw completion starts with `<s>`, as the tokenizer has it
- *(nemotron)* a checkpoint saved with --save-quantized loads
- *(nemotron)* a split GGUF's later blocks are read as what they are
- *(nemotron)* GGUF shapes written with four sizes load
- *(chat)* a conversation keeps the date of its first turn
- *(chat)* a prompt's date is one clock, pinned where tests run
- *(cluster)* a request back from a peer is not shown as still there
- *(cluster)* a client that leaves ends its request sent on to a peer
- *(server)* a kept connection does not hold a server that stops
- *(cluster)* the cluster's waiting reads end where no read wakes
- *(cluster)* a cancel frees a forwarded request where no read wakes
- *(test)* every wait of the cluster tests has a deadline

### Other

- *(glimmer)* time batched steps and draft verification on M3
- *(minicpm)* check CUDA q8 and q4 prefill on released weights
- *(qwen4)* separate CPU kernel gains from full decoder timings
- *(cuda)* check model unload by allocation ID
- *(qwen4)* measure routed experts on the Threadripper
- *(mistral5)* compare the updated indexers on a second Spark
- *(mistral5)* measure CUDA index selection on a DGX Spark
- *(glimmer)* record batched Metal timings on two full-width layers
- *(test)* use fixed-width slices for the indexer reference
- *(metal)* keep exact NVFP4 codes in half on M3
- *(metal)* benchmark NVFP4 multi-token matvecs
- *(cpu)* multiply Q4_K and Q5_K rows with AVX-512 VNNI
- *(cuda)* show the scaled limit for Mistral 5 GGUF steps
- *(mistral5)* time long-context index selection on CPU and CUDA
- *(cuda)* spread Mistral 5 index keys over all shared banks
- *(mistral5)* score two indexer heads per key on the CPU
- *(nemotron)* Transcribe and the Q4_K_M GGUF on CUDA, the prompt plan
- *(cuda)* --quant q8 / q4 routed experts run on the prefill plan
- *(nemotron)* the decode kernels' rounding, the image model on CUDA
- *(nemotron)* the planes' doc comment links the graph's field
- *(nemotron)* Cascade 3, the CUDA plans and requests at once
- *(nemotron)* up to 15 quantized sessions a pass on the CPU
- *(advisor)* Cascade 3 calls tools with thinking on
- *(nemotron)* replies after other requests, as q8 and q4 on the device
- *(cli)* --keep-reasoning's help reads as one sentence again
- *(test)* the fixture's chat config is built in one expression
- *(nemotron)* Cascade 3's config, replies and requests on tiny models
- *(sessions)* what a turn two days later reuses, measured
- *(engine)* a reply that is not the expected one says what differs
- *(threads)* Muse Glimmer's forms and a pool of four threads
- *(test)* the servers a cluster test started are a struct

## [0.0.44](https://github.com/KarpelesLab/oxinfer/compare/v0.0.43...v0.0.44) - 2026-12-19

### Added

- *(glimmer)* the NVFP4 form on Metal
- *(metal)* decode matvec kernels for NVFP4 blocks

### Fixed

- *(test)* an empty range is pinned on every system
- *(advisor)* Muse Glimmer decodes on the device's plans
- *(glimmer)* a drafter's prompt plan computes the plain one's norms
- *(cli)* Glimmer image and --draft without the prompt cache
- *(glimmer)* raw continuations return their text and logprobs
- *(test)* GGUF experts on the host are held to the CPU over the format
- *(test)* cuda_products_check keeps Mistral 5's experts on the host
- *(cuda)* in-place ggml rows only at widths the kernels read whole

### Other

- *(deepseek)* the 1214 Uncensored IQ2_XXS build with CUDA
- *(glimmer)* the four forms on an M3 Ultra
- *(metal)* a drafter's prompt of the NVFP4 layout is the plain one's bits
- *(advisor)* Muse Glimmer on an M3 Ultra
- *(mistral5)* the default for GGUF experts on a CUDA device
- *(mistral5)* GGUF experts on the device in steps, host in long passes
- *(mistral5)* GGUF experts on the device, not yet measured on real weights
- *(cuda)* cuda_products_check as master has it
- *(batch)* a step between two prompt passes, the lock on its thread
- *(mistral5)* GGUF experts, prompt rows and indexer scores on CUDA
- *(batch)* short prompts that wait together read as one pass
- *(glimmer)* bf16 on its weights
- *(deepseek)* the 1214 Uncensored IQ2_XXS build on the weights
- *(lora)* the Metal plan's refusal, run on an M3 Ultra

## [0.0.43](https://github.com/KarpelesLab/oxinfer/compare/v0.0.42...v0.0.43) - 2026-12-19

### Added

- *(glimmer)* the advisor's device rule, save-quantized, the GGUF repo
- *(glimmer)* the vision tower, images in every release's layout
- *(glimmer)* device tests, a Metal kernel for the quantized MLP inputs
- *(dspark)* DFlash-2 drafts, Muse Glimmer's drafters
- *(glimmer)* grammars for its replies, the engine's session tests
- *(cuda)* NVFP4 blocks in the device plans, the quantized MLP inputs
- *(glimmer)* the NVFP4 release's weights and quantized activations on the CPU
- *(chat)* Muse Glimmer's chat format
- *(glimmer)* Muse Glimmer's decoder on the Gemma engine
- *(examples)* ggml_quant_check deq, raw blocks to floats
- *(lora)* adapters on DeepSeek V4 and V4.1
- *(hf)* link a part the cache holds under another name
- *(mistral5)* quantized releases kept whole, host steps where faster
- *(mistral5)* experts given back under pressure return on Metal
- *(mistral5)* a release kept whole for Metal, experts given back
- *(mistral5)* the steps on Metal as a few command buffers
- *(mistral5)* the FP8-scaled matrices as FP8, on request
- *(advisor)* Mistral 5 Nano and Flash in the catalog
- *(mistral5)* concurrent replies step as one pass, the weights read once
- *(mistral5)* a release's MXFP4 experts are read where they are stored
- *(mistral5)* --save-quantized copies of a release
- *(mistral5)* speculative decoding with the MTP head
- *(mistral5)* image input through the Pixtral tower
- *(mistral5)* session snapshots for the prompt cache
- *(mistral5)* tiny GGUF fixtures, session tests, hub layout
- *(mistral5)* tokenizer, chat format, engine family, GGUF dialects
- *(mistral5)* the trunk of Mistral 5 Nano and Flash

### Fixed

- *(test)* a test process may hold more than a shell's 256 descriptors
- *(glimmer)* the NVFP4 form's passes stay on the CPU on Metal
- *(glimmer)* exact products for the NVFP4 form's passes on Metal
- *(glimmer)* the NVFP4 form's three planes whatever a dense model's are
- *(glimmer)* an mmproj file's query and key rows are in pair order
- *(cli)* a line break between a reply's reasoning and its text
- *(mistral5)* memory pressure watched while Metal keeps the experts
- *(mistral5)* a 4-bit GGUF file's steps stay on the CPU on Metal
- *(mistral5)* a load right after another is kept whole on Metal too
- *(mistral5)* the boxed matvec in the operation itself
- *(devcheck)* the logits criterion without a negated comparison
- *(devcheck)* an asked-for streamed check reaches the pass the device takes
- *(doctor)* a streamed checkpoint's passes on a CUDA device are compared
- *(gemma)* two activation planes for a dense model's CPU decode kernels
- *(devcheck)* a wrong device behind a distribution that does not move
- *(test)* pages are not locked on Windows, the empty range neither
- *(cuda)* lock the pages of MXFP4 matrices the device reads in place
- *(gpu)* the builds without CUDA, and a doc link
- *(mistral5)* the load's check on a card smaller than the model
- *(test)* the dispatch guard's source test reads a CRLF checkout
- *(test)* a host name that changes between two reads fails no cluster test
- *(metal)* the dispatch log goes to stderr itself
- *(metal)* every dispatch is held to its pipeline's limit
- *(devcheck)* the CPU's own rounding no longer takes a sound device out
- *(devcheck)* a streamed checkpoint's check compares its prompt products
- *(safetensors)* a tied table keeps the bf16 copy its head was quantized from
- *(kernels)* the hybrid SME prefill lays its blocks out for 16 threads
- *(sd)* group normalization sums in chunks of the image's size alone
- *(whisper)* cross attention sums in chunks of the audio's length alone
- *(inkling)* a reply's bits no longer follow the thread count
- *(devcheck)* a flat distribution no longer hides a wrong device
- *(devcheck)* a load's check that compared nothing says so in the status
- *(devcheck)* a product pass that takes the device 5 s is not run twice
- *(test)* the tiny GLM-5 writer's generator is its own
- *(devcheck)* Metal's other families, and a family left out says so
- *(devcheck)* CUDA checks the families without a decode plan
- *(cuda)* a wrong device is wrong in every product of a host pass
- *(devcheck)* rows the host computed are not rows of the comparison
- *(devcheck)* Mistral 5's load goes straight to its product pass
- *(devcheck)* a model without a decode plan is checked by its products
- *(test)* Metal's Mistral 5 test builds without the media feature
- *(mistral5)* the vision tower's products as the model's on Metal
- *(metal)* doctor says a GPU without matrix units has none
- *(mistral5)* float32 products on a Metal GPU without matrix units
- *(mistral5)* GGUF tensors padded to four dimensions load
- *(mistral5)* a long verification pass is its tokens' steps
- *(pixtral)* a params.json with a size of 0 is an error, not a division
- *(gguf)* a folder of one MTP head is that head, fork files find theirs
- *(cli)* the decode rate with a model's own drafting head counts tokens
- *(mistral5)* a quantized copy's MTP head is found
- *(hf)* parts named after a whole file resolve for org/repo:QUANT
- *(mistral5)* releases are mapped, short passes are their tokens' steps
- *(mistral5)* drafting rounds go back inside their verification pass

### Other

- *(metal)* the NVFP4 layout as a user loads it
- *(metal)* is_multiple_of in the quantizer test's values
- *(glimmer)* INT4 on its weights, NVFP4 on the int8 matvecs
- *(cuda)* NVFP4 blocks on the int8 matvecs
- the adapters' family list on one line
- *(glimmer)* the model page, the catalog, what was measured
- *(glimmer)* the fast prompt plan stays the default for the NVFP4 form
- *(ripple)* a CUDA device's NVFP4 kernel may take its prompt products
- *(metal)* Muse Glimmer among the families when asked; the help's lines
- *(hf)* Muse Glimmer's GGUF repository by its quant names
- *(server)* Muse Glimmer's concurrent chats, drafter and tools
- *(glimmer)* the quantizer's definition, the layouts, pictures
- *(ripple)* the NVFP4 checkpoint's activation scales as a deviation
- *(deepseek)* which specs were resolved
- *(deepseek)* the link on the real 110.6 GB part
- *(deepseek)* AtomicChat's 1214 GSQ-RCO and Uncensored builds
- *(mistral5)* the steps, the experts and long prompts on Metal
- *(mistral5)* a prompt's routed experts on the Metal device
- *(mistral5)* mapped pages the system dropped, read in place on Metal
- *(mistral5)* the Metal steps without their experiments' switches
- *(mistral5)* the Metal recurrence a few elements a thread
- *(mistral5)* Metal step kernels a few elements a thread
- *(mistral5)* the recurrences of a step on the Metal device
- *(mistral5)* a boxed matvec in the Metal steps' operations
- *(cuda)* Mistral 5's load check on a card with its own memory
- *(devcheck)* streamed checks on real weights, CellGemma in two planes
- *(mistral5)* the steps on a CUDA device, long contexts, a discrete card
- *(cuda)* the experts' pages locked on fault
- *(cuda)* a doc link to a private function
- *(mistral5)* the indexers' scoring at long contexts
- *(mistral5)* mistral5_check with the binary's allocator
- *(mistral5)* a release's routed experts on a DGX Spark's device
- *(mistral5)* the profile of a long prompt in mistral5_check
- *(cuda)* MXFP4 matrices read where the host has them
- *(mistral5)* the stored trunk is not FP8 values
- *(cuda)* up to eight rows a matvec_rows submission
- *(cuda)* matvec rows in the caller's buffers on a DGX Spark
- *(mistral5)* mistral5_check --long on a checkpoint without a tokenizer
- *(mistral5)* a GGUF file's steps on a CUDA device
- *(mistral5)* q8 and q4 steps on the CUDA device too
- *(mistral5)* the FP8 trunk on a CUDA device
- *(mistral5)* long prompts and the FP8 grid in mistral5_check
- *(mistral5)* a step's trunk products run on a CUDA device
- *(metal)* a first start compiles less; kernels at lower thread limits
- *(inkling)* sampled chains are the host's where the device cannot draw
- *(whisper)* the cross attention's chunks no longer go by the threads
- *(platforms)* what the device check compares now, and the thread count
- *(devcheck)* the module and the report say both remedies
- *(devcheck)* the q8 and q4 figures hold with the runners' kernels
- *(metal)* where a Mac's 13 s of start went, and what is kept now
- *(devcheck)* Metal's product check in q8 and q4 too
- *(metal)* the kernel libraries are compiled once per machine
- *(mistral5)* Flash on its released weights on a DGX Spark
- *(devcheck)* every family without a decode plan, measured
- *(mistral5)* the load's device check on Nano on a DGX Spark
- *(devcheck)* the check of the families without a decode plan
- *(mistral5)* Nano on a Mac Studio M3 Ultra, measured
- *(mistral5)* Metal's products on q8 and q4 weights too
- *(mistral5)* the prompt's products on Metal against the CPU's
- *(mistral5)* mrfakename's Nano Q3_K_M (the fork's layout) on a DGX Spark
- *(mistral5)* Nano's IQ2_S GGUF on a DGX Spark
- *(mistral5)* prompt lookup's figures after step-exact verification
- *(sessions)* Mistral 5 among the families with prompt cache snapshots
- *(mistral5)* the model page, measured on a DGX Spark
- *(mistral5)* no link to a private item in repacked_bytes
- *(mistral5)* in-place experts on the grouped GEMM and a NEON row kernel
- *(mistral5)* lint fixes, Mistral 5 in the help of --mtp, --mmproj, --no-stream
- *(mistral5)* the MTP head against the numpy reference
- *(mistral5)* concurrent chats and both chat endpoints on the tiny model

## [0.0.42](https://github.com/KarpelesLab/oxinfer/compare/v0.0.41...v0.0.42) - 2026-12-18

### Added

- *(devcheck)* the load's device self-check runs by default on CUDA
- *(gguf)* tensors the loader does not read are said, or refused
- *(platform)* OXINFER_EMULATE_MEM_GB reads as the machine's memory
- *(server)* places on a card can be taken in turns (place_rotate)
- *(web)* the Status view says when a model decodes on the host for want of room
- *(inkling)* sessions on the CPU run as rows of one pass
- *(qwen)* Qwen4's concurrent requests share a CPU step
- *(metal)* Inkling-2's profile covers the passes of rows
- *(metal)* Qwen4's concurrent requests run as rows of one step

### Fixed

- *(batch)* the burst's wait builds with the browser's clock
- *(metal)* Qwen3.5's delta rule on a GPU that takes fewer threads
- *(pool)* a first token read as a step has the prompt's head
- *(pool)* first tokens go before the rows of older replies
- *(pool)* a lone request's first token is the row's, and comes first
- *(server)* the model unloaded for device room is one that holds some
- *(pool)* a first token read as a row is given at once
- *(server)* a request left to the host for want of device room says so
- *(metal)* a failed step of a recurrent model runs again
- *(metal)* a failed Inkling-2 pass runs again on the device
- *(inkling)* out of use, the device leaves a CPU load's bits
- *(metal)* declared buffers are bound in the rows' RoPE and folded attention
- *(metal)* the multi-token RoPE kernel has its half-row buffers bound
- *(metal)* a wrong or failing device is caught on every family's path
- *(gpu)* the pass's product floor builds without CUDA, its test waits
- *(devcheck)* a command-line check asks for room, a check left out says so
- *(cuda)* idle sessions' KV copies make room on unified memory too
- *(rows_bench)* OXINFER_ROWS_KV=f16 on a device says why, no panic
- *(nemotron)* Metal prompt passes under 32 tokens take the plan
- *(pool)* a lone CPU request decodes at the one-token step's pace
- *(server)* a GGUF in parts is on disk, its context known before a load
- *(moe)* batched rows past 7 keep the experts on the decode kernels
- *(deepseek4)* V4.1's CUDA passes under 1,536 tokens round less
- *(cuda)* the FLUX kernels' GELU keeps a negative gate's digits
- *(metal)* a failed pass leaves the session whole; self-check at load
- *(web)* the opencode snippet declares what each model takes
- *(server)* read the image shapes clients send, refuse by model name
- *(engine)* reset gives the memory back, start_over keeps the buffers
- *(spec)* one slow plain step no longer prices plain decoding out
- *(spec)* a drafter reads its prompt as plain decoding does
- *(cuda)* a request waits for its plan's room, the card is every model's
- *(inkling)* a training gradient no longer depends on the thread count

### Other

- the delta rule on the runner's GPU after the fix
- threads a threadgroup on Metal, the families without residency sets
- *(metal)* the families' test on a GPU without residency sets
- *(pool)* the burst tests keep their contexts under 512 positions
- *(server)* the burst on an M3 Ultra, Metal and CPU
- *(pool)* the burst tests hold the steps until every first row waits
- *(server)* a lone request before and after
- requests that come together, Qwen4 and Inkling-2 through the server
- *(inkling)* a device checkpoint is one transfer, not 656
- *(gemma)* the renewed session's test without the chain test's leftovers
- *(pool)* the burst's wait follows the last step's time
- *(gemma)* a prompt that starts over keeps its session's caches
- *(pool)* requests that come together read shared prompts once
- *(metal)* the DSpark families verify with the exact kernels
- Qwen3.8-27B with failed command buffers, the clean reply's bytes
- *(metal)* the families test's header says what it asserts now
- the states-aside switch, Inkling-2's caches once the device left
- where exact DSpark verification's time goes on the M3 Ultra
- failed passes run again on the device; Qwen3.8 under doctor
- *(metal)* the clean run's bits or the named error, any prompt
- the MTP and DSpark rounds timed, 8 CPU rows on the M3 Ultra
- rows through the server, the KV room on unified memory, the floors
- *(raon)* short passes' products on the device on unified-memory CUDA
- short Nemotron passes, a lone CPU request, 8 CPU rows, opencode limits
- *(gpu)* more than 8 rows a step are steps of at most 8 on CUDA
- *(cuda)* prompt attention at head dimension 512 on the tensor cores
- *(weights)* the tensors a GGUF load does not read
- *(performance)* what puts Qwen3.8-27B's rows at 15 to 22 tok/s
- *(gpu)* more than 8 rows a step run as steps of 8, not one by one
- V4.1's short CUDA passes, the precise prompt model by model
- *(inkling)* what the exact CUDA prompt costs and what it gives
- *(gemma)* the precise prompt's time a token, from 250 tokens
- the precise CUDA prompt by length on Gemma 4 26B-A4B and Qwen4
- routed experts of four more formats on int8, the FLUX GELU
- *(cuda)* routed experts in Q2_K, Q3_K, IQ4_NL and Q4_0 on int8
- *(metal)* the device self-check, failed passes, oxinfer doctor
- images from clients, and what opencode needs to send them
- short passes, starting over and a drafter's bits, measured
- *(qwen)* a session that starts over keeps its buffers
- an example that times a conversation's next turn
- *(cuda)* name the type of an idle hook's session list
- *(server)* the sixth round of requests waiting for room
- Qwen4 and Inkling-2 rows on Metal and the CPU, Raon checkpoints

## [0.0.41](https://github.com/KarpelesLab/oxinfer/compare/v0.0.40...v0.0.41) - 2026-12-17

### Added

- *(web)* a wait for room on the card is shown as one
- *(qwen4)* list OpenUncensored's Qwen4 and the other GGUF repos
- *(server)* log the adapters a model loads with
- *(gguf)* take a release's MTP sidecar for --mtp
- *(lora)* directional-edit files as run-time adapters

### Fixed

- *(cuda)* a full card no longer sends a model to the host for good
- *(cuda)* a copy that grows alone lets go of the old one first
- *(cuda)* a drafted session's copies share the card's room too
- *(gguf)* split merged Qwen4 weights in later parts of a split file

### Other

- *(server)* the fifth round of requests waiting for room

## [0.0.40](https://github.com/KarpelesLab/oxinfer/compare/v0.0.39...v0.0.40) - 2026-12-17

### Added

- *(metal)* MTP and lookup rounds are verified exactly by default
- *(engine)* a prompt is not cut below prompt_cut_min tokens
- *(inkling)* room on the card a step at a time, waits for the rest
- *(testdir)* one parent directory for temporary files
- *(rows_bench)* the steps far from the median are counted
- *(batch)* say why a Qwen model's rows ran one after the other
- *(cuda)* Qwen4's concurrent decode steps as rows of one device step
- *(cuda)* GGUF experts of a streamed DeepSeek prompt on the device
- *(cuda)* the generic graph carries its model's planes
- *(examples)* qwen_greedy_dump compares two runs' logits
- *(deepseek)* two-plane prompt passes on x86-64 as on aarch64
- *(kernels)* two and three int8 planes in the prompt GEMM, x86-64 too
- *(deepseek)* V4.1 on Metal batches concurrent sessions' decode steps
- *(examples)* planes_check, decode planes against the float pass
- *(inkling)* three planes on every CPU, exact prompt kernels
- *(qwen)* three planes and exact prompts for routed Qwen4 on the CPU
- *(kernels)* plane row runs, a model's own prompt GEMM
- *(deepseek)* deepseek4_check --split runs a prompt's tail as steps
- *(cli)* --verify and --refetch for the cached files of a model
- *(hf)* cached files verified, recorded and checked against the hub
- *(inkling)* CPU decode activations in int8 planes
- *(quant)* int8 activation planes in the CPU decode kernels
- *(deepseek)* unsloth/DeepSeek-V4.1-Flash-1214-GGUF in the catalog
- *(inkling)* inkling2_bench --part tells which side rounds
- *(inkling)* inkling2_bench --exact tells KL, --part the parting
- *(server)* return_token_ids gives the fed prompt's tokens
- *(deepseek)* appended turns carry the reminder and the task
- *(cli)* --latest-reminder, --task and --keep-reasoning for DeepSeek
- *(deepseek)* reminders, tasks, response format and kept reasoning
- *(metal)* MXFP4 routed experts in the DeepSeek V4.1 GPU decode
- *(cli)* several -p place the --image files among the texts
- *(deepseek)* keep a message's text and images in order for V4.1
- *(hub)* tell a repository's default draft by its GGUF header
- *(cli)* --reasoning-effort; text runners refuse marked formats
- *(server)* reasoning sent back, effort and tool namespaces for DeepSeek
- *(chat)* DeepSeek conversations as the encoders render them
- *(hub)* fetch a GGUF repository's DSpark draft with the model
- *(deepseek)* image input for DeepSeek V4.1 in the CLI, engine and server
- *(deepseek)* vision tower and image processor of DeepSeek V4.1
- *(deepseek)* V4.1 DSpark draft on the Metal decode path, docs
- *(deepseek)* DSpark draft stages of DeepSeek V4.1
- *(engine)* tokenize chat prompts by their parts on every path
- *(chat)* prompts in parts, DeepSeek V4.1 marks its control tokens
- *(tokenizer)* encode text with no added token matched
- *(deepseek)* DeepSeek-V4.1-Flash-1214 in the catalog, resolver test and docs

### Fixed

- *(engine)* prompt_cut_min is off by default
- *(huge_alloc)* the back-off constants are Linux's only
- *(inkling)* a waiting session leaves the card for an older request
- *(cuda)* a full card no longer sends Qwen and Gemma steps to the CPU
- *(cluster)* tests that raced a busy machine, and three server races
- *(metal)* a Qwen4 pass that ends before the first indexer block
- *(engine)* Kimi, Raon, Nemotron and send follow the pass rule
- *(qwen4)* sessions go back to checkpoints of their prompts
- *(inkling)* a request takes a place it can finish its reply in
- a decode step's buffers do not ask for huge pages
- *(engine)* Mistral, LongCat, Ripple and Ergo sessions follow the cuts
- *(engine)* a prompt's passes follow from the prompt and its chunk
- *(engine)* a session that goes back nowhere is read as before
- *(engine)* a prompt keeps only what a fresh session computes
- *(inkling)* the room hook's caller is the CUDA engine's only
- *(inkling)* a long prompt makes room on a CUDA card instead of leaving it
- *(inkling)* requests share the places a CUDA card has for sessions
- *(cluster)* one member per state directory
- *(qwen4)* MTP drafts again after a reply decoded beside other requests
- *(server)* replies decoded in rounds take turns and share with prompts
- *(cuda)* Inkling-2 prompt checkpoints stay on the device
- *(qwen)* MTP rounds hand over to batched steps beside other requests
- *(server)* replies keep their speed beside a long prompt
- *(dspark)* a checkpoint with the draft's rows in GPU caches
- *(deepseek4)* exact CPU kernels in a CUDA prompt of long passes
- *(cuda)* GELU as g sigmoid(2t), not 0.5 g (1 + tanhf t)
- *(hf)* a logged download writes a line per tenth and 30 s, not per 5%
- *(deepseek)* V4.1 keeps its default draft where plain decoding is preferred
- *(cuda)* the precise prompt follows prefill_gemm, fast by default
- *(cuda)* routed Qwen4 in the CPU's three int8 planes
- *(dspark)* CPU-step families keep and fetch their default draft
- *(cli)* own loops feed a prompt in the engine's passes
- *(deepseek)* V4 keeps its default draft on a device preferring plain
- *(gemma)* three int8 planes and near-float prompts for 26B-A4B
- *(examples)* qwen_greedy_dump reads the prompt as the engine does
- *(deepseek)* V4.1's short prompt passes are exact on Metal
- *(server)* a load by hand that names a listed model loads that model
- *(web)* the page's system prompt ends with the date, without the time
- *(server)* a streamed GGUF in parts counts what it keeps in memory
- *(server)* a borrow clippy does not want
- *(server)* the load line of a split or streamed model says its sizes
- *(deepseek)* CPU steps and prompt passes on two int8 planes
- *(deepseek)* a V4.1 model with a DSpark draft sees its pictures
- *(snapshot)* two threads writing one snapshot each write a whole file
- *(hf)* one download of a cache file at a time, sha256 checked
- *(ci)* two lints in macOS-only DeepSeek V4.1 code
- *(deepseek)* the --draft chat loop renders the conversation each turn
- *(spec)* a seed gives plain decoding's tokens with any drafter
- *(deepseek)* the default draft stays with --device cpu
- *(deepseek)* no default draft where GPU decode is bound by storage
- *(inkling)* Metal prefill router of other expert counts
- *(inkling)* Metal logits of passes past 16 rows
- *(cli)* plain DeepSeek chat loop feeds what the encoder writes
- *(engine)* a pool session held by upkeep is not a busy one
- *(lookup)* sampled lookup rounds draw as plain decoding does
- *(ci)* tool-result image test compares longer replies
- *(inkling)* no drafter by default on M1-M3 class Metal
- *(inkling)* Metal passes of several tokens are one-token passes
- *(gguf)* DeepSeek V4.1's chat tokens decode as with tokenizer.json
- *(server)* a model's draft follows the device its options ask for
- *(cli)* --chat keeps reasoning where DeepSeek's encoder keeps it
- *(tools)* the calculator keeps integers exact
- *(hf)* fetch a default draft only where the load uses it
- *(ci)* V4.1 DSpark Metal test skips where the GPU decode declines
- *(web)* chat page sends a reply's reasoning back with it
- *(ci)* draft test without prompt lookup, doc links to private items
- *(deepseek)* exact GPU products for the V4.1 vision tower
- *(server)* match a conversation with attachments to its session
- *(image)* decode JPEG files as libjpeg does, the pixels Pillow gives
- *(inkling)* read the merged llama.cpp conversion of the drafter
- *(dspark)* a default draft that does not load leaves plain decoding
- *(server)* count_tokens for DeepSeek without taking a session
- *(prompt)* a control token the tokenizer lacks is an error
- *(tools)* DeepSeek call arguments as the encoder's to_json

### Other

- a discrete card another process fills changes a reply's bits
- *(engine)* exact rounds give the same bits, not plain decoding's
- what exact verification costs on Metal, and the defaults since
- an example that compares a drafter's replies across settings
- *(metal)* a fast verification row has the same bits in any pass
- the cut minimum's times on the build with the default at 0
- *(gpu)* the tiny Qwen4's prompt under a cut minimum of 128
- a minimum before a prompt's first cut, measured
- *(alloc)* what a huge page's wait measured, without private links
- *(alloc)* the huge-page hint measures itself, rounds leave it out
- temporary files under testdir, removed with their test
- *(kernels)* exact prompt kernels for routed models on Apple CPUs
- Qwen4 short prompt passes on Metal, measured
- *(cluster)* the stall tests and the suite's end on a busy Spark
- *(cluster)* a request of the cluster tests has a deadline
- Qwen4 prompt passes under 32 tokens, measured
- *(qwen4)* prompt passes under 32 tokens run on the device
- *(e2e)* the image frame of a JPEG is decoded as its file is
- a drafter's rounds are not part of what prompt_reuse covers
- *(qwen4)* the reuse test pins the rounds of its MTP cases
- *(qwen4)* a session may keep more than the shared head
- *(qwen4)* the reuse test keeps its caches out of the user's
- the third round of what a prompt keeps of its session
- lint and doc links of the send and checkpoint changes
- integration tests keep their caches out of the user's
- *(mistral)* a tiny random Mistral Large 4 checkpoint
- *(server)* Qwen4 with mtp=1 beside other requests, as measured now
- Qwen4 sessions go back to checkpoints, measured
- *(qwen)* a checkpoint is one allocation, copied in parallel
- *(qwen4)* reuse on Metal, a looped model, the server's next turns
- a discrete card's third round, measured
- *(spec)* the verification prior of a discrete CUDA card, measured again
- the second round of what a prompt keeps of its session
- lint fixes in the reuse tests and the test cache helpers
- tests keep their prompt cache out of the user's
- a discrete card's second round, measured
- *(inkling)* CUDA sessions start small and grow
- *(inkling)* a session on the host keeps the others' rows batched
- *(cuda)* recurrent states stay on the device between batched steps
- *(cuda)* int8 matvecs and their sweeps on a discrete card too
- *(cluster)* the lock file is not read on Windows
- what a prompt keeps of its session, measured
- *(engine)* drop the trace of a prompt's turn cuts
- *(server)* requests on used sessions get the replies alone
- *(examples)* prefix_check, a prompt on sessions that held a part of it
- *(server)* two tests that failed on CI's Windows runner
- exact rows on a DGX Spark, measured before and after
- *(cuda)* Q2_K on the int8 matvec and its sweep on unified memory
- *(spec)* the verification prior of unified-memory CUDA, measured again
- *(cuda)* exact multi-token steps read each weight once
- the concurrent-request runs on a discrete card (RTX 5080)
- *(inkling)* expert groups from 4 tokens on a discrete CUDA card
- *(cuda)* a batched step's states go down under its later layers
- *(batch)* a wider bound on the prompt's time beside a decoder
- *(server)* only what was run for Qwen3.8-27B's exact replies
- CUDA rows per family on a Spark, Inkling-2 and Qwen4 rows profiled
- *(cuda)* clippy in the Inkling-2 row code
- *(cuda)* a batched step's graph serves its rows in any order
- *(cuda)* Inkling-2 rows with two sessions on the same prompt
- *(cuda)* batched decode steps as CUDA graphs, GDN rows in one launch
- *(cuda)* Inkling-2 passes read a routed expert once for its tokens
- *(cuda)* Inkling-2 rows' state ops in one launch for all rows
- *(cuda)* Inkling-2 matvecs read a matrix once for a pass's tokens
- *(server)* drafts beside other requests, measured on a Spark
- *(qwen)* DSpark rounds hand over to batched steps beside other requests
- *(server)* rounds and MTP beside other requests, measured on a Spark
- *(cuda)* Inkling-2 decode steps of concurrent requests in one pass
- *(qwen4)* concurrent requests on CUDA, measured on a DGX Spark
- *(cuda)* batched rows read back their captured values
- *(cuda)* Qwen4's batched rows are its one-token steps bit for bit
- *(deepseek)* CUDA on the 1214 weights, the prompt's faults and ties
- *(examples)* a device's steps against the CPU's float pass
- large buffers ask for transparent huge pages
- *(registry)* the draft-by-device test no longer reads the backend
- unsloth's DeepSeek V4.1 1214 UD-IQ1_S on its weights, a DGX Spark
- *(stream)* up to 16 readers for the parts a pass waits for
- *(cli)* --prefill-gemm also selects the CUDA prompt of routed models
- the CUDA prompt of routed models, fast by default, by the numbers
- the IQ2_S experts have int8 matvecs, no int8 GEMM
- Qwen4 on CUDA in the CPU's planes, what was measured
- *(cuda)* the device's Qwen4 GGUF logits stay near the CPU's
- *(cli)* Inkling-2 and Qwen3.5 own loops feed the engine's passes
- prompt passes of the two CLI loops, default drafts by family
- *(mistral)* Large 4 and its default draft on a DGX Spark
- *(deepseek)* V4 DSpark draft on real weights, a DGX Spark
- *(deepseek)* V4.1 tower on CUDA, exact setting and the Q8_0 projector
- planes on x86-64, a third prompt plane, the routed families
- *(inkling,qwen)* routed prompts on three int8 planes on aarch64
- *(server)* stall limits on the tests' clock, not the machine's
- *(deepseek)* 1214 with batched steps, the photographs, the page's prompt
- *(server)* cluster and update tests that hold on a busy machine
- planes on real weights (x86-64, Qwen4), the prompt, passes
- *(deepseek)* 1214 on its weights: the parting's cause, server, web page
- *(deepseek)* the planes test says what each setting took
- *(weights)* what is verified from which source, and --verify
- *(inkling)* CPU decode activations in int8 planes, measured
- *(x86)* four rows at a time for 2 and 3 token row kernels
- *(deepseek)* 1214 photographs, the server, the draft rule, a parting
- *(deepseek)* V4.1 Metal steps read missed experts while they run
- *(deepseek)* a prompt's last tokens keep their experts cached
- *(weights)* what concurrent downloads and a finished file guarantee
- *(cli)* two processes download one hub file once
- *(inkling)* CUDA passes, drafter and reference on a DGX Spark
- *(inkling)* reference tool writes the prompt it rendered
- *(inkling)* drafter not a default on CUDA
- *(inkling)* CUDA passes against one-token passes, drafter beside
- *(inkling)* long CPU passes on the one-token steps' experts
- rustfmt and a type alias for the draft gate's test hook
- *(deepseek)* why the tool round's seed search holds on any CPU
- *(deepseek)* the engine's default-draft gate on a tiny V4.1 model
- *(models)* the V4.1 row with both the projector and the 1214 results
- *(deepseek)* which slow prefill runs had company on the machine
- *(deepseek)* V4.1-Flash-1214 draft, images, prefill, perplexity on the weights
- *(deepseek)* V4.1 Metal prefill lets go of the wired expert wraps
- *(deepseek)* deepseek4_check --ppl with prefill kernels, --bos, --skip
- *(deepseek)* deepseek4_check dumps layers, one pass per streamed ppl chunk
- *(inkling)* passes of more than 16 tokens, measured
- *(inkling)* prompts in long passes against one-token steps
- *(engine)* first-step helper only where the picture tests are
- *(server)* a request sent again gives the same tokens
- picture tests compare first-step log-probabilities
- *(inkling)* the M3 Ultra after the exact passes, the default by GPU
- *(server)* a whole tool round on DeepSeek V4.1 with reasoning sent back
- *(tools)* calculator doc links that rustdoc resolves
- *(deepseek)* reminders, tasks, response format, sessions, exact counts
- *(deepseek)* requests, sessions and tool images against the encoder
- *(inkling)* drafter Metal test skips without a device engine
- *(inkling)* the engine's sessions part from plain on AD-Q4_K too
- Mistral Large 4 and DeepSeek V4 drafts stay checked on the loader
- *(inkling)* the drafter on Metal, tiny checkpoints and an M3 Ultra
- *(coreml)* the runner's prompts in parts, run on a Qwen3 package
- *(deepseek)* V4.1 1017 tokenizers, projector files, CUDA, web page
- *(deepseek)* V4.1-Flash-1214 AD-MXFP4 as measured on the weights
- *(deepseek)* V4.1 GPU decode predicts experts only into a part cache with room
- *(metal)* MXFP4 expert dots on two sums
- *(metal)* decode_experts_bench takes MXFP4
- *(deepseek)* V4.1 GPU decode on a tiny model with MXFP4 routed experts
- *(deepseek)* ordered blocks on the command line, 22 fixture requests
- *(deepseek)* V4.1 image blocks through the whole-conversation path
- *(deepseek)* V4.1 image input as measured after the fixes
- *(deepseek)* clippy findings in the V4.1 image tests
- *(server)* V4.1 images as the web UI's chat view sends them
- *(deepseek)* a tiny V4.1 GGUF with its tokenizer, images in engine and CLI
- unusable default drafts, header-told drafts, Inkling's new file
- *(dspark)* dspark_check --load for every family, on headers alone
- *(deepseek)* pin the tiny tower's reference check to its vocabulary
- DeepSeek conversations follow the encoders
- *(chat)* DeepSeek V4.1 ids with a GGUF file's tokenizer
- a repository's DSpark draft comes with org/repo:QUANT
- *(deepseek)* image input of DeepSeek V4.1 in the catalog and docs
- *(deepseek)* end-to-end image check of V4.1 on the tiny checkpoint
- *(deepseek)* V4.1 DSpark draft through the engine, found beside the model
- DeepSeek V4.1's tokenize_prompt rule is applied
- *(deepseek)* V4.1 chat prompts through the server and the CLI

## [0.0.39](https://github.com/KarpelesLab/oxinfer/compare/v0.0.38...v0.0.39) - 2026-12-14

### Added

- *(server)* cache raw text and token completions and report prefix reuse
- *(cache)* enable disk prompt reuse by default for native generation and servers

### Fixed

- *(server)* synchronize prompt cache clearing with background snapshot writes
- *(bench)* measure exact prompt lengths and compare per-process peak RSS across releases

### Other

- *(cluster)* separate wall-clock split latency from link cost and reply correctness
- *(cluster)* keep image and chat fixtures on the same CPU backend
- *(cluster)* wait for the full burst to reach the first holder before loading a replica
- *(bench)* measure cold and warm CLI restarts separately from full prefill
- *(cache)* reuse snapshot indexes and skip low-value disk restores
- *(bench)* run greedy parity on Metal and report verified M3 Ultra and GB10 results
- *(cluster)* isolate decoder contention and check reported split costs against measured bandwidth
- *(cluster)* reclaim scratch models and state after the last node restart
- Align logprobs with visible stop-filtered tokens and exercise streamed tool events
- Cancel disconnected streams once and always finish admin cancellation with an error
- Recover WebGPU readback buffers and exercise real Chromium inference and retries
- record release benchmarks, memory use and CPU, CUDA and MTP token agreement
- Check Anthropic tool calls, stop sequences and errors through the official client
- run offline fixture exports and benchmark example tests
- *(engine)* check real MTP proposals, exact token traces and normalized top probabilities
- Exercise logprobs, cancellation, parallel chat, restart and idle unloading with tiny models
- *(inkling)* require CUDA rollback and actual lookup proposals on real weights
- Bound MLX browser shards including headers and reject partial tensor files
- Run opt-in tests with cached models and generated media and document ignored cases
- Validate browser downloads before caching and release failed Wasm streams
- Keep named adapter switches inside the pool and bound queue cancellation polling
- Isolate pooled cancellation and trim idle caches after concurrent releases
- Key saved sessions by loaded model, draft and LoRA contents and precision settings
- Fix pool wait callbacks, missed releases and adapter queue fairness

## [0.0.38](https://github.com/KarpelesLab/oxinfer/compare/v0.0.37...v0.0.38) - 2026-12-13

### Added

- *(embed)* accept validated token IDs and expose the evaluated token count
- *(engine)* reuse cached prefixes for raw completions without a chat template
- *(engine)* continue exact token ID prompts without retokenizing
- *(clef)* Cloudflare/clef-2, the joint schema head and SystemOne
- *(lora-train)* the dense Qwen3 and Llama trainer on CUDA, checked
- *(lora-train)* the MoE router as a LoRA target (gate)
- *(lora-train)* keep the adapter and AdamW on the device in lora-train --device cuda

### Fixed

- *(cli)* preserve raw prompts, media and generation options across sessions
- *(cuda)* isolate graph replay across sessions that reuse buffer addresses
- *(cli)* resolve deferred speech models, image presets and auto drafts for download-only
- *(server)* preserve token arrays and report embedding usage from evaluated input
- *(engine)* calibrate and run interventions on complete prompts outside the snapshot cache
- *(constrain)* enforce sibling constraints on enum and const values
- *(lora)* prevent shared strength changes from leaving stale session caches
- *(sampling)* record speculative commits in repetition history
- *(server)* validate integer parameters and keep choice seeds distinct at zero and wraparound
- *(stream)* keep readers alive until the last engine session drops
- *(web)* keep nested models out of the loader, size decoded streams and stop tool loops
- *(advisor)* a decision-only chat entry passes the catalog check

### Other

- *(web)* restrict the browser randomness dependency to its WebAssembly target
- *(sessions)* explain migration for older caches used with interventions
- repair public Rust links and check all-feature documentation in CI
- *(engine)* share token ID validation with embedding inputs
- update speculative sampling and CUDA adapter training guidance
- *(clef)* Clef-2, checked against the reference on the real weights
- *(clef)* /v1/systemone is a user key's; the reference with mapped weights
- *(clef)* engine options as initializers (clippy)
- *(clef)* Qwen4's tiktoken tokenizer against the release's
- *(clef)* the tiny checkpoint against transformers and the release's head
- *(learning)* the router target and how its gradient is checked
- *(learning)* the device optimizer and the tiled attention, measured
- *(lora-train)* tiled CUDA attention kernels for training

## [0.0.37](https://github.com/KarpelesLab/oxinfer/compare/v0.0.36...v0.0.37) - 2026-12-11

### Added

- *(lamq)* a prompt's routed experts on CUDA
- *(lamq)* decode LookAtMyQuant packs on CUDA
- *(lamq)* a prompt's routed experts on Metal
- *(lamq)* decode LookAtMyQuant packs on Metal
- *(cluster)* measured download rates in the placement
- *(advisor)* count the MTP draft, refit the CPU and GPU estimates
- *(examples)* qwen_tower_dump takes --device
- *(lora-train)* --device cuda in lora-train and qwen35_train
- *(lora-train)* Qwen3.5 forward and backward passes on CUDA
- *(lamq)* catalog entry, engine info and reference-check tools
- *(lamq)* nvfp4r experts (the 19.1GB build's)
- *(lamq)* fetch packs by repo id, no vision tower or streaming for them
- *(lamq)* run LookAtMyQuant qwen4-packed checkpoints on the CPU
- *(lora-train)* train the Qwen3.5 / 3.6 MoE models, per-expert updates included
- *(lora-train)* train Qwen3.5 from GGUF files, adapters in Hugging Face's order
- *(cellgemma)* google/cellgemma-e4b, perturbation response prediction: the Gemma 4 E4B fine-tune runs as is (no system turn by default), and the model card's pipeline (prompt with the decoder's mean-shift baseline, the ranked +GENE / -GENE list, the dataset's ExpressionDecoder over it: predicted expression and log-fold change) is Engine::perturb / perturb_json, --perturb / --perturb-json, POST /v1/perturbations and oxi_perturb / oxi_perturb_info_json; a download of the repository takes its 13 decoders, sample controls and knowledge-graph sentences; same 4484 prompt ids as transformers, max logit diff 1e-4, the same 24 greedy tokens on CPU and CUDA; decoders within 1e-6 of the card's code on real lists

### Fixed

- *(gguf)* load Qwen4 GSQ-RCO shared n-gram shards
- *(cluster)* a split's link cost from the model's row and logits
- *(qwen-vision)* the tower gives the same bits on macOS, Linux and x86-64
- *(lora-train)* qwen35_train holds MoE routing through the CPU or CUDA passes
- *(lamq)* keep model::Table UnwindSafe
- *(lamq)* positional reads on WASI without the unstable FileExt
- *(ci)* builds without the hf feature (wasm, Android, iOS, --no-default-features) failed on cellgemma::repo_files being dead code, and the browser module's sd::Params initializer lacked prompt_syntax

### Other

- *(lamq)* CUDA decoding, the 14.7GB and 5.3-13.5GB builds
- *(lamq)* a device cold-expert cache sized by free memory on CUDA
- *(lamq)* a prompt's routed experts on Metal, their speed and agreement
- *(lamq)* decoding on Metal, its agreement, speed and memory
- *(lamq)* fewer and faster stages in the Metal decode plan
- *(cluster)* the estimates against runs, downloads, the Spark's side
- *(qwen4)* CUDA round 4, graphs for every decode step, start-up, n-gram rows
- *(spec_cost)* CUDA prior re-measured with graphs on every decode step
- *(qwen4)* plain steps gather their n-gram rows on the pool when cold
- *(cuda)* multi-token decode steps and Qwen4's one-token steps as graphs
- *(qwen4)* MTP plans build beside the prompt's, weight keys on the pool
- *(qwen)* the tower's per-op trace, Vulkan, and the Spark rechecked
- *(qwen-vision)* the NEON attention kernel beside Vulkan too
- *(lora-train)* Qwen3.5 training on CUDA, verification and speed
- *(lora-train)* CUDA passes against the CPU trainer on a tiny Qwen3.5
- *(lora-train)* the CUDA delta rule over four column groups a head
- *(lamq)* final measurements on the M3 Ultra and in the Simulator
- *(lamq)* module and configure() comments match the code
- *(lamq)* the 11.4GB and 19.1GB builds, router-mode help
- *(lamq)* LookAtMyQuant packs (lookatmyquant.md), model list, Qwen4 packagings
- *(lamq)* prompt GEMMs on Metal, experts' rotations in parallel
- *(lamq)* a tiny synthetic pack against its dense twin
- *(lora-train)* --help lists the MoE models' expert targets
- *(learning)* Qwen3.5-35B-A3B trained on a DGX Spark's CPU
- *(lora-train)* hold a MoE model's routing for finite differences
- *(learning)* the MoE trainer's checks, the dense reference on aarch64
- *(learning)* Qwen3.5 from GGUF files, and the MoE models' targets
- *(lora-train)* compare two qwen35_train dumps of one adapter
- *(lora-train)* qwen35_train runs checkpoints without a tokenizer
- *(learning)* the Llama GGUF run again, and Qwen3.6-27B's gradients
- Metal round 3 on the M3 Ultra (performance.md): before/after of the round (Qwen4 pp512 1781 -> 2063, pp4096 2182 -> 2336; --mtp on prose 84-87 -> 95-96; Unlimited-SVG image encoder 2.6-2.7 -> 1.44 s), the Inkling-2 prefill check, and what is left (Qwen4 prefill's experts and token-by-token rule, decode stages, MTP's catch-up, the rest of the SAM / CLIP encoder, Cohere)
- a one-token verification pass (an MTP round without drafts) reads its n-gram embedding rows in place, as a plain step does, instead of on the thread pool, whose wake-up cost more than the rows (OXINFER_NGRAM_POOL1=1 the pool). M3 Ultra, UD-Q4_K_M, 128 greedy tokens: --mtp on prose (3 of 124 rounds drafted) 84-87 -> 95-96 tok/s (verification 11 -> 10 ms a pass), on code 130 -> 135; --mtp --exact-verify still plain decoding's reply byte for byte; docs/qwen4.md
- SAM's global attention on the GPU (Unlimited-SVG / Unlimited-OCR-2's encoder; Backend::sam_attention, Metal sam_relpos + sam_attn64: per head the queries' relative-position terms against the grid's rows and columns, then an f32 SIMD-group flash attention adding them to the scaled scores; OXINFER_SAM_ATTN_GPU=0 keeps the CPU kernel). M3 Ultra, a 512x512 picture (2048x2048 view, 16384 SAM tokens): image encoder 2.59-2.69 -> 1.43-1.44 s, whole run 5.6-6.8 -> 4.4-4.5 s; the same SVG byte for byte; within 2e-4 of the score-matrix path (sam_attention_metal_matches); docs/unlimited-svg.md
- Qwen4 prefill on GPUs without matrix units (M1-M4): split-K GEMMs for narrow outputs (<kernel>_k + mma_splitk_sum: at most 1024 outputs and fewer than 160 tiles of 32 tokens, K in parts of at least 256 for ~320 threadgroups, summed in order; OXINFER_PF_SPLITK=0 off), Gated DeltaNet's prefill rule on 16 lanes a state column (pf_gdn_seq16; OXINFER_PF_GDN_LANES=4|8|16, 4 with matrix units as before), and the routed experts' segments padded to 8 rows with a tile's last rows as 24- or 8-token tiles (GPAD; the same bits). M3 Ultra, a 512-token step 298 -> 254 ms of GPU time (hc down 256x8192 29.0 -> 14.3, the rule 27.4 -> 14.7, experts 95 -> 82, 512x2048 13.0 -> 10.5); UD-Q4_K_M pp512 1781 -> 2063 tok/s, pp4096 2182 -> 2336; IQ2_S pp512 1777 -> 2055, pp2048 2240 -> 2404; MiniCPM5 pp512 3030 -> 3091; the prompt's last logits within KL 1.4e-3 of before (two runs of before: 7.6e-4); OXINFER_MMA_SG_SRC=FILE for kernel work; docs/qwen4.md
- Inkling-2-Mini's SIMD-group prefill on the M3 Ultra against the f32 passes and the CPU (inkling.md): the reply parting from the CPU's after ~30 tokens is the drift of half operands, not a fault: against the engine's f32 passes on the same GPU (OXINFER_INKLING_SG_PF=0) prefill KL 9.5e-4 mean (248/256 the same top), decode 3.6e-4, 33/33 greedy tokens; the f32 passes are as far from the CPU (KL 1.5e-3, 4/33 greedy) as the half GEMMs are (1.7e-3); no position stands out (1700 tokens in chunks of 512)
- prefill plans with the int8 GEMM run the routed experts' grouped GEMMs on int8 too (gemmqx_K: gemmq's 64 x 128 tile over groups of 8 steps with its activation rows read through the entry list and its outputs written to the entries' rows; the token rows rounded once by dq8_t, the activations as f32 rows by dmoe_glu_f then rounded per entry), for the formats with the int8 GEMM (Q4_K, Q5_K, Q6_K, Q8_0, Q3_K, IQ4_XS, IQ4_NL, IQ3_S, IQ3_XXS); OXINFER_CUDA_MOE_I8=0 keeps gemmhx_K. RTX PRO 6000, Qwen4-35B-A3B UD-Q4_K_M pp512 6460 / 6535 -> 7431 / 7314 tok/s (llama.cpp 6614), pp4096 10538 / 10586 -> 11335 / 11342; GSQ-RCO IQ2_S pp512 5845 / 5823 -> 6101 / 6088, pp4096 9229 / 9213 -> 9573 / 9537; the experts of a 2048-token step 57 -> 44 ms; KL against the CPU path at 600 / 2100 / 5000 tokens of the same order as the f16 GEMMs'
- QSA's block scores read the pooled keys through shared memory (dqsa_score_t: a warp per key row, coalesced, instead of a thread reading its own 512-byte row, a cache line per lane; the same sums in the same order, bit for bit), and the Gated DeltaNet recurrence of fast prefill plans (dgdn_seqw) loads each token's key, query, beta, decay and value one token ahead. Qwen4-35B-A3B on the RTX PRO 6000, a 2048-token step: QSA selection 22.6 / 30.5 / 41.2 -> 9.5 / 12.5 / 16.0 ms (steps 2-4 of an 8192-token prompt), the rule 42-44 -> 29-31 ms; UD-Q4_K_M pp4096 9786 / 9811 -> 10539 / 10395 tok/s, pp8192 9401 / 9331 -> 10401 / 10366; IQ2_S pp4096 8623 -> 8909, pp8192 8241 / 8252 -> 9034 / 8893; prompt logits the same bits (pf_check 2100 / 5000 tokens)
- the routed experts' decode matvecs on int8 (mvxq_K / mvxsq_K): x and the experts' activations rounded to int8 per block of 32 (dq8_x), the stored integers against them with dp4a, for Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS and now also the i-quants IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M (MQ reads their grid values with signs; IQ1 as 8 times the value +-1), which decoded every weight to f32 lane by lane; x's rounded rows reused by the shared expert's matvecs; multi-token steps a token per grid row (the single-token steps' bits). RTX PRO 6000 tg128: Qwen4-35B-A3B GSQ-RCO IQ2_S 187.1 / 186.3 -> 196.6 / 194.1 tok/s (llama.cpp 203.3), UD-Q4_K_M 192.1 / 192.3 -> 202.2 / 200.1; DGX Spark IQ2_S 74.2 / 73.6 -> 77.5 / 76.4, UD-Q4_K_M 56.1 / 55.4 -> 58.8 / 58.9. Tests: each format's integers times scales are the CPU dequantizer's values bit for bit (ggml_int8_blocks_match_dequantization), the int8 expert plans against the f64 definition over six format pairs, multi-token steps bit-identical; prompt logits unchanged, greedy agreement with the CPU as before (pf_check 600 / 2100 / 5000 tokens); OXINFER_CUDA_MVXQ=0 keeps the f32 kernels
- Metal round 2 on the M3 Ultra (performance.md): before/after of the round (Qwen4 tg128 99 -> 103, --mtp 84 -> 131-134, --mtp-fixed 95 -> 137-140; Inkling-2-Mini pp512 172 -> 1167; Cohere Transcribe 104x -> 126x), Unlimited-SVG measured on Metal (image encoder 2.8 of 5.9 s), and what is left (Qwen4 prefill's grouped expert GEMMs and hyper-connection down projections, decode stages, MTP's routed experts, the Cohere decoder's stages)
- Cohere Transcribe 2's decoder steps on the GPU (MetalCohereDec, crate::gpu::cohere::DecSession): greedy decoding feeds a token to each unfinished chunk of a group per step, every matrix read once for all the rows (the decode plans' multi-token matvecs), per-head norms + RoPE + cache stores (cd_qk) and both attentions per row over its own chunk's caches (cd_attn) in one command buffer; the prompt fed to every chunk at once; a single chunk decoded greedily takes it too; sampling and exact mode keep the host path (OXINFER_COHERE_DEC_DEVICE=0 too). The 28 release clips: 28/28 verbatim and clean transcripts, 942/942 word times unchanged; device_decoder_matches_host (tiny checkpoint with heads of 32). M3 Ultra, 285.6 s of English (9 chunks): decoder 1.02 -> 0.54-0.55 s, total 2.74 -> 2.25-2.27 s, 104x -> 126-127x real time; docs/cohere-transcribe.md
- the split GEMMs (gemmi_K, gemm_K) read their weights through global loads again: since their W could come from a table (GemmP::wtab), the compiler could not tell its pointers were global and read every weight through generic loads (LD.E for LDG.E); wglob tells it (__builtin_assume(__isGlobal)). Inkling-2-Mini Q8_0 on the RTX PRO 6000: gemmi_8 296 -> 234 us a call (229 before the table), prefill 512 tokens 3001 -> 3414 tok/s, 2048 tokens 2887 -> 3400 (fa19865, the docs' build, 3547 / 3319 in the same minutes); logits and tokens the same (600-token check against the CPU: the same KL to the digit)
- Inkling-2's prefill passes on GPUs without matrix units (M1-M4): the engine compiled its prefill kernels (half-row GEMMs, grouped expert GEMMs, the passes' own kernels) only with the matrix units, so prompts ran on the CPU there; they now take the SIMD-group builds of the same GEMMs (MMA_UNITS 0, as the general prefill plans; 64-token tiles) and the split attention with its merge (the flash kernels ink_fa_* stay matrix-unit only). OXINFER_INKLING_SG_PF=0 keeps the CPU prefill. M3 Ultra, AtomicChat AD-Q4_K, inkling2_bench: pp512 172 -> 1167 tok/s, pp2048 195 -> 1100, tg128 80.8 / 80.4; a 1693-token chat prompt from the CLI 242 -> 988 tok/s; docs/inkling.md
- DGX Spark (GB10) with the CUDA round 2 changes: Qwen4-35B-A3B UD-Q4_K_M pp512 1366 -> 1741, pp4096 1337 -> 2001, tg128 53.9 -> 55.9 tok/s; GSQ-RCO IQ2_S 1293 -> 1662, 1274 -> 1979, 69.7 -> 72.6
- Qwen4 CUDA round 2 summary: IQ2_S after all changes (pp512 5664, pp4096 8442, tg128 184.7 tok/s), llama.cpp's round-1 rows beside both quants, where a 2048-token step goes now and what is left
- qwen4exp, cuda: GPU prefill reserves the KV caches (attention and indexer) for the whole prompt at its first chunk instead of growing them inside a step's launches (the device idle 15 ms at the second 2048-token step); the steps also keep the device's recurrent states from the step before (Step::states_kept) and send only the values of indexer rows the host rewrote (LayerCache::kept_k)
- GPU prefill copies every position's residual streams to the host (64 MB a 2048-token step) only for an MTP head that reads them (ExpSession::want_wide, set by MtpDecoder)
- the routed experts' down sums (mvxs_K) take a block per row and a warp per slot, then add the slots' products in order (the same sums bit for bit) instead of one warp reading the 8 slots' rows one after the other
- qwen4exp, cuda: the hyper-connections' write weights next to their down projections (the checkpoints' merged down_inject matrix): one-token steps run both as one int8 launch (Gmv3), prefill steps run matrices of at most 16 rows as per-token int8 matvecs instead of a GEMM tile of 4 useful rows in 128
- qwen_mtp, qwen4exp: the MTP layer's device plans take runtime LoRA updates as side paths (the layer's adapted modules, the shared LM head) instead of declining, which left the drafts on the CPU
- Qwen4-Exp's hyper-connection writes with the next read's per-stream norms in one kernel (dec_hc_post_norm, one-token and multi-token plans: a threadgroup a stream writes x_s += y * 2 sigmoid(inj_s / hc) and norms the values written, dec_rms_norm's arithmetic): 78 of a step's stages fewer (679 -> 601 barriers), the logits of 48 greedy steps bit-identical with OXINFER_DEC_HC_POST=0 (UD-Q4_K_M, IQ2_S). Multi-token plans also take the one-kernel hyper-connection reads (mvh_*, a dispatch a token), so --exact-verify verifies with the one-token arithmetic there too. M3 Ultra, alternated: tg128 UD-Q4_K_M 99.2-99.8 -> 102.6-103.3 tok/s, IQ2_S 106.5-108.2 -> 109.7-109.9; code prompt --mtp --mtp-fixed 124 -> 137-140 (4-token pass 22 -> 18-19 ms), --mtp 102-108 -> 131-134, --exact-verify 106 -> 126 (the plain greedy text); docs/qwen4.md
- unified memory (DGX Spark): a prefill step's outputs come down into written pages, graphs with routed experts take 2048-token steps there too, small-graph 1024-token steps from 50,000 activation floats down; the Spark tables measured again with the f16 grouped experts (gemmhx_K)
- the first pass's GPU setup (prefill and decode plans built on threads, the routed experts' bulk upload checked against the weight cache) runs once, not at every prompt chunk: 40-60 ms of host time a chunk
- prefill steps run the routers' f32 matvecs 8 tokens a weight read (dmvk_f32_t: the multi-token dmvk in f32, a grid row per 8 tokens) instead of a launch row per token re-reading the 2 MB of weights; each token's sums the one-token kernel's (the prompt's logits the same bits)
- prefill steps run QSA's attention on the tensor cores: the causal dfattn_D while every token selects all blocks, past the budget dfattns_D over each token's blocks (dqsa_mask_t's bits from dqsa_topk_t's lists, tiles no row sees skipped) instead of the f32 dattnst_* 32 tokens a launch
- multi-token matvecs chosen per GPU class (M3 vs M5): fast verification plans on M1-M3 / A14-A17 GPUs take the exact kernels for outputs under 2048 rows, for 2048-4095 rows below 6 tokens and for wider ones below 3 (the fast kernel's 32-row threadgroups left an 80-core M3 Ultra idle: the hyper-connections' 256 x 8192 down projections 54 -> 12 us, 4 x 8192 59 -> 8 at 4 tokens), and the exact kernels' own choices there (mvk_table_m3: per-token reduced kinds for rows of one chunk a lane, packed long rows; Q8_0 2048 x 4096 at 4 tokens 61 -> 33 us). The class comes from the device name (metal::GpuClass; OXINFER_METAL_TUNE=m3 / m5), the M4 / M5 choices unchanged; decode_mvk_bench times the fast kernel too. Qwen4-35B-A3B UD-Q4_K_M on an M3 Ultra, code prompt: a 4-token verification 30 -> 22 ms, --mtp 83.6 -> 102-108 tok/s, --mtp --mtp-fixed 94.6 -> 124 (plain decoding 99); --exact-verify's output unchanged; docs/qwen4.md
- the chunks of a long recording decoded together with greedy decoding (groups of up to 16): their encoder passes first, then at each step the unfinished chunks' next tokens in one decoder pass (generate_many, Decoder::step_multi: the rows through the decoder's matrices together, each chunk's attention over its own caches), so the decoder's weights are read once a step instead of once a token; chunks reported in order once their group is decoded; sampling keeps one chunk at a time, OXINFER_COHERE_BATCH=N the group size (1: one at a time). 294 s of English (9 chunks): the same transcript and word times; RTX PRO 6000 host, three runs alternated: decoder 3.08-3.59 -> 1.48-1.67 s, total 3.99-4.55 -> 2.40-2.62 s, 64.5-73.6x -> 112.0-122.4x real time (CPU alone: decoder 3.15 -> 1.58 s). DGX Spark (GB10), with the CUDA encoder passes: 8.11-8.28 -> 2.91-3.00 s, 35.4-36.2x -> 97.9-100.8x. chunks_decoded_together_match_one_at_a_time; docs/cohere-transcribe.md
- Cohere Transcribe 2's encoder as one device pass per chunk (cuda_cohere.rs / .cu, the crate::gpu::cohere interface Metal has): the subsampled positions go up once, the 48 layers run with the activations in device buffers, only the final states and the alignment heads' two taps come back. Products on the prefill plans' fast GEMM (gemmh*_K / stream-K: f16 input rows with a power-of-two scale per row, undone by the kernel after the GEMM), f32 kernels for the residual + RMSNorm steps (taps fused), SwiGLU, the heads' RMSNorm + RoPE, an unmasked attention for heads of 64/128/160 and the convolution module's GLU + depthwise conv + batch norm + SiLU. RTX PRO 6000 (host load 125-160), 294 s of English (9 chunks), three runs alternated: encoder 6.49-6.66 -> 0.76-0.82 s, total 9.52-9.74 -> 3.79-3.92 s, 30.2-30.8x -> 75.0-77.4x real time; ~30 ms a chunk on the GPU. 28/28 verbatim transcripts and 942/942 word times unchanged; cuda_device_encoder_matches_host (tiny checkpoint, 4e-4 from the host path). OXINFER_COHERE_DEVICE=0 keeps the per-op path; docs/cohere-transcribe.md
- Qwen4-Exp's hyper-connection reads in one kernel (mvh_<fmt>_<L>, dec_hc_up): the SiLU of the down projection, the up projection to the streams' gates and the read (sum_s sigmoid(gate) xn / hc) were three stages; one kernel now takes an output's hc rows of the up projection in a SIMD-group (as the short-row matvecs), applies the SiLU as it loads and the read to the sums: 160 of a step's 841 barrier stages fewer. Within 1e-6 of the three ops (decode_hc_up_matches_three_ops; logits of 48 greedy steps within 1e-5 on IQ2_S, 7e-3 on UD-Q4_K_M, the same tokens; OXINFER_DEC_HC_UP=0 the switch back). M3 Ultra, tg128 alternated twice: Qwen4-35B-A3B UD-Q4_K_M 91.0-92.6 -> 99.0-99.3 tok/s, IQ2_S 98.3-99.6 -> 104.7-107.8; docs/qwen4.md
- runtime LoRA adapters stay in the GPU decode, multi-token and prefill plans (side paths of every adapted matvec, the routed experts' Experts::lora) instead of declining them to the CPU path
- prefill steps run the routed experts as f16 tensor-core GEMMs grouped by expert (gemmhx_K, replacing the gemmi_K path), bf16 experts included, in steps of 2048 tokens; one-token plans join Qwen4's per-stream norms (336 -> 84 launches a token); LoRA side paths over GGUF experts and multi-token steps
- prefill plans run Gemma's sandwich-norm residual steps and per-head norms for a step's tokens at once, so --quant Q8 / Q4 Gemma 4 prompts get a prefill plan too
- MiniCPM5-15B-A2.5B bf16 and CellGemma on Metal (M3 Ultra): MiniCPM5 bf16 pp512 2644 / pp4096 2841 / tg128 117.1 tok/s, GPU steps within KL 1e-13 of the CPU's; CellGemma (bf16) pp512 2761 / pp4096 3589 / tg128 66.9, the K562 MYC prediction's 4484-token prompt at 3216 tok/s and its list at 59.5 tok/s (628 GB/s of weights: bound by the bytes)
- short-row matvecs (mvs_<fmt>_<L>): rows of at most 16 chunks ran a threadgroup a row with 8-16 of its 32 lanes busy; now L lanes a row, 32 / L rows a SIMD-group, 4 SIMD-groups a threadgroup, the lanes' sums through an XOR butterfly that gives simd_sum's bits (decode_mvk_matches_single_token compares every mode bit for bit; 32 greedy steps' logits bit-identical on Qwen4 IQ2_S and MiniCPM5 Q4_K_M, OXINFER_MV_SHORT=0 the switch back). Q8_0 8192 x 256 14.8 -> 7.6 us, Q4_K 14.4 -> 5.5 us. M3 Ultra decoding, alternated twice: Qwen4-35B-A3B UD-Q4_K_M 87.9-88.5 -> 91.8-92.4 tok/s, ISTA-DASLab IQ2_S (first Metal run: GPU steps agree with the CPU's, KL <= 1e-3) 92.0-92.2 -> 98.3-99.3; MiniCPM5 unchanged. OXINFER_GPU_PLAN_DEBUG=dec prints the one-token plan's ops and barriers; docs/qwen4.md
- compel-compatible prompt weighting (compel 2.5.1) for SD 1.x / 2.x and SDXL, opt-in with prompt_syntax=compel (library Params::prompt_syntax, CLI --prompt-syntax, C API options JSON, server image routes; compel-truncate for Compel's truncate_long_prompts=True): compel's pyparsing grammar transcribed with its semantics and corner cases (word++/--, (phrase)1.3, "quoted"0.8, .attend(), nesting, escapes, .blend() with no_normalize, .and() weights; .swap() conditions on the original text as compel + diffusers do; withLora() ignored), and EmbeddingsProvider's math with CompelForSD / CompelForSDXL's defaults: per-token empty + (z - empty) * w with the identity bypass, down-weighting by blending with an encoding where the fragment is masked out of attention (tan lerp weights; the CLIP text encoders take a key mask now), 77-token chunks split at sentence / phrase / word ends, positive / negative padded with the empty prompt, the pooled embedding of the raw prompt string, zeros for an empty SDXL negative; Pipeline::text_conditioning exposes the tensors. Parser identical to compel on 1144 fixture prompts (tests/data/compel_parse.json) and 20000 more random ones; AlbedoBase-XL conditionings of 18 prompt pairs within 1.4e-4 of CompelForSDXL with bf16-rounded reference weights (pooled 1.5e-5), compel-truncate 1.2e-4, the SD 1.x path 4.1e-5; a 154-token weighted generation 81.6 dB (CPU) / 82.1 dB (CUDA) PSNR against diffusers fed compel's tensors; tools/ref_compel.py and ref_sdxl.py --compel; docs/stable-diffusion.md
- prefill plans run QSA's keys, block scores, selection and sparse attention, and the n-gram gate, for a step's tokens at once; bf16 routed experts take the grouped GEMMs too
- a unified-memory device uploads a plan's GGUF experts in one allocation through page-locked buffers too
- whole encoder passes on Metal (gpu::cohere, metal_cohere.rs): the 48 conformer layers of a chunk in one device pass, the activations in device buffers, the half GEMMs of the prefill plans (64- or 32-row tiles for a few hundred rows), f32 kernels for the residual steps fused with the next RMSNorm, SwiGLU, the heads' RMSNorm + RoPE, an unmasked attention for heads of 160 (4 queries a threadgroup, keys split over its SIMD-groups) and the convolution module's GLU + depthwise conv + batch norm + SiLU; the subsampling stays on the CPU, exact mode keeps the per-op path. The decoder's one-token steps take the pool's decode threads (pool::decode_scope). M3 Ultra, 285.6 s of English (9 chunks), CLI best of 3: encoder 7.83-7.96 -> 1.65 s, decoder 2.54-2.89 -> 1.79-1.85 s, total 10.4-10.9 -> 3.52-3.57 s (26-27x -> 80-81x real time); the release's 28 clips: 28/28 identical transcripts in both modes and 942/942 word times, as on the CPU; a tiny random checkpoint's encoder (heads of 160, taps) within 2% of the host path (cohere_asr::tests::metal_device_encoder_matches_host); docs/cohere-transcribe.md
- decode_threads stops at the performance cores where a minority of the cores are efficiency cores (Apple hw.perflevel0/1; elsewhere unchanged): on the M3 Ultra (24 + 8) one-token steps took 30 threads and every region waited for its shares on the efficiency cores. CPU decoding there: MiniCPM5-15B-A2.5B Q4_K_M 93.3 -> 105.8 tok/s, Qwen3-8B Q4_K_M 41.2 -> 45.4 (16-24 threads alike, 26-28 at 97); docs/performance.md
- a fast GEMM input past f16's range gets a power-of-two scale and the prefill step runs again, instead of the whole prompt going to the CPU
- prefill steps run the routed GGUF experts as GEMMs grouped by expert, and every token's router matvec and top-k in one launch
- dec_topk's one-barrier path takes up to 128 candidates (4 a lane), so MiniCPM5's 160 experts / top 16 (5 SIMD-groups x 16) no longer fall back to 16 rounds of two threadgroup barriers in every layer; the same picks in the same order (48 greedy steps' logits bit-identical). M3 Ultra, MiniCPM5-15B-A2.5B Q4_K_M, tg128 194.4-195.5 -> 201.8-203.5 tok/s (alternated twice); docs/minicpm.md: the first Metal numbers (pp512 3029, pp4096 3007) and where the step goes
- Qwen4's n-gram embedding projections (layers.N.ple.key_proj / value_proj) take adapter updates: AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF's LoRA (rank 1 on every writer, the routed experts and ple.value_proj) attached to unsloth's UD-Q4_K_M failed with 'match no layer', now runs and changes the replies
- Cohere Transcribe 2 (CohereLabs/cohere-transcribe-2.0, cohere_asr_v2) as a speech-to-text family of whisper::Transcriber: the feature extractor (torch-seeded dither, pre-emphasis, 512-point STFT, Slaney mel, per-bin normalization), the FastConformer encoder, the GQA decoder with cross-attention, the language / transcript-mode prompt (<|unklang|> detects), long audio split at quiet points into 35 s chunks, and word timestamps from the CTC head (forced alignment) refined by the word boundary head; --transcript-mode / transcript_mode in the CLI, server form, C API JSON and TranscribeOptions; on the release's 28 FLEURS clips the same transcripts as transformers in both modes on CPU and CUDA and the same 942 word times; 28x real time on the CPU, 31x with CUDA matmuls; tiny random checkpoint tests (lib and server); docs/cohere-transcribe.md
- openbmb/MiniCPM5-15B-A2.5B (minicpm5_moe) on the Qwen code path, safetensors and llama.cpp GGUF: gated attention (per-head query then gate rows; GGUF's attn_q / attn_gate interleaved back at load), a dense first layer, 16 of 160 sigmoid-routed experts with the selection bias, renormalized weights x 3.66, plus an ungated shared expert; the GPU decode / prefill plans take sigmoid routing with an ungated shared expert (CUDA dtopk mode 2, as Metal's); chat::MiniCpmChat (`<s>` + ChatML, <think> block, <function name=..><param name=..> tool calls) byte-identical to the template; GGUF minicpm5 pre-tokenizer. Against transformers' modeling code in float32 on the released weights: KL 1.1e-8 (20 tokens) / 2.9e-5 (1338 tokens) on the CPU, 3.5e-6 / 8.5e-7 on CUDA, same top token; Q4_K_M as close to the reference on its own weights as llama.cpp. RTX PRO 6000: decode 194 tok/s bf16, 302 tok/s Q4_K_M; prefill ~600 / ~1240 tok/s; CPU 20 / 60 tok/s decode
- *(server)* the server tests keep away from the API keys stored on the machine (keys_dir=none unless a test sets one): with keys in ~/.cache/oxinfer/keys four of them found a server that was not keyless (401 where 200 / 403 was expected, web_read_only false)
- GLP vectors (weightless, https://weightle.ss/): a "glp" entry / --glp FILE[:A] applies a GGUF Layer Projection file as its glp.* metadata says, h -= alpha (h . d) d at layer N's output (residual_stream_post_layer; GPU decode included) or at the attention / MLP block's write (attn_out_pre_residual, ffn_out_pre_residual), or adds it (glp.mode add, plain control vectors); rank-k orthonormal bases, dir/layer scales, spec versions 1-3; unknown modes, versions and hook points, the hc fold site, bad bases and layer-id mismatches are refused, a projection file given to steer / ablate / heretic is an error; Qwen3-0.6B: an additive GLP file gives the same tokens as --steer, projection the same tokens on CUDA and CPU

## [0.0.36](https://github.com/KarpelesLab/oxinfer/compare/v0.0.35...v0.0.36) - 2026-12-07

### Added

- *(cli)* oxinfer lora-train trains Qwen3.5 adapters
- *(lora-train)* LoRA gradients for Qwen3.5 through its Gated DeltaNet layers
- *(qwen4)* MTP drafts on the device for Qwen4-Exp
- *(cluster)* a loaded model moves to a much faster member once it is free
- *(cluster)* a request another member sent may move on
- *(cluster)* members measure their GPU's memory bandwidth

### Fixed

- *(cluster)* a copy that has answered nothing is not taken for 10 tok/s
- *(lora-train)* a quantized base's transposed weights in bf16, not f32
- *(vulkan)* the device probe lists the devices in a child process on Linux
- *(longcat-avatar)* no subtract overflow for single clips of 13 frames or fewer
- *(cluster)* a model moves only when the move pays for its load
- *(cluster)* a member busy all the time publishes its GPU bandwidth
- *(cluster)* a join to a member that is down is kept and completes
- *(lora-train)* attention gradients independent of the pool's size
- *(spec)* MTP's cost policy prices rounds as they run
- *(spec)* DSpark's cost policy no longer locks a length out
- *(cuda)* Inkling's pass graphs are built, not captured from the stream
- *(vulkan)* the device probe no longer races the process's exit
- *(cluster)* measure the GPU once the server runs on it
- *(cluster)* a busy HTTP port is not dialed as the cluster port
- *(cluster)* a node that joins keeps the member at once

### Other

- *(performance)* CPU attention on the M3 Ultra, the NEON softmax, SAM, the tower beside CUDA
- *(vision)* the Qwen tower's NEON attention beside CUDA too
- *(attn)* f32 value slices of a whole 128-byte line on Apple's cores
- *(vision)* NEON softmax step 8 query vectors at a time, cheaper exponential
- *(cluster)* the waiting requests' run again with the fresh copy's fix
- *(cluster)* a test cluster of four machines on one LAN
- *(cluster)* OXINFER_CLUSTER_GPU_BUSY shortens the busy GPU watch for a run
- *(learning)* Qwen3.5 training against PyTorch and peft, aarch64, long episodes, q8 / q4, 27B, Alpaca
- *(lora-train)* qwen35_train takes --quant, generates multi-line replies
- *(lora-train)* attention's backward in a query pass and a key-block pass
- *(lora-train)* Qwen3.5 gradients and adapters against PyTorch and peft
- *(cluster)* the burst of forwarded requests waits up to 300 s for an answer (the 90 s read timeout ran out on the 4-core Windows runner: status 0 after 91.9 s)
- --idle-shutdown MIN (idle_shutdown_min; library, C API, config): the listeners stop after MIN minutes with no model loaded or loading, no model request in flight and no download / load / video job, counted from the start or from when the last of these ended (the last model's unload); requests without a model do not count; oxi_server_wait blocks until the server stops, Running::is_stopped
- org/name:QUANT fetches a split model's n-gram part from a folder below the parts (ISTA-DASLab's Qwen4-35B-A3B GSQ-RCO builds ship every build's second part once as ngram/*-BF16.gguf and *-Q8_0.gguf): the table already in the cache, else the smallest, linked under the part's name; IQ2_S runs whole on CUDA (RTX PRO 6000: 110-153 tok/s decode) and at 19 tok/s on the CPU
- *(qwen4)* multi-token kernels, MTP and start-up, measured
- *(spec)* CUDA verification prior from the new multi-token kernels
- *(qwen)* Qwen4's experts go up while the plans build their graphs
- *(cli)* a faster exit after a Qwen-family reply
- *(cuda)* int8 multi-token matvecs unpack each weight block once
- *(cuda)* multi-token matvecs read each weight once per step
- *(performance)* decode attention on aarch64, the tower attention's exponential
- *(vision)* fused exponential in the tower attention, and the kernel on NEON
- *(attn)* NEON half caches and AVX-512 values in decode attention
- *(cuda)* the freed-memory test's load check takes the unload check's margin
- *(qwen4)* llama.cpp's distance is the model's own rounding sensitivity
- *(decode-kl)* compare with llama.cpp's logits at the same positions
- *(cluster)* GPU bandwidth measured on the DGX Spark and the M3 Ultra
- *(cluster)* models and requests move between separate processes
- *(learning)* training Qwen3.5 adapters with oxinfer lora-train
- *(lora-train)* the record budget follows the machine's memory
- *(lora-train)* Qwen3.5 episodes keep their layer records when they fit
- *(lora-train)* the Qwen3.5 delta rule's backward on the vector kernels
- *(qwen)* the tower's attention time since the AVX-512 softmax
- *(cpu)* clippy on the attention bench and the 16-key score kernel
- *(perf)* x86-64 CPU long-context decode attention
- *(cpu)* decode attention scores 16 keys at a time on AVX-512
- *(cpu)* decode attention scores the cache by contiguous blocks of positions
- *(perf)* the towers' attention kernel, round 2
- *(vision)* the tower attention's softmax on AVX-512 intrinsics, 64-query tiles
- *(platforms)* DSpark and MTP cost policies, measured
- *(spec)* a measured CUDA prior for verification costs
- *(qwen4)* CUDA MTP on the device, batched verification, start-up
- *(cuda)* upload a plan's GGUF experts in one allocation, page-locked
- *(cuda)* one launch per op for all tokens of a multi-token step
- *(cuda)* Qwen3.5 / 3.6 MoE and Gemma 4 26B-A4B GGUF decoding checked
- *(cluster)* a restarted member's store is read before it starts

## [0.0.35](https://github.com/KarpelesLab/oxinfer/compare/v0.0.34...v0.0.35) - 2026-12-05

### Other

- *(cluster)* the memory split test reads one link speed from both ends
- *(cluster)* the automatic split test reads one link speed from both ends

## [0.0.34](https://github.com/KarpelesLab/oxinfer/compare/v0.0.33...v0.0.34) - 2026-12-05

### Added

- *(cluster)* route by finish time, move waiting requests, add copies
- *(cluster)* place models by GPU bandwidth, decode plans and current use
- *(qwen4)* looped Qwen4, the loop adapter of Looped-Qwen4-35B-A3B

### Fixed

- *(cluster)* a request for a split model goes to its front while it loads
- *(cluster)* a connect says whether the member was known before it

### Other

- *(advisor)* gpu_tok_s keeps its signature, gpu_tok_s_on takes a device
- *(cluster)* the member from before the push polls three times within 5 s
- *(cluster)* the split tests read one link speed from both ends
- *(cluster)* the member that is away has written its members before it stops
- *(cluster)* the member that restarts keeps its port while the others move
- *(cluster)* the best-link split test takes no lock in a member's order
- *(qwen4)* looped Qwen4, what was checked and measured

## [0.0.33](https://github.com/KarpelesLab/oxinfer/compare/v0.0.32...v0.0.33) - 2026-12-04

### Added

- *(cuda)* Qwen4-Exp ops and GGUF experts in the decode plans
- *(examples)* decode_kl --gpu, GPU decoding against the f32 reference

### Fixed

- *(metal)* device-coherent partials in the split attention merges

### Other

- *(qwen4)* CUDA decoding measured on an RTX PRO 6000
- *(qwen4)* keep the recurrent states on the device between steps
- *(qwen4)* Qwen4-35B-A3B on Metal (M3 Ultra): agreement, speed
- *(qwen4)* the tiny release-layout checkpoint on Metal

## [0.0.32](https://github.com/KarpelesLab/oxinfer/compare/v0.0.31...v0.0.32) - 2026-12-04

### Added

- *(qwen4)* Qwen4 checkpoints, chat format and catalog entries
- *(qwen4)* read unsloth's merged qwen4exp GGUF weights

### Other

- *(qwen4)* Qwen4-35B-A3B packagings, agreement, speed
- *(qwen4)* tiny checkpoint in the release's layout
- *(performance)* DGX Spark decode kernels and states in place
- *(cuda)* MTP drafts on the device on unified memory too
- *(cuda)* verification steps and rewinds on the host's states in place
- *(cuda)* recurrent states in place on a device that walks host pages
- *(cuda)* int8 matvecs for Q5_K and IQ4_XS on unified memory
- *(cuda)* matvec rows through shared memory on unified memory
- vision encoder speed, before and after
- *(qwen-vision)* the tower's attention on the blocked CPU kernel
- *(unlimited-ocr)* SAM attention without a score matrix
- CUDA image generation round 2 (UNet plan, FLUX.2 passes, loading)
- *(sd)* convert checkpoint tensors on the thread pool while loading
- *(sd)* whole UNet passes on CUDA
- *(flux2)* whole transformer passes on CUDA
- *(performance)* x86-64 CPU decoding, K-quants per 256 and half KV caches
- *(attn)* half KV caches on the CPU (kv_cache=f16) for Qwen and Llama
- *(ggml)* Q4_K and Q5_K decode on per-256 activations on x86-64
- *(performance)* Qwen3.5 decoding and MTP on an RTX 5080
- *(qwen)* MTP drafts on the CUDA card, MTP default again
- *(cuda)* recurrent states page-locked and kept on the device

## [0.0.31](https://github.com/KarpelesLab/oxinfer/compare/v0.0.30...v0.0.31) - 2026-12-02

### Added

- *(unlimited-svg)* baidu/Unlimited-SVG, an image redrawn as SVG
- *(advisor)* Qwen3.5-4B and Qwen3.5-4B-Base in the catalog
- *(kandinsky-sr)* command line, server route and catalog entry
- *(kandinsky-sr)* Kandinsky ImageSR 2.0 super-resolution pipeline
- *(api)* constructors and Default for the public option, input and result structs

### Fixed

- *(server)* a request cancelled before it generates produces no tokens
- *(cli)* say when a Qwen-family folder has no chat template
- *(tokenizer)* take the added tokens only tokenizer_config.json lists

### Other

- *(unlimited-svg)* the model page, the model table, verification
- *(qwen)* Qwen3.5-4B and its Base model, and what adapts them here
- *(kandinsky-sr)* Kandinsky ImageSR 2.0
- *(api)* option, request, info and result structs are non_exhaustive
- *(api)* model configuration structs are non_exhaustive
- *(api)* public enums that can grow are non_exhaustive
- the audio models on an x86-64 CPU
- *(audio)* the resampler's dot products at the vector width
- *(demucs)* the transformer's attention on the blocked kernel
- *(snac)* layer buffers reused, Snake copies in its tasks
- *(voice-isolator)* temporaries kept, loops at the vector width
- *(attention)* AVX-512 tiles and vectorized exponentials
- *(arktts)* the codec's convolutions sum 16 lanes with AVX-512
- *(audio)* the speech resampler tabulates its kernels

## [0.0.30](https://github.com/KarpelesLab/oxinfer/compare/v0.0.29...v0.0.30) - 2026-12-02

### Added

- *(flux2)* command line, server image routes and catalog entry
- *(flux2)* FLUX.2 [klein] text to image and reference editing
- *(flux)* SwiGLU blocks and FLUX.2 block layouts
- *(qwen)* per-token attention lists for a session's pass
- *(ergo)* --model Amazon-FMR/Ergo on the CLI, in the engine and the catalog
- *(ergo)* Amazon Ergo, its MXFP4 experts read in place
- *(web)* the Hugging Face token on the API keys page
- *(server)* an admin sets the Hugging Face token of the cluster
- *(hf)* the hub token comes from one accessor a server can set

### Fixed

- *(api)* Family and VerifyBackend keep their values, new variants go last
- *(flux)* T5 no longer fills a CUDA card before the transformer loads

### Other

- *(cluster)* the three-node stall tests do not depend on how long a member is avoided
- *(performance)* serving on an x86-64 CPU, before and after, against llama.cpp
- *(cluster)* the split test waits for the front's load to reach the member asked
- *(cpu)* attention keeps its score buffers, a batched step its temporaries
- *(cpu)* one-token GGUF rows go four at a time on x86-64
- *(cpu)* the argmax of a vocabulary of logits is vectorized on x86-64
- *(server)* a connection is accepted when it comes, a token sent when made
- *(cpu)* GGUF decode kernels take the tokens of a pass side by side
- *(server)* concurrent requests batch their decode steps on the CPU
- *(flux2)* what runs, the comparison with diffusers, speed
- *(qwen-image)* the one-step failure, as seen and not explained
- *(performance)* the DGX Spark's multi-token steps
- *(cuda)* speculative decoding stays the default on unified memory
- *(dspark)* a length's first verification is priced by the prior
- *(qwen)* a verification pass keeps its snapshot buffers
- *(cuda)* multi-token steps on the prompt GEMMs on unified memory
- image generation on CUDA end to end, before and after
- *(cuda)* whole passes for Stable Diffusion 3 and Qwen-Image
- *(cuda)* AutoencoderKL keeps its activations on the device
- *(ergo)* the first real layer with experts, as downloaded
- *(ergo)* the command line against transformers through the release's chat template
- *(ergo)* what was read, compared and checked, and what was not run
- *(cluster)* a failed stall test says what each node sent and avoids
- *(server)* the Hugging Face token, alone and in a cluster
- *(cluster)* the stall tests say what was seen when a member is not avoided

## [0.0.29](https://github.com/KarpelesLab/oxinfer/compare/v0.0.28...v0.0.29) - 2026-12-01

### Added

- *(cluster)* a member that makes no progress is passed over
- *(heretic)* the search, with its result as hooks and as a LoRA adapter
- *(intervene)* Heretic's weighted ablation of block outputs
- *(server)* the /v1/fhe endpoints and the oxinfer fhe client
- *(fhe)* encrypted circuits and two prototype models
- *(fhe)* a CKKS core behind the fhe feature
- *(server)* the open files and their limit in the status
- *(server)* the server raises its limit of open files at start
- *(cluster)* status says when an address last answered
- *(flux)* Chroma1-HD text to image
- *(gpu)* attention with a rank-one score bias
- *(server)* a trusted certificate when public port 443 or 80 is served
- *(server)* HTTPS and plain HTTP on the same port

### Fixed

- *(cluster)* nothing is loaded beside memory that cannot be unloaded
- *(cluster)* one poll that cannot connect does not end the requests
- *(cluster)* reverse links are not opened and closed by turns
- *(cluster)* a link's rate is the best burst of the last hour
- *(advisor)* a model listed by its path is the catalog's model it is
- *(cluster)* a node that joins is met once it holds the secret
- *(server)* nothing writes the key store without the writers' lock
- *(cluster)* a request ended here is not the peer's other request
- *(hf)* a one-off GET closes its connection
- *(cluster)* a member that refuses a forwarded request does not stop the server
- *(cluster)* GET /health no longer stops a server that has a member down
- *(cluster)* a link that fails for want of descriptors is not the member's fault
- *(cluster)* the cluster port survives an accept that fails
- *(server)* clients that keep their connections no longer hold every worker
- *(server)* the listener sheds connections when no descriptor is left
- *(hf)* say that no hub answered, and what a 401 can mean
- *(hf)* leave a pipeline's non-EMA weights and safety checker out
- *(server)* plan and download catalog models that are one file of a repository
- *(server)* name the quants when a GGUF repository is asked for bare
- *(advisor)* catalog ids of GGUF repositories carry their quant
- *(hf)* GGUF quants kept twice or sharing a part one folder up
- *(hf)* a download of LongCat-Video-Avatar takes its weights
- *(hf)* download a model's codec or tokenizer folder with its weights
- *(hf)* fetch LTX-2.5 through the server, from its public mirror
- *(hf)* fetch ZONOS3 by its repo id through the server
- *(hf)* fetch OCRia's ONNX files through the server
- *(hf)* fetch the voice isolator's checkpoints through the server
- *(cluster)* a farewell heard from another member is not passed on
- *(cluster)* keep what a member's polls say while it is unreachable
- *(server)* its own machine needs no key, unless --no-local-admin
- *(cluster)* wait for the cluster port used before
- *(cluster)* drop a member's addresses on a port it left
- *(cluster)* keep the state file's members until they are met
- *(server)* let its own machine manage a server open to the network

### Other

- *(cluster)* the stall tests avoid a member for longer than an answer takes
- *(cluster)* a member that takes a request and produces nothing
- *(heretic)* in memory of Philipp Emanuel Weidmann
- *(heretic)* the method, its parameters, the command, what was measured
- *(lora)* one writer for PEFT adapter folders
- *(fhe)* the design document for inference over FHE
- *(server)* connections and open files
- *(cluster)* what leaves a member holding connections for ever
- *(server)* the descriptors of a server, counted
- *(flux)* whole transformer passes on CUDA, what was measured
- *(flux)* whole FLUX.1 / Chroma transformer passes on CUDA
- *(verification)* how to run the catalog's listing audit
- *(models)* the forms of a model id and the catalog ids with a quant
- *(hf)* a listing audit of the whole catalog
- *(server)* requests from the machine itself, and --no-local-admin
- *(cluster)* a member that comes back on another port
- *(cluster)* keys travel whichever member dials
- *(chroma)* Chroma1-HD, what differs from FLUX.1 and what was measured
- *(cluster)* the time a refused connection takes on Windows
- *(cluster)* the unload answer's members in any order

## [0.0.28](https://github.com/KarpelesLab/oxinfer/compare/v0.0.27...v0.0.28) - 2026-12-01

### Added

- *(web)* two-level navigation in place of the flat row of tabs
- *(demucs)* music source separation with Hybrid Transformer Demucs
- *(torch)* read a checkpoint's whole object, not only its tensors
- *(cluster)* one cost model decides where a model goes
- *(server)* a running server installs a newer release by itself

### Fixed

- *(cluster)* a member without the files is judged by the memory the model takes

### Other

- *(web)* the navigation in two levels, and what was checked of it
- *(cluster)* how often the members talk, and when a dead one is found
- *(cluster)* an idle cluster polls every 15 s, on one thread a member
- *(demucs)* the models, the command, agreement with the reference and speed
- *(cluster)* where a model goes, and what to check on real machines
- *(server)* the update a running server makes by itself

## [0.0.27](https://github.com/KarpelesLab/oxinfer/compare/v0.0.26...v0.0.27) - 2026-11-30

### Added

- *(server)* keep a Mac awake while serve or web runs
- *(cluster)* connect to a member by address with the secret held
- *(cli)* oxinfer keys acts on the store file when the server cannot
- *(server)* a key store written by another process is taken in
- *(web)* a Keys page, and the page under a user key
- *(cli)* oxinfer keys add, list and revoke
- *(server)* API keys with admin and user roles, shared by a cluster
- *(hf)* a scope in which a thread fetches nothing from the hub
- *(cluster)* reverse links in cluster status and the web page
- *(cluster)* reverse links to a member nobody can dial
- *(web)* the cluster's models in the pickers and the Models page
- *(cluster)* one model list, loads and downloads on the best member

### Fixed

- *(cluster)* an address only seen is not passed on before it answers
- *(fullrust)* network map, RSS and NEON attention in the static binary
- *(fullrust)* private files, exec and parallel reads in the static binary

### Other

- *(cluster)* the connect command, run between two local servers
- *(server)* two tests that failed on Windows only
- *(server)* the key store acted on directly, and taken in by a server
- *(server)* API keys, in the server, the cluster, the GUI and the CLI
- *(cluster)* reverse links, and what was checked of them
- *(cluster)* a member with room but no files does not stop a split
- *(cluster)* the models of a cluster, and who may manage them

## [0.0.26](https://github.com/KarpelesLab/oxinfer/compare/v0.0.25...v0.0.26) - 2026-11-30

### Added

- *(release)* [**breaking**] Linux binaries are static only, no glibc builds
- *(update)* arm64 fullrust builds have their own asset name

### Fixed

- *(fullrust)* map weight files in the static binary
- *(cluster)* a fresh farewell stands against a late handshake
- *(deps)* dldota 0.1.3 and dlsym 0.1.1, for the aarch64 static binary

### Other

- *(fullrust)* map weight files with memmap2 again

## [0.0.25](https://github.com/KarpelesLab/oxinfer/compare/v0.0.24...v0.0.25) - 2026-11-29

### Added

- *(cluster)* a split link for an engine outside the server
- *(web)* a Cluster page
- *(cluster)* a masterless cluster of servers
- *(metal)* gpu_defer_expert_release defaults to auto: the checkpoint's experts held until the plan is built only while the system's free memory stays above a quarter of RAM (platform::free_memory: MemAvailable, kern.memorystatus_level), else given back layer by layer; on / off force it
- *(metal)* gpu_defer_expert_release (default on): when a tiled-experts plan build gives the checkpoint's experts back, after the build (faster first prompt) or layer by layer (lower peak); --gpu-defer-expert-release, engine / server / C API key
- *(web)* oxinfer web keeps chat conversations in the disk prompt cache by default (~/.cache/oxinfer/prompt-cache, 20 GB cap; --prompt-cache none turns it off; serve unchanged)
- *(examples)* measure a split model's conversations
- *(split)* GLM-5.3 and GLM-5.3-Flash across two machines
- *(web)* peers on the status page
- *(split)* one Qwen-path model across two machines
- *(server)* peers, one endpoint over several machines

### Fixed

- *(examples)* split_chat's system prompt has no date
- *(split)* the worker's half of a pass takes the front's kernels
- *(cluster)* a node that left ignores its old cluster's gossip
- *(cluster)* a split front counts its half; memory left for models
- *(cluster)* remembered addresses that never answer are given up
- *(cluster)* a missed poll does not end a split
- *(cluster)* one front per model, quiet members, clean model list
- *(cluster)* every file of a GGUF counted, unknown GPU memory not zero
- *(opencode)* write a model's trained context by default
- *(server)* a conversation returns to a peer that just loaded its model
- *(server)* peers under concurrent requests

### Other

- *(cluster)* why a split differed from the whole, and two evenings
- *(cluster)* the times of the Sparks' runs as the files say
- *(cluster)* the figures of the build left running
- *(cluster)* the cluster, its security, and what two Sparks showed
- *(split)* a worker's layers served over any stream
- *(cluster)* serving the split GLM-5.3-Flash
- *(cluster)* GLM-5.3-Flash Q4_K on two Sparks, measured
- *(cluster)* GLM-5.3-Flash across two machines
- *(split)* a GLM-5.3-Flash conversation through the engine
- *(web)* rebuild the bundled GUI with the status page's peers table
- *(cluster)* two machines, with the measurements
- *(cuda)* the int8 prefill GEMM on the RTX 5080 and the GB10
- *(cuda)* int8 prefill GEMM for Q3_K, IQ4_XS, IQ4_NL and IQ3
- *(cuda)* gate / up pair of a prefill plan in one int8 GEMM launch
- *(cuda)* int8 prefill GEMM for Q4_K, Q5_K, Q6_K and Q8_0

## [0.0.24](https://github.com/KarpelesLab/oxinfer/compare/v0.0.23...v0.0.24) - 2026-11-27

### Added

- *(engine)* adapters attach to Inkling-2 while its MTP head drafts
- *(inkling)* LoRA side paths in the CUDA engine
- *(opencode)* context cap, profile entries and an outcome plugin
- *(minimax-h3)* float32 attention by default without a LoRA too (1344x768 18% faster than split and closer to the CPU); the turbo LoRA clip on Metal now 40.3 dB from the CPU's
- *(ltx)* the latent upsamplers as whole Metal passes, text to audio on Metal, one copy of the LoRA side paths for every strength; fix(ltx): the distilled LoRA's small updates (gates x14) and its gates on Metal
- *(sampling)* no_repeat_ngram everywhere: --no-repeat-ngram, the request field no_repeat_ngram_size, the C API setting, the web GUI
- *(ocria)* LayoutNet with LiteParse's projection and table decoder: layout blocks, tables and Markdown of an image, as LiteParse gets them
- *(minimax-h3)* FP8 and NVFP4 transformers on Metal; MiniMax-H3-Image from ComfyUI's single files, on Metal
- *(ltx)* the video VAE encoder as whole Metal passes (25 frames at 384x256: 6 -> 0.25 s), measured runs
- *(ltx)* audio to video, retake, text to audio and the HQ pipeline's res2s sampler
- *(ltx)* the int8 ConvRot text encoder on the GPU prefill plan (a 12-token prompt 3.3 -> 0.33 s)
- *(ltx)* the prompt enhancer bans repeated 5-token sequences (no_repeat_ngram_size), as the reference
- *(ocria)* the detector, router and recognizers on the GPU (Metal operators for the ONNX interpreter); device=auto takes it for large pages (2000 x 2600 page 77.7 -> 50.4 ms)
- *(ocria)* photos upright per their EXIF orientation (on by default, `exif` switch everywhere); docs: LiteParse's page orientation is all here
- *(ocria)* rec_latin with onnxruntime's int8 arithmetic: the same characters at all 12,224 steps as its int8 kernels (was 5 off), confidences within 6e-8
- *(depth)* Depth Pro 2 H verified against the reference; video in buffered and unbuffered modes (CLI, library, C API, server)
- *(lora-train)* train Inkling-2 adapters with oxinfer lora-train
- *(inkling)* attach and switch adapters on a loaded Inkling-2 model
- *(inkling)* LoRA gradients for Inkling-2 on the CPU
- *(cli)* oxinfer lora-train trains a profile's adapter
- *(lora-train)* train a LoRA from logged episodes and outcomes
- *(server)* profiles, MODEL@PROFILE logs episodes and takes outcomes
- *(lora)* attach adapters to a loaded model, switched per request
- *(nemotron-image)* source images as earlier turns with instruction guidance; why edits stay hazy
- *(minimax-h3)* the transformer, the video VAE decoder and Sulphur-3's corrector as whole Metal passes
- *(nemotron-h)* Metal prefill plans, batched rows and multi-token plans for Mamba-2 / sigmoid routing / squared-ReLU experts; experts read once; Nemotron-Labs-Image runs its N images in lockstep
- *(ocr)* OCRia-nano-1 (llamaindex/OCRia-nano-1): LiteParse's OCR models on oxinfer's own ONNX interpreter, the line detector, script router and Latin / CJK / right-to-left / world recognizers, with LiteParse's page pipeline
- *(depth)* Apple Depth Pro 2 (apple/DepthPro2-S / -B / -L / -H) with its focal length estimator: image in, metric depth map out
- *(voice isolation)* Inworld Voice Isolator (inworld/voice-isolator), offline and realtime streaming, 48 kHz audio in, the voice out
- *(ltx)* the release's prompt enhancer (--enhance-prompt / --prompt-enhancer MODEL, enhance_prompt in the server and C API)
- *(ltx)* whole GPU passes for the text connectors, the video VAE decoder and the vocoder (768x512x121 two stages 80.4 -> 53.9 s: VAE 23.1 -> 3.3 s, audio 4.4 -> 0.6 s, connectors 2.3 -> 0.4 s)
- *(ltx)* NVFP4 transformer on Metal (mma_NVFP4: E2M1 codes, E4M3 scales and the tensor-wide factor dequantized in the matrix-unit GEMMs; 5.9e-5 / 1.0e-4 from the CPU path, 0.54 s a forward at 384x256x25 like int8)
- *(ltx)* the release's DFR temporal rounds for temporal upscaling (keyframe canvas with generated slots, tiled refinement between keyframes, up to two rounds)
- *(ltx)* the DiffVAE diffusion video decoder (--vae diff), on Metal
- *(ltx)* guidance for the dev transformer, H.264 re-compression of conditioning images, noise from files and a whole-pipeline comparison with the reference
- *(nemotron-image)* nvidia/Nemotron-Labs-Image-30B-A3B text to image (Nemotron-H writes visual tokens, the L24SQ ViT tokenizer renders them), Nemotron-H whole-step Metal decoding
- *(bonsai)* Ternary-Bonsai 2.5 27B on Metal and NEON: Hadamard-folded ternary weights in the decode / prefill plans, NEON PQ2_0 / PTQ1_0 dots, PrismML's mmproj names and Q8_0 towers
- *(minimax-h3)* SulphurAI/Sulphur-3: asym_w4a8_int8 weights, header-only comfy_quant entries, kohya LoRAs, the H3 corrector, motion / structure guidance, GGUF text encoder vision tower from mmproj
- *(ltx)* LTX-2.5 audio-video generation (distilled two-stage t2v / i2v, upsamplers, duration head, LoRAs; whole transformer passes on Metal)

### Fixed

- *(server)* say how Orpheus is served, and name a GGUF repo's files
- *(hf)* cached models load when the hub does not answer
- *(chat)* default system prompt without the time of day
- *(video)* MP4s at their exact frame rate (24 fps was stored as 1000/41), NTSC rates as num / 1001
- *(cuda)* Q8_0 int8 matvec read past its last block
- *(minimax-h3)* LoRA'd transformers on Metal within 5e-5 of the CPU (hi + lo projection inputs, float32 attention, the text refined on the CPU, unit-scale int8 / FP8 twins)
- *(clippy)* the device VAE fields and conv helpers only CUDA builds use are allowed as dead code elsewhere
- *(vae)* allow the CUDA-only fields unused in builds without CUDA
- *(tests)* keep the lib tests' backend on the CPU
- *(ltx)* the Metal vocoder's GEMM inputs as two halves (34.8 -> 54.5 dB from the CPU path)
- *(cli)* lora-train checks --neg-clip without a negated comparison
- *(longcat-avatar)* round the VAE's biases and gains to bf16
- *(update)* fall back to the newest release with a binary

### Other

- *(inkling)* LoRA adapters on the CUDA engine, and with the MTP head
- *(weights)* offline loads and hubs that do not answer
- *(metal)* give the checkpoint's experts back after a plan build, not layer by layer during it (one-shot first token 0.15-1.3 s sooner on MoE GGUFs)
- *(metal)* Q2_0 / PQ2_0 GEMM codes two bytes per 32-bit op, PQ2_0 tiles read a block once (27B PQ2_0 prefill GEMMs -3.1%, logits identical)
- *(cuda)* prompts on the GB10 on master's plans, beside llama.cpp
- *(cuda)* delta rule recurrence on a block per head on unified memory
- *(cuda)* 1024-token prefill steps for small graphs on unified memory
- *(cuda)* 512 x 64 GEMM tiles for 8-bit and wider weights
- *(cuda)* the LM head after a Q8 or Q4 prompt on the device
- *(cuda)* prefill plans for Q8 and Q4 weights
- *(voice-isolator)* crossfade lanes share their projections, 32 x 16 GEMM tiles, cache compaction on the GPU (two-lane steps 8.7 -> 4.6 ms p90, compacting pushes 126 ms -> under 20 ms)
- *(metal)* PTQ1_0 GEMM digits two bytes per 32-bit op; prefill now level with PQ2_0 (pp2048 615-629 -> 666-682 tok/s, PQ2_0 661-671)
- *(nemotron-h)* Mamba-2's scan chunked on the SIMD-group matrices in prefill plans (SSD form; Lightning Q4_0 pp2048 2,773 -> 3,748 tok/s, llama.cpp 2,378)
- *(nemotron-image)* --num-images with guidance runs every image's sequences in one batched GPU step (2 edits of a 1184x880 image 90 -> 69 s, 4 edits 180 -> 135 s)
- Revert "fix(clippy): the device VAE fields and conv helpers only CUDA builds use are allowed as dead code elsewhere"
- *(longcat-avatar)* the speed work's numbers, profiles and checks
- *(longcat-avatar)* keep the blocks on the device when the VAE has room
- *(longcat-avatar)* norms write the next kernel's operands directly
- *(longcat-avatar)* GEMMs in tiles of 128, fused outputs on shared memory
- *(longcat-avatar)* attention in blocks of 128 queries, less per product
- *(longcat-avatar)* the device VAE's convolutions on the tensor cores
- *(qwen-image)* VAE encode and decode with the frames on the device
- *(longcat-avatar)* VAE passes with the frames kept on the device
- *(cuda)* allow clippy::type_complexity on the batched step's parts (linux gpu clippy)
- *(voice-isolator)* realtime stream steps whole on Metal (20 ms pushes 0.9x -> 4.1x real time, same accuracy)
- *(cuda)* RTX 5080 chat-model round, bf16 plans and batched rows
- *(cuda)* rustfmt the new tests and plan code
- *(cuda)* multi-token int8 matvecs read the weights once
- *(cuda)* a batched step's small ops in one launch for all rows
- *(cuda)* batched decode steps for concurrent requests
- *(cuda)* recurrent states stay on the device between a prompt's chunks
- *(cuda)* a prompt's Gated DeltaNet convolutions over every token at once
- *(cuda)* the Gated DeltaNet rule of a prompt on a warp per state column
- *(cuda)* tensor-core prefill attention at head dimension 256
- *(cuda)* room for a whole prompt's keys and values at its first chunk
- *(cuda)* a prompt's LM head over bf16 weights on the device
- *(cuda)* prefill plans for bf16 safetensors weights
- *(learning)* training Inkling-2 adapters, and profiles on Inkling-2
- *(inkling)* train timings, column-blocked transposes, a real-weight reference
- *(lora)* pin the system prompt of the pool adapter test
- *(learning)* training a LoRA from episodes with oxinfer lora-train
- *(longcat-avatar)* the clips against the reference, DGX Spark speed
- *(nemotron-image)* edits' guidance sequences take each token in one batched GPU step (1184x880 edit 68 -> 46 s, 76 -> 101 tok/s, prefill 12 -> 3.7 s)
- *(nemotron-h)* GPU-sized prefill chunks take the prefill plan's 2048 tokens (3,056-token prompt ~1,950 -> ~2,010 tok/s)
- *(metal)* OXINFER_PF_PROFILE prints each prefill chunk's GPU time by op; docs: where Nemotron-H's prefill time goes (Mamba-2 scan a third, routed experts a third) and the scan variants that lost
- *(metal)* PTQ1_0 GEMM loader reads runs of four trits (prefill ~270 -> 480-640 tok/s on Bonsai 2.5 27B)
- *(ltx)* the guided dev transformer's timing (384x256x25, 30 steps of 4 passes: 73 s)
- *(video)* Sulphur-3: its files, the corrector, the motion / structure guidance, the checks and six CPU runs (W4A8, bf16 + corrector, + guidance, base int8 + tuned LoRA, Ref2VA hybrid with a reference, first frame through the GGUF's mmproj tower); performance: video on the CPU; models: Sulphur-3 row; GGUF text encoders take keyframes
- *(ltx)* measured runs on an M5 Max (768x512x121 two stages in 88 s, i2v, first + last frame, duration head with speech Whisper transcribes word for word, temporal x2, dev + distilled LoRA), bf16 / NVFP4 checks, not-done list; models.md / README rows; advisor timing

## [0.0.23](https://github.com/KarpelesLab/oxinfer/compare/v0.0.22...v0.0.23) - 2026-11-27

### Added

- *(server)* decode_chunk model option (BatchOptions::decode_chunk, batch::chunk_for): the most prompt tokens a chunk reads while other requests of the model decode (default 0, off: Inkling-2-Mini N=8 mixed 94.3 -> 94.1 tok/s, TTFT p50 2.74 -> 1.66 s, p95 8.66 -> 9.26; Qwen3-8B slightly slower)
- *(server, metal)* mixtures of experts batched exactly by default (Gemma 4 26B-A4B, Qwen3 / Qwen3.5 MoE): a batched decode step runs each row's routed experts with the one-token expert kernels' arithmetic (gate / up pairs side by side, every row's weighted down sums in one dispatch: mvx_*_bsum / mvxt_*_bsum, OXINFER_XB=0 a dispatch per row), rows bit for bit their one-token steps (metal::tests::tiled_experts_match every format and tile geometry, tests/gemma_moe_gpu.rs batched rows and chains, gpu_chain tiny Qwen3.5 MoE; 4 / 8 concurrent Gemma 4 26B-A4B and Qwen3.5-35B-A3B replies equal to alone); decode-bound aggregate Gemma 4 26B-A4B Q4_0 4 / 8 requests 126 / 128 -> 266 / 295 tok/s (llama-server 255 / 358), Qwen3.5-35B-A3B Q4_K_M 122 / 122 -> 219 / 247 (196 / 249); mixed 8: 86 -> 158 (183), 98 -> 185 (170)
- *(longcat-avatar)* stage times, reference tool on released weights
- *(advisor)* LongCat-Video-Avatar in the catalog; server refuses it
- *(longcat-avatar)* LongCat-Video-Avatar 1.6 (audio-driven video)
- *(cuda)* int8 rows and query / key ranges in the H3 kernels
- *(whisper)* every encoder hidden state (encode_hidden_states)
- *(t5)* umT5 encoders (a relative-position bias per block)
- *(server, metal inkling)* batched decode steps for Inkling-2 on Metal: one pass whose rows are the decoding sessions' tokens (DevEngine::run_rows, Inkling2Model::forward_rows, TextLm::forward_batch), the matvecs, expert groups and mixes over all rows, the ops on a session's caches and rings (queries, keys / values into its caches, attention, the convolutions after the attention and the experts) encoded per row on its own state at its own position as its one-token pass encodes them (stages of the rows interleaved between barriers: Pe stage filter, InkMetal::per_row), each row's logits bit for bit its one-token pass's (tests/gpu_chain.rs inkling_batched_rows_match_one_token_passes); a DSpark request hands over to plain batched steps when others decode, from a checkpoint of its turn's start that its next prefill goes back to (DsparkDecoder::plain_turn_checkpointed, Target::cut_back); inkling2_bench -b; Inkling-2-Mini UD-IQ3_XXS 8 decode-bound requests 91 -> 150 tok/s (llama-server 115), 4: 88 -> 126 (86), replies equal to alone (4 / 8 greedy; seeded with host sampling)
- *(server, metal)* batched decode steps for Gated DeltaNet models (Qwen3.5 / 3.6 / 3.8): each row's conv and delta rule on its session's own recurrent states with the one-token kernels (gpu::decode::Row::states), the matvecs on the exact multi-token kernels, rows bit for bit their one-token steps (gpu_chain: tiny Qwen3.5 bf16 / Q8 / Q4; 4 concurrent Qwen3.5-9B BF16 and Qwen3.8-27B Q4_K_P replies equal to alone); decode-bound aggregate Qwen3.5-9B BF16 4 / 8 requests 33 -> 108 / 130 tok/s (llama-server 108 / 190), Qwen3.8-27B 21 -> 34 / 31 (47 / 84); OXINFER_BATCH_TRACE notes plans that refuse a batch
- *(server, engine pool)* session cache memory budget: idle sessions over it let go of their caches, least recently used first (stored in the prompt cache first when one is set, restored from there when the conversation comes back), the most recently used kept; under memory pressure idle sessions' caches go before idle models; Engine::cache_bytes / evict_cache, EnginePool::set_cache_budget / trim / evict / idle_caches, ServerOptions::session_cache (--session-cache-gb, session_cache_gb in the C API; default a quarter of RAM, at least 2 GB; none: no limit), session_cache in /api/web/activity
- *(server)* concurrent requests on one chat model (--parallel N, default 4): a session per request over the same weights (EnginePool, Engine::fork) matched by shared conversation prefix; turns on the device (src/batch.rs): prompt chunks interleaved with the others' decoding (waiting prompts shortest first), plain decode steps of the decoding requests batched (Metal DecodePlan::step_rows on the exact multi-token kernels, each row on its own caches; CPU forward_hidden_batch), speculative decoding (DSpark, prompt lookup, chained passes) kept for a request alone and handed over to batched plain steps when another request decodes (DSpark: the draft catches up at the next prompt); each reply equal to its single-request one (mixtures of experts batched only with batch_fast, whose 5+ row steps use the fast-verification kernels); model options parallel / max_batch / batch_fast, OXINFER_BATCH_TRACE; Qwen3-8B Q8_0 8 mixed prompts: agg 56 -> 83 tok/s, TTFT p50 19.8 -> 2.9 s

### Fixed

- *(ci)* whisper_enc_bench needs the hf + media features (feature-subset clippy), FileBytes' len / heap are read on unix only (Windows dead_code)

### Other

- *(metal inkling)* short prompt chunks: the barriers after the loop's message-gate down projections in prefill passes only where the matrix-unit GEMM shares its input scratch (the same arithmetic, the same logits): Inkling-2-Mini UD-IQ3_XXS chunks of 17 / 32 / 64 / 128 tokens 75.8 / 82.9 / 101.2 / 141.3 -> 67.5 / 74.9 / 94.6 / 136.0 ms; OXINFER_INKLING_F32MV_T=N runs the gates' down projections and the router on the matvecs for chunks of up to N tokens (f32 GEMM grids of 2-4 threadgroups: 128 measured best, 17 / 32 tokens 56.8 / 66.1 ms; off by default, it routes some tokens' experts otherwise: last-logit KL to the host 2.4e-3 against 8.4e-4 over five prompts); passes of up to 16 tokens already cost a verification pass of that size (their cost follows the experts touched); docs
- *(performance)* Gemma 4 26B-A4B decode-bound N=8 below the experts' batching figure is the machine's load (9384888 / dde5e9b / 2739799 alternated: 8-row step 26.3-27.8 ms each)
- *(performance)* concurrent requests tables re-run on master 2739799 (Qwen3-8B Q8_0 / Q4_K_M, Gemma 4 26B-A4B Q4_0, Inkling-2-Mini UD-IQ3_XXS; decode-bound and mixed, N = 1, 2, 4, 8; llama-server in the same window)
- *(metal decode)* exact multi-token matvecs: Q4_K gate / up pairs on two packed rows reduced token by token at 6-8 tokens (12288 x 4096 pair, 8 tokens 622 -> 493 us), LM heads (32768+ rows) on more rows a threadgroup at 6-8 tokens (151936 x 4096: Q6_K 4874 -> 2762 us, Q4_K 4894 -> 2975, Q8_0 2952 -> 2640); Qwen3-8B Q4_K_M batched step at 8 rows 42.6 -> 38.6 ms (1 / 2 / 4 rows and Q8_0 unchanged); the per-token kinds take rows of up to 4 chunks a lane (MvkGeo::c; slower than the kinds keeping a sum per token on long rows, so only by OXINFER_MVK_KIND); every exact matvec adds each chunk's dot product without contraction (mv_acc, mvk_*: the compiler fused it where a loop's shape let it, so kernels of several chunks a lane matched the one-token kernel in some instantiations only); decode_mvk_matches_single_token covers 3072- and 12288-value rows; wider SIMD-group splits for long rows measured and not kept (docs)
- *(metal decode)* one-token attention split finely over the keys (dec_attv_* / dec_attvr_* with the RoPE fused: the lanes across a head's dimensions and the SIMD-groups across the keys, each key one coalesced row load, the first rows loaded before the queries are made, chunks of 32+ keys for ~64 threadgroups a layer, the last of a head's threadgroups merging the chunks in order, no combine stage; up to 4096 keys and G x D <= 32, dec_attn_* past that; multi-token plans' tokens and step rows take the same kernel at the same chunking, so batched rows keep their one-token bits; OXINFER_DEC_ATTV=0 gives the logits of before bit for bit, OXINFER_DEC_ATTV_MAX / _TGS / _CMIN): Gemma 4 26B-A4B attention 11.3 -> 7.5 us a layer, pass 6172 -> 6074 us; tg128 26B-A4B Q4_0 162.6 / 160.4 -> 164.1 / 167.1 tok/s (llama.cpp 130 / 112), E4B Q8_0 96.7 / 97.7 -> 99.8 / 100.1 (84), Qwen3.5-35B-A3B 139.8 / 143.2 -> 141.8 / 145.7 (112 / 100); pf_check 64/64 greedy tokens on 26B-A4B, E4B, Qwen3.5-35B-A3B, Qwen3.8-27B (also after a 10k-token prompt on the 26B-A4B); dec_attv_matches_attn; docs: Metal decode round 4 (the Gated DeltaNet rule on more threadgroups and the conv folded into it measured and dropped: the rule moves 2 MB of f32 state a layer near the memory's rate)
- *(metal decode)* exact multi-token matvecs that scale further: rows of one chunk a lane reduced token by token (MvkKind::OneF/OneH/OneP, mvk_one: no T x NR accumulators; 4096 x 4096 at 8 tokens Q8_0 92 -> 63 us, Q4_K 90 -> 78, Q4_0 80 -> 72), packed Q8_0 / Q4_K quants unpacked at each use (MvkKind::Packed; long Q8_0 rows on four rows 329 -> 298 us), row groups a threadgroup (MvkGeo, MVK_G; Q8_0 gate / up pair 385 -> 352 us), each row still the one-token kernel's bits (decode_mvk_matches_single_token, with every kind / rows / groups forced by OXINFER_MVK_KIND / ROWS / G); Qwen3-8B Q8_0 batched step at 8 rows 40.2 -> 34.4 ms (examples/rows_bench.rs); OXINFER_PF_PROFILE also times a batched step's ops by kind; decode_mvk_bench compiles every variant only for the formats / token counts asked (OXINFER_MVK_FMTS, _T, _NR, _H, _GS), OXINFER_MVK_SX0
- *(server)* concurrent sessions keep their conversations (a new one takes an empty or the least recently used session unless it shares whole messages or 256+ bytes), short prompt chunks on the GPU (one token with the draft's features on the one-token kernels, 2-31 tokens on the prefill plan; OXINFER_PREFILL_GPU_SMALL=0 keeps the host path), OXINFER_BATCH_TRACE prints prompt chunks; Qwen3-8B Q8_0 8 mixed requests 77 -> 91 tok/s, TTFT p50 2.38 -> 0.88 s, p95 10.5 -> 6.1 s
- *(longcat-avatar)* the module docs say which part of ftfy is left out
- *(longcat-avatar)* the avatar video page, model and README rows
- *(longcat-avatar)* float16 operands on CUDA by default
- *(longcat-avatar)* the CUDA stack against the CPU's; --download-only
- *(minimax-h3)* the Video carries its frame rate
- *(metal decode)* Gemma 4 MoE layers route beside the dense MLP (decode graphs emit the router's and experts' input norms and the router after the dense gate / up pair, then its down projection and post norm: two stages fewer a layer, the same ops on the same inputs; OXINFER_DEC_MOE_ORDER=0), the router's top-k in one barrier (each SIMD-group's top k, then SIMD-group 0 picks the k best: the same experts in the same order; OXINFER_DEC_TOPK=0), the GLU after a lone matvec in its stores (Gemma 4 E2B / E4B per-layer embedding gates, one-token and exact multi-token plans; OXINFER_DEC_GLU_MV=0), the Gated DeltaNet rule's loads ahead of its norms' barriers; logits bit-identical (pf_check); tg128 Gemma 4 26B-A4B Q4_0 147.5 -> 155 tok/s (llama.cpp 121-127), Q8_0 107 -> 111, Qwen3.5-35B-A3B 140 -> 142; dec_ab prints token hashes, per-configuration engine options, chain=0|1, OXINFER_AB_PROMPT; OXINFER_DEC_ONLY gdnc / gdnr; docs: Metal decode round 3 (stage profile per model, what was measured and dropped), the 26B-A4B chain against one-token steps (same tokens on the concurrent-requests test's prompts)
- *(sampling, metal inkling, dspark)* top-k / top-p / min-p and the repetition penalty chained on the device (ink_fsamp: candidates bounded by fixed-point histograms of quarter nats below the max, bitonic sort, the host's rank-order cuts and draw; the penalty applied by ink_softcap over a device bit set marked by each pass; the host chooses when over 2048 candidates and the chain goes on from its token), min-p (CLI --min-p, request / model option min_p, C API min_p); same seed, same tokens with OXINFER_GPU_CHAIN=0 (the device still chooses, one pass at a time; OXINFER_DEVICE_SAMPLING=0 keeps the host sampler); Inkling embedding norm in the device's order on the host (greedy text identical with and without speculation, also at 10k context); Inkling's drafter by default on Metal: the DSpark decoder takes prompt-lookup drafts at any match length in plain rounds, probes with at most 3 drafts at most every 16 plain steps per draft round (sooner on a long lookup match), keeps drafting only 12% ahead of plain steps, makes the drafter on the GPU after the first prefill chunk; UD-IQ3_XXS top_p 0.95 82 -> 118 tok/s; server: the default drafter within 0-2.5% of lookup alone on short prompts, +6-26% on a 10k-token code edit
- *(sampling, metal inkling)* sampled decoding at greedy speed: whole-vocabulary draws in token order without sorting (sampler::sample_full; dense distributions in speculative rounds, sampler::Dist / speculative_accept_dist), and Inkling-2 sampling chained on the device (ink_samp from a host uniform per queued pass, decode_sampled / decode_sampled_feats for plain, lookup and DSpark rounds; the generator replayed to the tokens kept); UD-IQ3_XXS at the server's defaults (temp 1, top-p 1) 81 -> 120 tok/s, code edit at 10k context with DSpark 71 -> 130; greedy text unchanged; tiny Metal Inkling checkpoint (inkling::tiny::write_tiny_metal) and gpu_chain test
- *(metal)* one copy of the routed experts: decoding reads the tiled copies too (mvxt_*: a lane a row, 16 rows a SIMD-group, each load one run), the checkpoint's experts let go once a layer has them (pages of a GGUF read into memory mapped back from the file, of a mapped one dropped), copies shared with the per-layer MoE uploads; 26B-A4B Q4_0 peak 31.0 -> 18.1 GB (tiles off 18.2), Q8_0 54.7 -> 30.4, Qwen3.5-35B-A3B 43.8 -> 24.5; decode Q4_0 +0.5%, Q8_0 / Q4_K_M -1%; prefill gain kept; tiles default no longer bound to a quarter of RAM
- *(metal, inkling)* prefill flash attention round 2: queries in the arena, probabilities over the scores (32 queries a threadgroup, mask-free tiles), int8 tiles prefetched into registers, the sliding-window layers on the flash kernel (ring and pass rows); pfm_* the same (pfm_128 32 queries); UD-IQ3_XXS 2048 tokens at 128k f16 907 -> 1146 tok/s, q8 381 -> 827, depth 0 1713 -> 1940; parity_bench pp_depth=D (pp N appended at depth)
- *(metal, inkling)* long contexts: flash attention on the matrix units for the prefill passes' full-attention layers (ink_fa_f / _h in place, ink_fa_q from dequantized q8 tiles; relative bias, sink and gate in the kernel), decoding a threadgroup per key head from 16k positions (the same bits), full-attention caches grown by a quarter, f16 caches by default on Metal (kv_cache=auto); UD-IQ3_XXS, 2048 tokens appended at 128k 86 -> 813 tok/s (f32 -> f16 default; llama.cpp 105), decoding there 17.0 -> 49.8 (llama.cpp 28.5); inkling2_ctx_bench --prefill / --text
- *(whisper, cpu)* encoder self-attention on the SME tiles (scores and weighted values as outer products, softmax on NEON), the NEON prompt-attention kernel without SME, bias / GELU / residual epilogues in the prefill GEMMs' jobs
- *(metal)* routed experts of GGUF checkpoints on tiled copies for the prefill GEMMs (each 64-row band block column by block column, K-quants part by part, so a grouped tile's K step reads one run of memory; bit-identical; 26B-A4B Q4_0 512-token pass 115.4 -> 109.2 ms, Q8_0 136.8 -> 127.6, Qwen3.5-35B-A3B 134.7 -> 126.2; option gpu_expert_tiles)

## [0.0.22](https://github.com/KarpelesLab/oxinfer/compare/v0.0.21...v0.0.22) - 2026-11-26

### Added

- Qwen3.5 / 3.6 / 3.8 reuse a conversation's prompt across turns: in-memory prompt checkpoints of the Gated DeltaNet layers' recurrent and conv states (QwenSession::checkpoint / reachable / cut_to; the MTP decoder's layer cache length and pending rows; DSpark drafts through CheckpointTarget), copied back into the buffers GPU decoding reads in place, so a next turn whose past reply lost its thinking goes back to the previous prompt (prompt_checkpoints, default 2); dense, MoE, VL, with MTP or DSpark, CPU and Metal (steps, chains, verification passes); a tiny random Qwen3.5 and DSpark draft (qwen::tiny) for model, engine and server tests. Qwen3.8-27B turn 2 prefill 7.9-8.6 s -> 0.56-0.62 s
- prompt checkpoints and session snapshots with a speculative draft: Inkling-2 with its MTP / DSpark drafter and DeepSeek V4 with its DSpark draft keep the draft's state beside the target's (DsparkDecoder::checkpoint / cut_to over CheckpointTarget: the waiting features, Inkling-2's head rows, a windowed cache's oldest rows; snapshots hold the draft's cache, features and head rows), so a next turn or a regenerated reply reuses the prompt and drafts as a fresh decoder; tiny random Inkling-2 MTP drafter and DeepSeek V4 DSpark draft for tests

### Fixed

- *(clippy)* drop a duplicated too_many_arguments allow on the UNet prep (clippy 1.100 duplicated_attributes, failing CI)
- *(engine)* the trained context is also read from config.json's model_max_length (Inkling-2's safetensors releases: text_config.model_max_length 1048576), so opencode and /v1/models no longer fall back to 32768
- *(chat)* conversations with images reuse the cache past them: each soft token's identity (a hash of its attachment's embeddings and its row, snapshot::MediaMarks / mm::soft_token_marks) is kept beside the cache's tokens and in snapshots' footers, and Engine::chat reuses memory, checkpoints and snapshots as far as the prompt's soft tokens are the same (any placeholder in the reused part used to restart the conversation: opencode's tool results with pictures had Inkling-2 prefill everything after the first one again at each request, ~28k / 126k tokens a turn); parts fed before a checkpoint get their soft tokens (Lm::prefill_only takes overrides); Qwen (M-RoPE spans) keeps the old rule. Prompt cache: no post-reply snapshots for recurrent models (the prompt but its last token is stored; 9.4 GB a turn at 136k tokens), a found shared prefix is touched so it outlives large snapshots, the cap holds for the directory (rescan before evicting; a vanished entry rescans). Inkling-2 tiny model with a vision tower (inkling::tiny::write_tiny_vision); engine, server and snapshot tests. Real model (UD-IQ3_XXS, Metal): tokens fed per turn at 60k 50797 -> 8434, after a restart 1

### Other

- *(sd, metal)* lean 1x1 GEMMs for the UNet transformers, q / k / v in one dispatch with whole-tile half stores (padded heads from padded weight copies), fewer passes (guided SD 1.5 step 43.1 -> 39.4 ms GPU, SDXL 276-292 -> 260-264 ms)
- CUDA decode: single-token steps as a CUDA graph (recorded on the first step and when the session's device buffers or the ops change; OXINFER_CUDA_GRAPH=0 off; the host queues a step in 14 us instead of 415-727), and a layer's q / k / v int8 matvecs of one format in one launch (mvq3_K: each block one matrix's mvq_K block, bit-identical, tested); GPU time per token Llama-3.2-1B 969 -> 898 us, Qwen3-8B 4346 -> 4180; plain decode 844 -> 917 tok/s and 209.8 -> 218.9
- *(cpu, bf16 matvec)* decode epilogues in the matmul's pool jobs, shrinking one-pass blocks, three- and four-token tiles walked in four passes (same bits); Whisper CPU decoder steps on the decode threads
- CUDA prefill plans: a norm or GLU whose output is the next GEMM's input writes its f16 rows too (dnorm_h, dglu_th: the values and range flag dhalf_t would make), so 3 of a layer's 4 conversions go; logits identical; Qwen3-8B Q4_K_M 2048-token prompts 13234 -> 13353 tok/s, Llama-3.2-1B 512 61276 -> 62082; the decode step trace also reports the host's launch time
- *(sd, metal)* UNet GEMM tiles planned by waves (tiles past the last full wave split along their inputs, summed by un_gemm_red), 16x16 / 8x8 convolutions unfolded, cooperative stores for f32 rows (guided SD 1.5 step 47.7 -> 43.1 ms GPU, SDXL 286-288 -> 276-281 ms, SD 1.5 VAE 62.0 -> 60.0 ms)
- *(inkling)* Inkling-2 Mini on a DGX Spark (GB10 and its CPU)
- *(inkling)* short passes' message gates as dot products on the CPU
- *(inkling)* write output pages before downloads on unified devices
- *(inkling)* read weight pages before uploads on unified devices
- *(inkling)* time the CUDA decode kernels on Mini's shapes
- *(inkling)* a lane per block in the CUDA matvecs on unified devices
- CUDA prefill GEMM: the 256-row stream-K tile on 8 warps of 64 x 64 outputs (256 threads, a third fewer fragment loads per MMA), and Q4_K (Q6_K with four threads a row) loads the next step's weight bytes into registers before the current step's MMAs, unpacking after (clock64 per phase showed the loads waiting ~490 cycles on L2); Q4_K 4096 x 12288 196 -> 170 us, 12288 x 4096 210 -> 186, the 128-row kernel 222 -> 204, Q6_K unchanged; logits identical; Qwen3-8B Q4_K_M prompts 13240 -> 13470 tok/s at 512 tokens, 12669 -> 13234 at 2048, Llama-3.2-1B 58828 -> 61276 at 512
- Whisper against whisper.cpp on Metal after the decoder's fused stages (496 s clip, best of two alternated runs): tiny to large-v3 2.29 / 2.13 / 1.87 / 1.72 / 1.78 / 1.57x (was 1.99 / 1.79 / 1.55 / 1.48 / 1.46 / 1.29x), large-v3 8.98 vs 14.13 s, medium 5.45 vs 9.71 s, same word error rates
- *(whisper, metal)* the decoder attention's last chunk of a head merges the chunks (device-coherent partials, a per-head count), no merge stage (medium 4.62 -> 4.56 s, large-v3 7.25 -> 7.17 s decoder, same transcripts)
- CUDA prefill attention: dfattn2 for longer steps (the heads of a GQA group in one 256-thread block, 128 query rows per key / value tile, tiles streamed by cp.async behind the MMAs, longest blocks first; from 1024 positions at head dimension 128, always at 64; OXINFER_CUDA_FATTN2=0/1); Qwen3-8B per layer 512 tokens after 1536 110 -> 91 us, after 3584 218 -> 164, Llama-3.2-1B 2048-token step 121 -> 100; outputs bit-identical to dfattn; Qwen3-8B Q4_K_M 4096-token prompts 11773 -> 12038 tok/s; fattn_bench (ignored) times the kernels
- *(sd, flux, metal)* flash attention in matrix registers (UNet, FLUX.1, Qwen-Image), GEGLU fused into the feed-forward GEMM, group-norm sums spread over channels (guided SD 1.5 step 65.5 -> 47.7 ms GPU, SDXL 353-372 -> 289-304 ms, FLUX.1 Q4_0 1024^2 1.83-1.97 -> 1.70-1.73 s/step)
- *(whisper, metal)* decoder steps in fewer, shorter stages (fused bias / residual / GELU matvec epilogues, a threadgroup-wide LayerNorm kernel, 2 rows a threadgroup), one command buffer per chained step, steps past the end token skipped by indirect dispatch (medium 5.61 -> 4.62 s, large-v3 8.87 -> 7.25 s decoder on the 496 s clip, same transcripts)
- *(cpu prefill)* bit-exact NEON prompt attention check only against the SME GEMM; without SME (M1-M3, CI's runner) the NEON GEMM's head-size-20 edge tiles round to ~1.6e-5 relative, so compare within 1e-4
- *(sd, metal)* UNet GEMMs on 128x64 / 64x64 tiles, lazy base-2 UNet softmax over the scores' memory (guided SD 1.5 step 94.8 -> 65.5 ms GPU, SDXL 467 -> ~365 ms), bf16 prefill GEMMs 64 wide on the matrix units (FLUX.1 bf16 1.95 -> 1.7 s/step), text K/V once per generation, degraded-mode warnings
- *(flux, sd, metal)* T5 and CLIP text encoders as one GPU pass each
- SDXL base 1.0 (public fp16 files) against stable-diffusion.cpp, 1024^2, 20 Euler steps: 0.47-0.62 s vs 0.83-1.04 s per step, text 0.18 vs 0.8-1.0 s, VAE 0.45 vs 4.1 s; 47.6 / 44.9 dB from diffusers f32 on the same noise and timesteps
- Whisper against whisper.cpp on Metal and the CPU (tiny to large-v3, LibriSpeech 496 s: 1.29-1.99x on Metal, 1.25-1.79x on the CPU, same word error rates within a word), the device sessions
- image generation against stable-diffusion.cpp and mflux, final table (FLUX.1 Q4_0 / Q8_0 with the device VAE, SD 1.5 / SD-Turbo whole-pass UNet)
- *(qwen-image, metal)* split-precision attention (queries / keys as hi + lo halves on the half matrix units, scores as exact as f32 operands; 2.7 -> 2.4-2.7 s per 1024^2 pass, 4.9 -> 4.4 s interleaved on a loaded GPU) and LoRA side paths side by side
- *(whisper metal)* greedy decoding chained on the device, lighter decoder steps, lazy encoder softmax
- *(sd, metal)* VAE encoders on the device plan (SD 512^2 0.44 -> 0.10 s, FLUX.1 1024^2 1.75 -> 0.3 s), unbarriered q/k/v projections (SD 1.5 guided step 98 -> 95 ms GPU), heads of 40 padded to 48
- *(kernels)* lib tests' decode_max_tokens / moe_batched are per thread, so parallel tests no longer move each other's 8..=15-token passes between the decode kernels and the prefill GEMM
- *(qwen)* the tiny Qwen3.5 checkpoint tests keep every pass off the 8..=15 token window (a 9-token turn ran the decode kernels or the prefill GEMM after the process-wide decode_max_tokens, which lookup / DSpark / TTS-batch / Janus tests raise and restore concurrently, so the cut-back and fresh passes could part: the mtp_checkpoint_cut_back_matches_fresh flake)
- *(whisper metal)* whole encoder and decoder passes on the device (gpu::whisper sessions)
- *(qwen-image, metal)* whole transformer passes on the GPU through FLUX.1's plan (Qwen-Image-2512 Q4_0 1024^2 CFG 4: 10.1 -> 5.4 s per step, stable-diffusion.cpp 12.4 s; Edit-2511 bf16 + Lightning 16.5 -> 10-11 s per pass)
- *(sd, metal)* whole UNet passes and VAE decodes on the GPU (SD 1.5 512^2: 0.60 -> 0.10-0.15 s per guided step, stable-diffusion.cpp 0.24-0.30; VAE 0.56 -> 0.10 s, sd.cpp 1.2 s; FLUX.1 VAE 1024^2 2.9 -> 0.57 s)
- *(metal)* lazy rescaling in flash_attn128_mma (the running max moves only past +8, the output rescale is skipped for key blocks where no row moved; FLUX.1 attention about -20%, same quality)
- Metal prefill round 8 (the routed experts: Qwen3.5 / 3.6 MoE take the prefill plan, 0.26x -> 1.16x llama.cpp at 512 tokens and 1.47x at 2048; gate / up pairs as one grouped GEMM; the grouped kernels' probes and a dozen designs measured and dropped)
- *(metal)* prefill plans take MoE layers whose experts add to a shared expert's output (Qwen3.5 / 3.6 MoE: 0.2x -> 1.16x llama.cpp at 512 tokens), and the routed experts' gate / up pairs run as one grouped GEMM with the activation in its stores
- *(flux, metal)* whole transformer passes on the GPU (FLUX.1 [schnell] Q4_0 1024^2: 3.5-4.2 -> 1.9 s per step; stable-diffusion.cpp 5.2 s, mflux -q 4 2.6 s)
- CPU prefill round 4, what was measured and not kept (half-precision SME, SME shares, attention tiles)
- CPU prefill round 4 (NEON prompt attention, 512-token CPU chunks) against llama.cpp
- Metal decode round 2 (tg128 against llama.cpp master of 2026-11-25: 1.04-1.26x on every row; RoPE folded into the attention, IQ4_XS matvecs, chained per-pass GPU breakdown; shape-dependent matvec splits measured in isolation and dropped for want of a gain in passes)
- *(metal decode)* RoPE folded into one-token attention (dec_attnr_*: each threadgroup ropes its query heads and its key head's new key and value with qk_rope_body's arithmetic and reads them from threadgroup memory, one per key head stores them; a dispatch and a barrier fewer per layer, bit-identical on Llama, Qwen3, Qwen3.8, Gemma 4 dense / MoE, Orpheus; OXINFER_DEC_ATTN_ROPE=0 keeps the QkRope op) and an IQ4_XS matvec of its own (MV_IQ4 / MVK_IQ4: the non-linear values from a threadgroup copy instead of constant-memory lookups, on the shape splits of the other K-quants; 17408 x 5120 471 -> 560 GB/s alone, Qwen3.8-27B Q4_K_P passes -3%). Chains time their passes (OXINFER_METAL_TRACE) and honour OXINFER_DEC_ONLY; examples/dec_ab alternates decode configurations in one process.
- Metal prefill round 7 (pooled KV buffers keep their residency, SwiGLU pairs as one GEMM; against llama.cpp master of 2026-11-25: 1.02-1.14x at 512 tokens, 1.08-1.21x at 2048 on the dense models; the grouped experts' probes and what was dropped)
- *(metal)* prefill: pooled device KV buffers stay in the residency set, and SwiGLU gate / up pairs run as one GEMM with the GLU in its stores
- *(cpu)* prompt attention on every core's NEON units, CPU prefill chunks of 512
- *(cpu decode)* a MoE's shared expert joins the experts' fused gate / up region
- *(cpu decode)* the MoE router over the pool and fewer regions per MoE layer
- prompt checkpoints and snapshots with a draft, measured on Inkling-2-Mini with its MTP head (turn 2: 5.2-5.8 s prefill -> 0.2 s); chat_turns prints the drafts accepted

## [0.0.21](https://github.com/KarpelesLab/oxinfer/compare/v0.0.20...v0.0.21) - 2026-11-24

### Added

- DeepSeek V4 / V4.1 reuse a conversation's prompt across turns: in-memory prompt checkpoints (the windows' raw keys and the compressors' pending rows; Engine::chat goes back to the previous prompt when the past reply lost its thinking; prompt_checkpoints, default 2) and session snapshots / prompt cache (the host session, rebuilt on the Metal decode path's device copies at the next pass); tiny random V4 / V4.1 checkpoints with a tokenizer for engine and server tests; examples/chat_turns measures turn-to-turn reuse
- *(web)* Add to opencode / Update / Remove from opencode on each chat model in the Models and Status views, shown when the server found opencode's configuration; docs for the endpoints and the entry written
- *(opencode)* add and remove the server's chat models in opencode's global configuration

### Fixed

- *(cli)* the binary builds for wasm32-unknown-unknown again: save_quantized is compiled out there, so --save-quantized reports it is unavailable
- *(opencode)* close the temporary file at the end of a block rather than with drop (clippy::drop_non_drop on wasm)
- *(opencode)* the temporary file's write in a function of its own (clippy::redundant_closure_call)
- *(hf)* fetching a GGUF repo (org/name:QUANT) brings its top-level mmproj*.gguf vision projector beside the model (BF16, else F16, else F32, else another; never Old_Support/ or .gguf_file), with a note, unless one is there already or mmproj is none or a file; /v1/models advertises capabilities and modalities of loaded chat models

### Other

- Inkling-2-Mini decoding on Metal, round 6 (read-ahead of small weights beside the latency kernels, routing in one SIMD-group; llama.cpp comparison; OXINFER_INKLING_PF)
- *(metal)* Inkling-2 decode: small weights read ahead into the system cache beside the latency kernels before them (ink_pf: the output projection, the message gates' down and forget / gain rows, the router; OXINFER_INKLING_PF mask), the experts' routing in one SIMD-group of each gate / up threadgroup (_rpair); tg64 chained UD-IQ3_XXS 116.5 -> 122.9 tok/s, mlx-community 4bit 121.7 -> 124.0, Q8_0 87.3 -> 88.7, greedy text unchanged
- DeepSeek V4 / V4.1 prompt checkpoints and snapshots, measured on V4.1-Flash (turn 2: 17.0 s prefill -> 0.70 s); chat_turns --save-tokens
- long contexts on Metal: half-precision device KV caches, Qwen3-8B / Gemma 4 E4B / 12B prefill at 8k / 32k and decoding at those depths against llama.cpp (f32 caches for comparison)
- *(metal)* long contexts: half-precision device KV caches (gpu_kv=f16 default; engine / server / C API key gpu_kv, --gpu-kv, OXINFER_GPU_KV, gpu::set_kv_half): decode, verification and prefill plans read and write half rows, prefill attention reads them at any length (it fell back to the f32 SIMD-group kernel past 6144 + chunk positions and converted every earlier row each chunk); KV copies in the queue's residency set (re-made resident by every command buffer at a cost growing with their size: Qwen3-8B 32k no-attention steps 59.9 -> 89.8 tok/s) and sized need + 1/8 instead of the next power of two; Gemma 4 E2B / E4B prompts run the KV-sharing layers on the last token only (TextLm::prefill_hidden, as llama.cpp's pruning; OXINFER_PF_PRUNE=0); half-cache decode attention takes up to 4 query heads of 256 / 512 per threadgroup; prefill attention on heads of 256 / 512 walks 128 keys at a time; dec_attn_bench; parity_bench depth= / text=

## [0.0.20](https://github.com/KarpelesLab/oxinfer/compare/v0.0.19...v0.0.20) - 2026-11-24

### Added

- *(web)* Status view: running and waiting requests with Cancel, loaded models with Unload / Stop and unload and Free cache, process, machine and GPU resources, prompt cache per directory and model with Clear, recent requests; refreshed every second while shown
- *(server)* status API: requests in flight with cancel, models with memory and device, process/machine/GPU, prompt caches, expert caches
- Inkling-2 reuses a conversation's prompt after a mismatch: in-memory prompt checkpoints (the convolutions' last inputs and the sliding windows, CPU and Metal) that Engine::chat goes back to, so a next turn whose past reply lost its thinking reuses the previous prompt (engine / C API / server key prompt_checkpoints, default 2, 0 off); Inkling-2 session snapshots and prompt cache (host and Metal buffers read in place, f32 / f16 / q8 caches); a tiny random Inkling-2-Mini for tests
- DeepSeek V4.1's cold-pass expert prediction depth as a setting: engine / C API / server key stream_predict (layers ahead, 0 off, at most 4, default 2), --stream-predict N, gpu::set_stream_predict; OXINFER_DS41_PREDICT still overrides
- the gpu_chain switch also turns off DeepSeek V4.1's chained greedy passes
- *(deepseek)* DeepSeek V4.1 single-token decode as one Metal command stream (opt-in, stream_gpu=on)

### Fixed

- *(dspark)* Instant::duration_since so the web clock builds
- LayerCache::stage / commit (used by the CUDA decode plans only) allowed unused where the CUDA backend is not built, so the all-features clippy passes on macOS again
- *(metal)* IQ1_S / IQ1_M multi-token matvecs give the one-token kernels' bits
- *(metal)* multi-token matvec variants deduplicated after sorting (a variant listed twice broke the library's compilation)

### Other

- DeepSeek V4.1 GPU decode tests skip on Metal devices without residency sets (CI's paravirtual GPU), where the plan declines and the model decodes on the CPU; ds41::supported names the check Plan::build makes
- the status page and its API (activity, requests and cancel, prompt-cache clear, caches/free, unload with cancel), the library and C functions
- Inkling-2 prompt checkpoints and snapshots (sessions.md, inkling.md)
- Inkling-2-Mini decoding on Metal, round 5 (stage profile against the bytes floor, the attention a head a threadgroup, mixes, down rows; kernels that wait for the one before instead of a barrier measured and dropped; KL, exactness, speculative decoding)
- *(metal)* Inkling-2 decode: the attention a query head a threadgroup with the relative bias in the keys' dot products, lighter mixes (SIMD-group sums, ink_mix5), the experts' down rows on 16 lanes, IQ2/IQ3 expert dots; tg64 chained mlx-community 4bit 112.9 -> 121.2 tok/s, UD-IQ3_XXS 107.8 -> 116.7, Q8_0 82.1 -> 87.0
- DeepSeek V4.1 GPU decode, round 3 (Q5_K multi-token variants, cold-pass expert prediction, the SSD's rate against the drive's, verification passes grouped by expert tried and dropped, dense stages near memory speed)
- DeepSeek V4.1 GPU decode: cold passes predict the next layers' experts (their routers on each layer's input) and read them with the misses, so the next run of layers does not miss them (128 cold tokens: 3260 -> 1991 misses, 15.0 -> 15.5 tok/s; OXINFER_DS41_PREDICT / _PREDICT_WAIT); Q5_K multi-token matvecs in sweeps of 4 on two rows for 9-16 tokens and long rows at 6-8 (11-token verification pass 148 -> 139 ms of GPU time)
- *(metal)* greedy decoding chained on the device for every model on the general decode plan (Llama, Qwen3, Qwen3.5 / 3.8, Qwen MoE, Gemma 3, Gemma 4 dense and MoE): DecodePlan::greedy runs one-token passes that start from the device's lookup of the token chosen by the pass before (dec_embed: the host's Table::row dequantization for GGUF F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q2_K/Q4_K/Q5_K/Q6_K, bf16, oxinfer int8/Q4 and MLX tables, Gemma's per-layer rows too) and end with the argmax of their logits (dec_amax_part / dec_amax_fin, the host's rule), the next pass queued before the host reads a token; a pass queued past a stop is undone (KV rows not appended, Gated DeltaNet states alternating between the host's copy and a second one); TextLm::decode_greedy for QwenModel and Model, so plain greedy replies and prompt lookup's plain rounds chain; gpu_chain off switch (engine / server / C API key, --gpu-chain, OXINFER_GPU_CHAIN, set_decode_chain; Inkling-2's chain too); tg128 Llama-3.2-1B Q4_K_M 473 -> 522, Q8_0 345 -> 365, Gemma 4 E2B 164.8 -> 172.7, E4B 92.7 -> 95.8, 26B-A4B 148.3 -> 154.9, Qwen3-8B Q4_K_M 104.2 -> 107.4, Q8_0 66.6 -> 67.9; tokens and logits unchanged
- DeepSeek V4.1 GPU decode, round 2 (greedy passes chained on the device, verification passes on the GPU with the one-token logits bit for bit, the experts' own kernels; before / after warm, with lookup on a code prompt and cold, per-stage GPU time, GPU time per verification pass size, correctness, what was kept and dropped)
- *(metal)* DeepSeek V4.1 GPU decode: greedy passes chained on the device, prompt-lookup verification passes of up to 16 tokens on the GPU with the one-token logits bit for bit; warm decode ~42 -> ~47 tok/s, a code prompt with lookup ~33 -> ~50
- *(metal)* DeepSeek V4.1's routed experts on kernels of their own (mvxd_<fmt>): IQ1_S / IQ1_M grids as halves, the sum's lanes over (slot, chunk), IQ2_XXS / IQ2_S dots; experts stage 6.0 -> 4.5 ms a token, warm decode ~42 -> ~46 tok/s
- Static (fullrust) release binary uses the GPU: dlsym 0.1 loads libcuda / libvulkan through the system's own ld.so (dldota), so the linux-x86_64-static build keeps the gpu feature; sincos / sincosf shims for that target (LLVM merges sin + cos into them, fullrust's compiler-builtins lacks them); /proc / sysfs reads (memory, physical cores) and the Linux CPU GEMM tuning also on fullrust, and --devices reports its OS as linux; a build without the gpu feature says so instead of "No GPU detected"
- speculative decoding, the rounds the policies left behind (the Markov head in one submission, the first rounds, the first draft rounds' average, chained plain rounds; before / after for Qwen3-8B DSpark exact / defaults, Inkling-2-Mini DSpark / lookup, Gemma 4 assistant, Qwen3.5 MTP, the CPU and its fixed lengths; correctness; what was dropped)
- *(spec)* the GQA draft's Markov head in one GPU submission (Backend::markov_greedy: per slot the bf16 markov_w1 row of the device's previous argmax, the w2 matvec adding into the slot's logits, the argmax; greedy drafts on the block plans), softmax_at on eight lanes; the draft's plans warmed once at load; the cost-aware policy starts with two plain rounds and averages its first 4 draft rounds evenly; DSpark plain rounds chained on the device where the target chains greedy passes (Inkling-2 on Metal: Target::decode_greedy_feats, the passes capturing the draft's features into two token slots), each token streamed (DsparkDecoder::step_emit); Qwen3-8B Q4_K_M DSpark exact code 121.3 -> 127.1 tok/s, chat 103.5 -> 110.6, prose 96.5 -> 100.1 (plain 101.5-102.2), Q8_0 code 121.1 -> 127.5, chat 104.4 -> 110.7, prose 78.4 -> 94.2 (plain 65.8); Inkling-2-Mini 4-bit DSpark prose 104.4 -> 108.5 (plain 111.3); greedy outputs unchanged
- CUDA prefill GEMMs: every thread of a block unpacks weights (four threads a row, eight values each, in the 512-thread 256-row kernel and the 64 x 64 one: Q4_K 4096 x 12288 231 -> 197 us, Q6_K 222 -> 215), and GEMMs over one input (q / k / v, gate / up) convert it to f16 once; logits unchanged
- speculative decoding policies retuned (verification cost table by backend and format, before / after for Qwen3-8B DSpark / lookup / defaults, Gemma 4 assistant, Qwen3.5 MTP, Inkling-2-Mini lookup / DSpark, best fixed lengths, the CPU, correctness, what was dropped)
- *(spec)* draft lengths from one cost model (spec_cost: verification cost by token count per backend, measured online, prior table for Metal exact / fast and the CPU); DSpark drafts on the fast kernels also with exact verification (fast_draft, --exact-draft), probes on a 2% loss budget, catch-up charged by share; MTP cost-aware by default (mtp_cost) with plain steps among the choices; Gemma 4 assistant: 0..N drafts by expected tokens per second, verification on the exact multi-token decode plan (its greedy output was not the plain output on Metal)
- CUDA prefill plans: from 256 rows on the stream-K fast GEMM takes 256 x 128 tiles (gemmhk2: 16 warps, one 512-thread block per SM, 60 KB of dynamic shared memory), so each unpacked weight value serves twice the rows, and Q6_K / Q4_K unpack with aligned funnel-shifted words / a one-load header; Qwen3-8B Q4_K_M prompts 10440 -> 12315 tok/s at 512 tokens and 10099 -> 12043 at 2048, Llama-3.2-1B Q4_K_M 49734 -> 56789 and 49713 -> 55369 (idle GPU), greedy tokens unchanged; OXINFER_CUDA_GEMM_256=0 keeps the 128-row tiles; ggml_bench times both stream-K tiles
- CUDA prefill plans: each layer's new keys and values go down on a stream of their own as soon as the op writing them has run and a host thread stages them into the host caches under the later layers' kernels (LayerCache::stage / commit: taken in only once the step succeeded), instead of ~7 ms after the kernels; logits byte-identical; Qwen3-8B Q4_K_M prompts 8885 -> 10440 tok/s at 512 tokens and 9011 -> 10099 at 2048, Llama-3.2-1B Q4_K_M 42667 -> 49734 and 43800 -> 49713 (idle GPU); OXINFER_CUDA_KV_ASYNC=0 gives the copy after the kernels back; the decode trace prints the host time between steps
- CPU decode round 9 (activations in super-blocks of 256 for Q4_K, Q5_K and Q2_K: llama.cpp's Q8_K with integer scales per 32; what was kept and dropped, per-core GB/s, decode against llama.cpp at 1-18 threads, KL and greedy agreement)
- *(cpu)* Q4_K, Q5_K and Q2_K decode kernels on activations in super-blocks of 256 (llama.cpp's Q8_K with integer scales per 32): one core Q4_K interleaved 39.5 -> 45.8 GB/s, all-Q4_K Llama 1B 50 -> 59.5 tok/s (llama.cpp 54.4)
- streaming: DeepSeek V4.1's experts addressed from the part cache on the GPU
- DeepSeek V4.1 decode on the GPU (design, measured warm / cold against the CPU path and llama.cpp, per-phase GPU time, correctness, kept and dropped); IQ2_XXS back on the dequantizer's loader
- *(deepseek)* V4.1 GPU decode: Sinkhorn on one SIMD-group, routing on one SIMD-group, layers in chunks while experts miss, experts wrapped during the prefill; on by default (stream_gpu=off for the CPU)
- CUDA decode plans of GGUF models run Q4_K, Q6_K and Q8_0 matvecs over int8 activations: x rounded once per matvec as the CPU's decode kernels round it (dq8_x: quantize_act's bytes and scales; a layer's q / k / v matvecs round their input once), then dp4a against the stored integers with a lane per block of 32 (mvq_K, mvqp_K for the gate / up pairs); the f32 matvec was bound by its arithmetic (12288 x 4096 Q4_K from L2 27.5 us, int8 7.8 with the rounding); decode Qwen3-8B Q4_K_M 113 -> 133 tok/s and Llama-3.2-1B Q4_K_M ~520 -> 703 against the f32 matvec in the same minutes on a GPU another process kept 60-70% busy; greedy text agrees with the CPU's at least as far; gpu_exact=1 or OXINFER_CUDA_MVQ=0 keep f32 activations; tests: dq8_x bytes against quantize_act, the kernels against the definition, int8 plans' multi-token steps the single-token ones' bits
- exact multi-token matvecs (verification bit for bit with one-token passes on every format; kernel times by format and token count, Inkling-2-Mini and Qwen3-8B verification and speculative decoding before / after, what was dropped)
- *(metal)* multi-token oxinfer Q4 dot in the previous kernels' shape (the affine sum selected after the plain one): 4096 x 12288 at 8 tokens 362 -> 335 us, 16 tokens 715 -> 672
- *(metal)* SiLU / GELU pairs take their own multi-token matvec variants (one row a threadgroup with half quants up to 8 tokens, sweeps of 4 beyond); decode_mvk_bench OXINFER_MVK_PAIR
- *(metal)* multi-token matvec pairs back to both matrices decoded at once; one row a threadgroup below 1024 rows
- *(metal)* multi-token matvec pairs decode the second matrix into the first's registers; 9-16 tokens of 4-bit rows in sweeps of 4
- *(metal)* multi-token matvec variants by format, row length, SIMD-groups and tokens; steps of 9-16 tokens in sweeps of 8
- *(metal)* multi-token matvec finish comments and the dead one-SIMD-group branch after its early return
- *(metal)* multi-token matvecs of one SIMD-group a row reduce without threadgroup memory; 4-bit rows as floats there
- *(metal)* exact multi-token matvecs bit for bit with one-token ones on every format, per token class, the K-quants decoded once
- round 7, the Q4_K kernel's order of work as kept
- *(cpu)* Q6_K and Q4_K interleaved decode kernels with fewer instructions (bit-identical); decode activations without allocations; docs: CPU decode round 7

## [0.0.19](https://github.com/KarpelesLab/oxinfer/compare/v0.0.18...v0.0.19) - 2026-11-23

### Other

- CUDA GGUF matvecs: Q4_K and Q6_K blocks dot through their own path (stored integers to floats by a byte permute into 2^23's mantissa, Q4_K's scale and min once per block, Q6_K's 2-byte aligned blocks as aligned funnel-shifted words, Q4_K's header in one load): Q4_K 875 -> 1036 GB/s on 12288 x 4096, Q6_K 1158 -> 1369; decode Qwen3-8B Q4_K_M 161 -> 169 tok/s, Llama-3.2-1B Q4_K_M 866 -> 917
- DeepSeek V4.1 decode round 2 (the expert kernels): what was kept and dropped, what bounds the experts (instructions per grid entry, not memory), the GPU expert split measured
- *(stream)* an on-demand request probes one page a chunk to find it cached, not three
- *(moe)* a short pass's expert activations in one parallel region, a task per expert and one for the shared expert
- *(deepseek)* the router reads its bf16 weights in place (half the bytes), bit for bit the f32 copy's dot products
- *(ggml)* one-token IQ1_S, IQ1_M and IQ2_XXS rows two at a time, bit for bit the one-row kernels
- CUDA prefill plans run the fast GEMM by stream-K where its 128 x 128 tiles do not fill the GPU evenly: two blocks per SM take equal shares of all tiles' 32-wide steps, the parts of tiles begun elsewhere go to a scratch tile per block that a second pass adds in the blocks' order (results the same from run to run); Qwen3-8B Q4_K_M prompts 7278 -> 8182 tok/s at 512 tokens and 6590 -> 7151 at 2048, Llama-3.2-1B Q4_K_M 35960 -> 43064 and 34802 -> 40273 (best of 5 on a shared GPU), greedy tokens unchanged; OXINFER_CUDA_STREAM_K=0/1 never / always; ggml_bench times the fast GEMM per shape (BENCH_SHAPES, BENCH_FAST_ONLY); docs: an int8 tensor-core GEMM measured and not kept
- *(cpu)* RMSNorm sums of squares in 16 running sums; docs: CPU decode round 7 (8 threads)
- DeepSeek V4.1 decode and prefill round against llama.cpp (where a step's time goes, what was kept and dropped); streaming's warm start, on-demand reads, GPU bursts at low clocks
- IQ1_S one-token rows without the delta in the weights, on-demand reads requested all at once, DeepSeek prefill router as one GEMM
- *(deepseek)* V4.1 decode router and hyper-connection mixes over the threads, output groups in one region; streamed models keep what an earlier run left in the page cache
- Inkling-2-Mini decoding on Metal, round 4: the message gates' norms in the kernels after them, the attention's key splits merged in the attention kernel, routing and grouping of verification passes in one kernel (release decode KL 5.845e-12 / 2.373e-11 / 7.588e-13, the quantized checkpoints' unchanged to four digits, greedy replies byte for byte): tg64 chained mlx-community 4bit 110.6 -> 112.9 tok/s, UD-IQ3_XXS 103.7 -> 105.9, Q8_0 80.6 -> 82.2; prompt lookup on chat 123.4 -> 126.5; what was dropped (multi-token dense matvecs of our own, the convolution in the multi-token output projection, routing inside the gate / up kernel, prefetching weights beside small kernels) and why; inkling2_bench --exact: MLX 4-bit verification passes differ from one-token passes in the last bits (the decode library's affine Q4 matvecs)
- Inkling-2 on Metal: the attention's message gates leave their norms to the projections on every format (ink_mvs_* now the decode library's one-token matvec for its rows and SIMD-groups, mv_acc and mv_finish's sums, scaled by the gate's norm): UD-IQ3_XXS (K-quant and IQ dense rows) and the release (bf16) too; profile UD-IQ3_XXS 10.12 -> 9.99 ms of stages; verification passes still give the one-token logits bit for bit on Q8_0, UD-IQ3_XXS and the release (inkling2_bench --exact); release decode KL 5.85e-12 / 2.37e-11 / 7.59e-13, the quantized checkpoints' as before to four digits
- Inkling-2 on Metal: passes of 2 to 16 tokens route and group their experts in one kernel (ink_route_group: ink_route's single SIMD-group routing, a SIMD-group a token, then ink_xgroup's grouping in the same threadgroup): one stage fewer a layer, the same logits bit for bit (inkling2_bench --exact unchanged); profile, 4-token passes, mlx-community 4bit: route 4.2 + group 5.6 -> 7.0 us a layer
- Inkling-2 on Metal: the attention's three message gates leave their norms to the projections after them (ink_gfg writes the weighted outputs and their sums of squares; passes of one token: ink_mvs_*, ink_mvc_*'s matvec scaled by the gate's norm; several: the decode library's matvecs, then ink_gsc scales by the same product), where every projection has the one-row-a-SIMD-group matvec (the 4-bit, Q8_0 and K-quant checkpoints; the release's bf16 projections keep the norm): one stage fewer on 24 layer applications; mlx-community 4bit tg64 --chain 8.97 -> 8.83 ms (best of 4 interleaved; the MLP gate and merge commit before it 9.05 -> 8.97), decode KL mlx-community 4bit 2.352e-3 / 5.530e-2 / 1.509e-2 as before; inkling2_bench --exact N: a verification pass against one-token passes
- Inkling-2 on Metal: the MLP's message gate leaves its norm to the router and the experts' gate / up kernels (ink_gfg writes the weighted output and its sums of squares per block, ink_mvr and _rpair / _gpair scale their sums by the norm: one stage fewer on the 24 gated layer applications), and a token's key splits merge in the attention kernel (the last split to finish, by a counter per token and key head, with ink_attn_merge's arithmetic: one stage fewer a layer past 64 keys); profile mlx-community 4bit 9.67 -> 9.47 ms of stages at tg32, 10.17 -> 9.98 at 300 tokens of context; release decode KL 6.28e-12 / 2.48e-11 / 7.88e-13 (before 5.72e-12 / 2.27e-11 / 7.91e-13), top-1 16/16, 96/96, 128/128
- Metal decode round (tg128 against llama.cpp, where a pass's time goes, what was kept and dropped); stale decode comparisons updated
- *(metal)* Q5_K decode matvecs merge the fifth bit into each value's byte
- *(metal)* Gemma 4 MoE layers add the experts' post norm in the residual step's kernel
- *(metal)* decode matvecs split rows of 2048 values and more over 4 SIMD-groups
- *(metal)* decode attention with fewer heads per threadgroup at short contexts, value rows loaded in groups; norms on 8 values per thread
- Inkling-2-Mini decoding on Metal, round 3: greedy passes chained on the device, the convolutions, queries / keys / values and routing folded into the kernels beside them (the same logits bit for bit, decode KL 5.716e-12 / 2.272e-11 / 7.911e-13 as before): tg64 mlx-community 4bit 98.7 -> 110.5 tok/s, UD-IQ3_XXS 93.6 -> 103.2, Q8_0 74.2 -> 80.8; speculative decoding again (prompt lookup on the chain: chat 113.4 -> 124.8 tok/s), what was dropped and why, what is left
- prompt lookup runs its rounds without a draft as greedy passes chained on the device (generate::Chain: go on, stop, or let the queued pass finish), committing and streaming each token as it comes (RoundDecoder::step_emit) until a draft is worth verifying; the queued pass's token then starts the verification round. mlx-community 4bit, 256 tokens greedy: chat with lookup 124.8 tok/s (1.30 tok/forward), plain 109.4, outputs identical to plain decoding (one run each, unlocked)
- Inkling-2 on Metal: passes of one token route in the experts' gate / up kernel (_rpair: ink_route's single SIMD-group routing in every SIMD-group, group y the y-th pick, one threadgroup writing the picks for _dconv): one stage fewer a layer, the same logits bit for bit; profile 52.8 + 4.5 -> 53.7 us a layer; mlx-community 4bit tg64 --chain 9.30 -> 9.02 ms a token (107.5 -> 110.9 tok/s, best of 4 interleaved)
- Inkling-2 on Metal: passes of up to 8 tokens make their queries, keys and values in the attention kernel (ink_attf: ink_q's and ink_kv's sums in the same order, the keys and values rounded as the cache holds them, the threadgroup whose split ends at its token writing that token's row and rings): one stage fewer a layer, the same logits bit for bit (tg digest unchanged); profile 11.8 + 6.1 -> 16.2 us a layer; mlx-community 4bit tg64 --chain 9.29 -> 9.18 ms, verify4 20.10 -> 19.85 ms (best of 4 interleaved)
- Inkling-2 on Metal: passes of one token run the experts' down projections and the convolution after them in one kernel (_dconv: a SIMD-group per slot, the slots summed in order in threadgroup memory, then the convolution per channel), and the attention's output projection and its convolution in one (ink_mvc_*: a row per SIMD-group, the decode library's one-token sums): two stages fewer a layer, the same logits bit for bit (tg digest unchanged); profile 33.8 + 6.6 -> 34.3 us (down + conv), 12.9 + 6.6 -> 14.7 us (output projection + conv); mlx-community 4bit tg64 --chain 9.66 -> 9.39 ms a token (103.5 -> 106.5 tok/s, best of 4 interleaved)
- Inkling-2 on Metal: greedy decoding chained on the device (Inkling2Model::decode_greedy, used by generate::decode for plain greedy sampling): each pass ends with the argmax of its capped logits into a token slot and the next one starts from that token's embedding row and norm on the device, so the next pass is queued while the current one runs and no logits come back; mlx-community 4bit tg64 10.15 -> 9.60 ms a token (98.5 -> 104.2 tok/s, inkling2_bench --chain, best of 4 interleaved); the same greedy text on the 9 replies (3 prompts x MLX 4bit, UD-IQ3_XXS, Q8_0), passes unchanged (decode KL as before)
- an int8 GGUF decode matvec on CUDA (x rounded per block of 32 as the CPU rounds it, dp4a, as llama.cpp's mmvq) measured and dropped: 142-154 tok/s on Qwen3-8B Q4_K_M and 618-662 on Llama-3.2-1B Q4_K_M against 169 / 768 for the f32 one
- *(cpu)* SMMLA prompt tiles from interleaved groups; docs: CPU decode round 6
- *(cpu)* interleave Q4_K and Q6_K too; prompt GEMMs read the interleaved groups
- *(cpu)* interleave Q8_0 and Q4_0 matrices four rows at a time for decode
- CUDA prefill plans pick the fast GEMM's tile per launch (128 x 128, 64 x 128 or 64 x 64, the largest that gives half the SMs a block) and run two 128 x 128 blocks per SM, so Qwen3-8B Q4_K_M prompts run at 7800 tok/s at 512 tokens (7588) and 7608 at 2048 (7119), Llama-3.2-1B Q4_K_M at 36839 (32718) and 36425 (33050), with bit-identical logits; the GGML kernel test runs every tile
- M3 Ultra: prefill attention with 16 or 32 keys per online-softmax step measured and dropped (heads of 128 at 512 tokens 0.488 -> 0.395 ms, at 2048 2.68 -> 2.64 / 2.82, heads of 64 slower), and the SIMD-group GEMM paragraph reflowed
- LayerCache::push_all is compiled only where the CUDA backend is (its one caller), so clippy -D warnings passes on macOS again (dead code there)
- M3 Ultra (Metal without matrix units, no SME): llama.cpp b5780 against oxinfer before / after this round on five GGUF models (Metal Llama-3.2-1B Q4_K_M pp512 / pp2048 1543 / 1858 -> 8524 / 9769 tok/s against 8419 / 7781, Qwen3-8B Q4_K_M 327 / 385 -> 1381 / 1440 against 1360 / 1296, Gemma 4 26B-A4B 229 / 274 -> 2425 / 2695; CPU 1.1-1.4x llama.cpp's best thread count), the headless machine's GPU held at 338 MHz unless the display is kept awake (caffeinate -d), the SIMD-group GEMM variants and the Accelerate CPU GEMM measured and dropped, and the gaps left (dispatch and barrier cost in small-model and MoE decoding, the Q4_K matvec)
- Metal without matrix units: the SIMD-group GEMMs' 32- and 16-token tiles put their 4 SIMD-groups along the outputs (16 outputs x 32 / 16 tokens each: 2 weight and 4 token fragment loads for 8 products, where 2 x 2 loaded 4 and 2 and waited on threadgroup memory; isolated kernels 25-44% faster, e.g. 1408x2816 Q4_0 11.6 -> 14.9 TFLOP/s), and each lane scales the two results it holds by their tokens' inverse scales instead of a product with a diagonal matrix; on an M3 Ultra, alternated twice with the previous build, pp64 / pp512 / pp2048: Llama-3.2-1B Q4_K_M 2905-2915 / 8476-8505 / 9742-9779 -> 4017-4048 / 8505-8524 / 9741-9769 tok/s, Qwen3-8B Q4_K_M 670-671 / 1364 / 1441 -> 851 / 1378-1381 / 1439-1440, Gemma 4 26B-A4B Q4_0 1016-1018 / 2306 / 2620-2628 -> 1077-1087 / 2421-2425 / 2692-2695, Llama-3.2-1B Q8_0 pp512 / pp2048 8652 / 9911 -> 8749 / 9973; the same products in the same order (first-step log-probabilities and 32 greedy tokens bit for bit the previous build's on Llama 1B and Qwen3-8B at 64 and 1500 tokens, Gemma 4 26B-A4B within KL 4.5e-6)
- CUDA prefill plans spend less host time per step: a step's keys and values go into the host caches in one parallel copy for every layer (11-19 ms -> 3.4 of a 512-token Qwen3-8B step), reserved for the prompt and the decode steps after it on transparent huge pages (the first decode step after the prompt 25 -> 6.6 ms), the device caches of every layer are one allocation (a later chunk's growth ~6 -> 0.5-1.2 ms), and the prompt's LM head runs on the GPU (matvec_rows over GGUF weights); Qwen3-8B Q4_K_M prompts 6165 -> 7588 tok/s at 512 tokens and 5432 -> 7119 at 2048, Llama-3.2-1B Q4_K_M 26871 -> 32718 and 21460 -> 33050

## [0.0.18](https://github.com/KarpelesLab/oxinfer/compare/v0.0.17...v0.0.18) - 2026-11-23

### Added

- *(platform)* --devices prints the prompt kernels chosen on aarch64 Linux

### Fixed

- *(hf)* allow shared_part_links unused off unix

### Other

- CUDA prefill plans attend on the tensor cores by default (dfattn_64 / dfattn_128: a block per 64 queries of a head over key tiles of 64 in shared memory as f16, f16 products with f32 sums, the softmax online in f32), so a 512-token Qwen3-8B Q4_K_M pass spends 1.5 ms in attention instead of 18.1 and its prompts run at 6165 tok/s at 512 tokens (5249) and 5432 at 2048 (4122), Llama-3.2-1B Q4_K_M at 26871 (21645) and 21460 (16829), with the same greedy tokens; within ~1e-4 of the f64 definition, gpu_exact=1 keeps the decode kernel
- Inkling-2-Mini decoding on Metal, round 2: the small kernels of the latency chain (an attention kernel with its lanes across a head's channels, the convolution apart from the MLP's mix, mixes, routing and norms with their loads together and few registers): mlx-community 4bit 85.5 -> 98.5 tok/s, UD-IQ3_XXS 82.1 -> 94.3, Q8_0 66.7 -> 73.6, decode KL against the f32 reference unchanged within the noise; how it was measured (the profile at speed, why skipping stages misleads), what was dropped, speculative decoding again, what is left
- Inkling-2 on Metal: ink_attv merges a token of one key split itself whatever the other tokens of the pass (the merge kernel leaves those out), rather than only when every token of the pass has one split: a token's results no longer depend on the pass's other tokens through that choice (decode KL unchanged: 5.7e-12 / 2.3e-11 / 7.9e-13; 10.18 -> 10.22 ms a token, within the noise)
- Inkling-2 on Metal: ink_attv takes 2 keys a SIMD-group at a time rather than 4 (fewer registers): attention 13.0 -> 11.8 us a layer at the ranges of tg64, 30 -> 28 us at 2000 tokens of context and 47 -> 44 at 8000 (1 key: 10.7, 32, 48); tg64 10.30 -> 10.24 ms a token, decode KL 2.4e-11 -> 2.3e-11. Splits of at most 128 or 64 keys at long contexts measured slower (8000 tokens: 11.9 -> 12.1 / 12.3 ms a token)
- Inkling-2 on Metal: a pass whose tokens all have one key split gets the attention's merge (sinks, gates) from ink_attv itself, one stage fewer a layer (10.47 -> 10.40 ms a token on mlx-community 4bit at the short ranges of tg64; decode KL 2.7e-11 -> 2.4e-11)
- Inkling-2 on Metal: the MLP's input convolution over the GPU then the mix (ink_conv, 9 threadgroups, rather than ink_conv_mix's one: 18 -> 6.5 + 8.2 us a layer), the mixes of up to 8 block states with their channels' values kept in registers (ink_mix8: 11.5 -> 8.8 us), the routing in one SIMD-group (6.8 -> 4.8 us) and the norms' loads issued together (7.4 -> 6.3 us); mlx-community 4bit 11.19 -> 10.55 ms a token (best of 5 interleaved), decode KL against the f32 reference 2.1e-11 -> 2.7e-11 (620-token prompt, 96 steps; 3.5e-12 -> 4.3e-12 and 6.7e-13 -> 9.1e-13 on the others)
- Inkling-2 on Metal: decoding attention with the lanes across a head's channels (ink_attv: a key is one load per lane and a SIMD-group sum, the key and value loads of 4 keys issued together; 21 -> 12 us a layer), splits of a fifth of the range (64 to 256 keys) with keys interleaved over the SIMD-groups, and the router's logits a threadgroup per expert (ink_mvr: 7.9 -> 4.8 us); mlx-community 4bit 11.71 -> 11.05 ms a token (best of 5 interleaved), decode KL against the f32 reference 2.1e-11 -> 2.1e-11. The profile (OXINFER_INKLING_PROFILE) commits its stages back to back, so the GPU stays at speed, and OXINFER_INKLING_SKIP takes finer kinds
- CUDA prefill plans of GGUF models take a fast GEMM by default (gemmh_K: f16 activation rows and f16 weight values, Q4_K and Q6_K unpacked in half arithmetic, f32 sums over the whole input, 128 x 128 tiles, cp.async and L1 prefetch of the next step), so on an RTX PRO 6000 Qwen3-8B Q4_K_M prompts run at 5249 tok/s at 512 tokens (3301) and 4122 at 2048 (2776), Llama-3.2-1B Q4_K_M 21645 (16027); the first step is within 0.006-0.02 in log-probability of the CPU's f32 prefill (the CPU's default int8 GEMM 0.06-0.09) with the exact GEMM's greedy tokens, and gpu_exact=1 keeps the split-half GEMM
- *(inkling)* Inkling-2 Mini on a Threadripper 9970X and an RTX 5080
- *(inkling)* Q2_0 weights on the CUDA engine
- *(kernels)* AVX2 unpacker for NVFP4 blocks
- *(kernels)* int8 VNNI GEMM for mixture-of-experts prompts on x86-64
- *(inkling)* reuse a prompt chunk's temporaries on the CPU
- GPUs without matrix units (M1-M4) get the half-row GEMMs of the prefill plans, the routed experts and the op-by-op path as the same kernels on 8x8 SIMD-group matrices (half operands, f32 sums: the matrix units' rounding), so whole prompt passes run on the GPU there instead of op by op; on an M3 Ultra, interleaved with llama.cpp b5780 (Homebrew): Llama-3.2-1B Q4_K_M pp512 1543 -> 8072 tok/s and pp2048 1858 -> 9666 (llama.cpp 8419 / 7781), Q8_0 1560 -> 8176 and 1857 -> 9330 (8844 / 8151), Qwen3-8B Q4_K_M 327 -> 1339 and 385 -> 1427 (1360 / 1296), Qwen3.5-9B Q4_K_M 490 -> 1320 and 619 -> 1426; the first step's top-20 log-probabilities within 3e-3 to 1e-2 of the f32 GEMMs' and the same 64 greedy tokens (Llama Q4_K_M at 512 and 1500 tokens, Qwen3-8B and Qwen3.5-9B at 1500)
- CUDA on discrete cards: the GGUF decode matvec takes a row per warp with whole blocks of 32 per lane in 128-thread blocks, and a gate / up pair of one format runs as one kernel with the activation (mvp_K), so on an RTX PRO 6000 Llama-3.2-1B Q4_K_M decodes at 768 tok/s (666) and Qwen3-8B Q4_K_M at 169 (161), the same greedy text as the CPU and the same top token at every step (mean KL 3.8e-4 / 8.8e-5); OXINFER_CUDA_MV_THREADS overrides the block size, and the GGML kernel test checks the pair against its definition in every format
- CPU decode round 5 (Llama-3.2-1B Q8_0 traced per region task: 85-92% busy inside regions, 0.3 ms between them, 1.31 GB a token at 240-257 GB/s; 98 to 82 regions a token with the gated MLP in one region, pool flags on their own lines, decode steps on all but two threads; 157-161 to 161-175 tok/s against llama.cpp's 168-185 under load and level in quiet windows, Q4_K_M 230 to 246-251, Qwen3-8B, Gemma 4 12B and 26B-A4B 1.5-7% faster, greedy outputs unchanged; tail splitting, capped blocks, a thread-count tuner and a fused argmax measured and dropped)
- Thread pool: workers announce themselves in a region on a flag of their own cache line instead of one shared counter (17 read-modify-writes on one line per region), the region's claim counter and the waiting workers' generation on lines of their own; pool::regions() counts parallel regions; plain decoding loops run their steps on all but two threads from 12 threads on (pool::decode_scope, OXINFER_DECODE_THREADS), the others parking: Llama 3.2 1B Q8_0 on the shared 18-core M5 Max 2% faster on average over six interleaved comparisons; examples/decode_ab.rs times decode steps under several settings in one process
- CPU decode: a gated MLP's gate and up projections, activation and quantization for the down projection in one parallel region (matmul_quant_glu: each task takes the same rows of both matrices, applies SiLU / GELU to them and quantizes its blocks of 32), instead of a region for the projections, one for the activation and the 8192-wide quantization on the calling thread; Llama / Qwen / Orpheus (qwen.rs) and Gemma's dense MLP, bit-identical (kernels::tests::glu_matches_separate_steps_bitwise; OXINFER_DECODE_GLU=0 for the old steps); Llama 3.2 1B: 98 to 82 regions a token; attention no longer zero-fills an output-gate buffer the model has none of
- DGX Spark CPU, measured against master and llama.cpp
- *(aarch64)* cache-block the f32 prefill GEMM by columns on Linux
- *(aarch64)* prompt attention as a blocked per-head NEON loop on Linux
- *(aarch64)* int8 prefill GEMM on SMMLA, cache-blocked by columns, on Linux
- CUDA speed and memory on a DGX Spark (GB10)
- *(minimax-h3)* read block pages before uploads on unified devices
- *(cuda)* take blocks of 32 per lane in the GGUF matvec on unified devices
- *(cuda)* write output pages before downloads on unified devices
- *(cuda)* map checkpoints on unified-memory devices
- Metal prefill round 6 (ops scheduled by dependence, MoE routing in parallel, Gemma 4's MoE layer tail in one kernel): llama.cpp / before / after at 512 and 2048 tokens on seven models, the per-change timings, what was measured and dropped, and the agreement with the previous build and the CPU
- Metal prefill: fused AddNorms make the plain norms of the new residual too
- Metal prefill: Gemma 4's MoE layer tail in one pass (pf_moe_tail)
- Metal prefill: ops scheduled by dependence, MoE routing in parallel
- CPU decode round 4 (Llama-3.2-1B Q8_0 profiled per parallel region: ~450 us a token of serial work between regions, 77 us of it an argmax; per-head attention, NEON activation sums and argmax kept, bit-identical: 156-162 to 159-170 tok/s against llama.cpp's 168-183, Q4_K_M 224 to 231, Qwen3-8B and Gemma 4 12B Q8_0 unchanged; prefetch, leaner and interleaved kernels, guided blocks, read-ahead, longer spins and in-region quantization measured and dropped) and MXFP8 byte scales on Metal (Inkling-2-Mini: same speed and output, 375 MB less footprint)
- CPU decode: few-token attention takes a task per head up to 1024 keys (one parallel region instead of the shared-row kernel's three: 1.4-1.8x faster at 64-1024 keys, same bits), the activation sums of a block are summed four blocks per NEON vector in the same order (bit-identical), argmax over the logits runs on NEON (~70 us to a few per token over a 128k vocabulary) and the logits are zeroed across the pool; Llama-3.2-1B Q8_0 greedy outputs, and Q4_K_M, Qwen3-8B Q8_0 and Gemma 4 12B Q8_0 ones, unchanged
- MXFP8 expert kernels that read the E8M0 scale bytes in place (mxf8b: 2^(e - 127) decoded from the bits, as on the CPU), so the bytes stay mapped from the file with Metal active too instead of a 4x f32 expansion; the f32 expansion remains under CUDA and Vulkan and with OXINFER_MXFP8_SCALES=f32. A test runs the decode and prefill expert kernels both ways and finds the outputs bit-identical
- the DGX Spark as a measured platform (aarch64 Linux, GB10 through CUDA and Vulkan): the test suite, Qwen3.5-0.8B bf16 within 1.1e-4 of transformers float32 with the same 64 greedy tokens on six prompts, CUDA and Vulkan bit-identical to the CPU's f32 GEMMs, Qwen3.5-9B q4, Llama-3.2-1B Q4_K_M, an image prompt and SD-Turbo (79.8 dB) on CUDA against the CPU, and what was not run
- Vulkan instances and devices are created and destroyed one at a time in a process: with NVIDIA's 580.173 driver on a DGX Spark, threads doing so at once could leave a driver thread spinning in its exit handler with vkDestroyDevice and every later loader call waiting behind it (the test suite, whose Vulkan tests each open their own devices, hung in 2 of 9 runs and in none of 10 since)
- On a CUDA device that shares the system's memory, what a load may still take is the system's available memory less its reserve, --models counts the device's copy of the weights beside the host's (models up to 60 GB decode on a 131 GB DGX Spark), the unload test prints the free memory instead of asserting on a figure every process moves, and cuda::tests::bit_identity_report says how many prefill GEMM outputs differ from the CPU kernels (none on the Spark's GB10)
- The Inkling-2 and MiniMax-H3 CUDA engines wait for a host-to-device copy before they go on: cuMemcpyHtoD may return with a copy of 64 KB or less still queued on the default stream, which their non-blocking kernel stream does not wait for, so a kernel launched at once could read the old contents or lose its output to the late copy (seen on a DGX Spark as matvecs_and_gemms_match_definition failing 2 times in 14 beside the other CUDA tests, none in 27 since)
- CUDA devices that share the system's memory (CU_DEVICE_ATTRIBUTE_INTEGRATED: the DGX Spark's GB10, Jetson) are listed as unified, and their free memory is the system's available memory where the driver only reports its free pages (cuMemGetInfo on the Spark equals MemFree, without the page cache)
- Metal prefill round 5 (matrix-unit attention, norms and GLUs writing the GEMMs' half rows): llama.cpp / before / after at 512 and 2048 tokens on seven models, what was measured and dropped, and the agreement with the previous build and the CPU
- Metal prefill: f32 scores on the matrix units for unscaled attention (Gemma)
- Metal prefill: Gemma's AddNorms make the next GEMMs' half rows too
- Metal prefill: fused norms and GLUs skip their f32 rows when nothing reads them
- Metal prefill: the SwiGLU / GeGLU and the RMSNorms before GEMMs make the GEMMs' half rows
- Metal prefill: attention on the matrix units (pfm_*), as llama.cpp's flash_attn_ext_tensor
- Inkling-2-Mini decoding on Metal measured against the 125 tok/s figure: what was kept (0.5-1%), what was built and dropped (an event-signalled prelaunch of the next pass, 0.1 ms; fusing the merge, routing, convolution and gate norms into their neighbours, 759 -> 519 dispatches at the same speed; a short-range attention 20-30% faster that parts the greedy text from the previous build's; the dense matvecs' decoding, load-bound), speculative decoding on code and chat (at most +13%), and what is left
- Inkling-2 on Metal: a decoding pass's first command buffer holds 2 steps instead of 8, so the GPU starts about 70 us sooner (mlx-community 4bit, best of 4 interleaved: 11.93 -> 11.87 ms a token), and the attention's relative bias puts its threads on the distances a key range has rather than on 3 x 1024 slots (the same logits bit for bit); inkling2_bench prints the greedy tokens and a digest of the logits with INKLING2_BENCH_SUM
- DeepSeek V4.1 at 1M tokens: the partial run (546,816 of 1,004,522 tokens in 3.4 h, stopped by hand, no recall result), rates and memory on the way
- the scan admission only for passes of 16 parts or more; metal_ds4 test on a backend of its own; docs/performance.md: streamed V4.1 prefill
- DeepSeek V4.1 on the real weights: Metal prefill attention, tiled candidate-aware indexer, 2048-token streamed chunks, scan-resistant expert cache
- org/repo:QUANT fetches a split model's shared unnamed part (ISTA-DASLab's V4.1 engram file) and links it as the part; deepseek4_check --greedy / --ppl on real checkpoints

## [0.0.17](https://github.com/KarpelesLab/oxinfer/compare/v0.0.16...v0.0.17) - 2026-11-22

### Other

- GGUF on CUDA measured again on the tree with the x86-64 int8 prompt GEMM and the unloading of device weights (Qwen3.8-27B UD-Q3_K_XL 537 tok/s at 512 prompt tokens and 31.1 decoding against 199 / 5.1 on the CPU, Llama-3.2-1B Q4_K_M 8485 / 498 against 2405 / 74), the agreement against the CPU's f32 and int8 prompt GEMMs, and who owns the device memory
- a test loads GGUF weights with their decode and prefill plans, runs them, drops them and loads again, and the device's free memory returns (164 MB held, within 48 MB after each unload); on the real files three load / run / drop rounds leave Llama-3.2-1B Q4_K_M at 14142 MB free each time and Qwen3.8-27B UD-Q3_K_XL within 2 MB per round
- GGUF on CUDA with what was measured on an RTX 5080 against the CPU path and llama.cpp (Qwen3.8-27B UD-Q3_K_XL 539 tok/s at 512 prompt tokens and 31.2 decoding, against 82.6 / 5.3 on the CPU and 2488 / 58.1 in llama.cpp; Llama-3.2-1B Q4_K_M 8899 / 512 against 43978 / 755), the formats covered, the agreement with the CPU and where the remaining time goes
- The CUDA GEMMs over GGUF weights decline activations their f16 halves cannot hold (32768 or more in magnitude, or not finite): a prefill step is dropped on a flag a kernel sets on the device and the op-by-op GEMM checks its input on the host, so the CPU path runs them, at 1% of Llama-3.2-1B's prompt speed (8994 tok/s at 512 tokens against 9111)
- CUDA prefill plans bring a step's new keys and values down through pinned memory, so Llama-3.2-1B Q4_K_M takes 512 tokens at 9173 tok/s (7310) and 2048 at 7743 (6538) on an RTX 5080
- CUDA prefills GGUF models on whole-pass plans: the matmuls as tensor-core GEMMs over the stored blocks and norms, RoPE, attention, the Gated DeltaNet conv and delta rule and the activations over all the step's tokens on the device, so Qwen3.8-27B UD-Q3_K_XL takes 512 tokens at 539 tok/s (162 op by op, 74 on the CPU) and Llama-3.2-1B Q4_K_M at 7310 (1518), the prompt's logits within KL 2e-7 of the CPU's on the 27B
- GGUF weights run on CUDA: decode steps read the stored blocks with a matvec per ggml format (every block format but the ternary and 1-bit ones) and prompts take a tensor-core GEMM over them, so Qwen3.8-27B UD-Q3_K_XL on an RTX 5080 decodes at 31 tok/s (4.3 on the CPU before) and prefills 512 tokens at 162 tok/s (74), Llama-3.2-1B Q4_K_M at 515 and 1518, with a mean KL of 1.5e-4 to 2.2e-4 per decode step against the CPU
- Token hook: code that sees each committed token of a reply and may force tokens the model reads next
- the x86-64 CPU prefill section is measured again on the tree merged with CPU round 3, against master 2894417 and llama.cpp 8d60873 (Qwen3.8-27B UD-Q3_K_XL pp512 76-77 -> 195-201 tok/s, llama.cpp 173-175; Llama-3.2-1B Q4_K_M pp2048 584-591 -> 2052-2055, llama.cpp 2407-2411); this replaces the figures in the earlier commit messages of this series, which compared against master 43448bd (before round 3's GEMM attention) and whose "13 GB of zeros" was an estimate (measured: 393 ms of a 4.5 s pass)
- a Qwen-family prompt's attention keeps the per-head loop (AVX2 / AVX-512 kernels, the bits of one-token attention) instead of the score and value GEMMs, which are slower on this architecture (same build, interleaved: Llama-3.2-1B Q4_K_M on 2538 tokens 712 / 699 / 713 -> 1887 / 1879 / 1880 tok/s, Qwen3.8-27B GGUF on 748 tokens 182 / 184 / 185 -> 199 / 201 / 197, Qwen3.5-9B q4 on 2602 tokens 513 / 506 -> 604 / 593)
- x86-64 CPU prefill after the int8 GEMM and the attention, DeltaNet, element-wise and temporaries work, measured against master and llama.cpp e300919 on a Threadripper 9970X (Qwen3.8-27B UD-Q3_K_XL pp512 76-83 -> 190-201 tok/s, llama.cpp 157-188), with what the int8 rounding changes and what was measured and not kept
- a prompt's attention keeps the output sums of the heads that share a value row in registers while the keys pass (no store per key) and takes its softmax exponentials at the vector width, so long prompts of small models run 2.4x faster on the CPU (Llama-3.2-1B Q4_K_M, 2538 tokens: 745 / 751 / 759 -> 1780 / 1798 / 1811 tok/s interleaved; attention 1.0 -> 0.2 ms per token) with byte-identical logits
- The x86-64 int8 prefill GEMM is tested through the matmul driver (several pool jobs, two token chunks, Q8, Q4 and six GGUF kinds against the decode kernels within 2e-5), and qwen_greedy_dump takes --chunk N to run a prompt on the decode kernels
- A prompt's layers of the Qwen family reuse the previous layer's large temporaries instead of taking and zero-filling new ones (13 GB of zeros over a 748-token prompt of the 27B), so prompts run 8% faster on the CPU (Qwen3.8-27B GGUF: 170 / 168 -> 182 / 183 tok/s interleaved, llama.cpp 162) with byte-identical logits
- a prompt's element-wise passes (SiLU of the feed-forward, the DeltaNet convolution and its gated norm, the attention output gate, now also across the thread pool) are compiled for AVX2 / AVX-512 and round in line, so they take a third less time and prompts run 1-5% faster (Qwen3.8-27B GGUF, 748 tokens: 169 / 159 -> 170 / 168 tok/s interleaved) with byte-identical logits
- The Gated DeltaNet rule reads and writes each state once per prompt token instead of twice (a token's update and the next token's decay in one pass) and runs with AVX2 / AVX-512 on x86-64, so the attention and DeltaNet part of a prompt takes 19% less time (Qwen3.8-27B GGUF, 748 tokens: 4.1 -> 3.3 ms per layer call) with byte-identical logits
- a prompt's attention scores eight keys at a time per head and adds its value rows with AVX2 / AVX-512, so the attention and DeltaNet part of a prompt takes 16% less time (Qwen3.8-27B GGUF, 748 tokens: 4.9 -> 4.1 ms per layer call, 1.3 -> 1.0 ms per token) with byte-identical logits
- with AVX-512 VNNI a language model's prompt runs on an int8 prefill GEMM (prefill_gemm=fast, the default there as on aarch64; exact opts out), 64 products per vpdpbusd on cache-blocked columns, so prompts run 2.1x faster on the CPU (Qwen3.8-27B UD-Q3_K_XL pp512 76 -> 159 tok/s, llama.cpp 162) with the decode kernels' activation rounding (KL 3e-3 after 748 tokens, 17/17 greedy tokens the same)
- MiniMax-H3 on CUDA takes 39 s for the 448x256, 124-frame clip (54 s before) and 525 s for the 1344x768 one, whose 124 frames have none of the coloured blobs the same prompt and seed give at 448x256, where the CUDA clip shows the CPU clip's scene and blobs.
- MiniMax-H3 on CUDA: a projection's outputs go in groups whose weights stay in the cache while the rows pass, the attention kernel reads its keys and values one phase ahead, and kept blocks are copied to the device as each first runs, so a 448x256 forward takes 6.1 s instead of 7.4 s (the first one 7.6 s instead of 11.5 s) and a 1344x768 one 114.5 s instead of 137 s, with the same bits
- MiniMax-H3 on CUDA: the attention runs as one kernel per block that keeps no score matrix (64 queries x 64 keys per step, running softmax, same split operands), so a 1344x768, 124-frame forward takes 137 s instead of 309 s (attention 5.05 -> 1.71 s per block) and a 448x256 one 7.4 s instead of 8.6 s, within 2.1e-5 of the earlier CUDA forward and 3.8e-5 of torch's
- models on request (a repo id a request names is fetched, loaded and run), idle unload after 30 min, unloads for RAM / GPU memory
- the latest releases of every crate (core 0.1.43, pipeline 0.1.15, image 0.0.7, h265 0.0.18, av1 0.1.24, ...); the av test now expects oxideav-image to convert every format
- Metal prefill round 4 (per-op accounting against llama.cpp, methodology, what was measured and dropped)
- Metal prefill: pooled device KV copies across sessions, host KV copies overlapped to the end; pass profiling and A/B tools
- kernels test: bf16 matmul bits equal the row-block kernel's only off the SME GEMM
- CPU round 3 (int8 MoE experts, Qwen prompt attention as GEMMs, MXFP8 scales in place, decode findings)
- keep the E8M0 scale bytes as stored on the CPU
- CPU prefill: MoE experts on the int8 GEMM, Qwen/Llama prompt attention as GEMMs
- the 2.5% image-feature gap on Qwen3.8-27B-Heretic is the bf16 reference's own rounding: oxinfer's tower is within 1.2e-5 of transformers float32 on Qwen3.8-27B's tower (four images, 224x320 to 1024x1024) while transformers bf16 is 2.2-4.6% from its float32 run, and examples/qwen_tower_dump.rs with tools/ref_vl.py --tower measure a tower without its language model.
- Qwen-family prompts zero their per-layer temporaries across the thread pool, so prefill is 25-31% faster on CUDA (Qwen3.5-9B q4 pp512 313 -> 394 tok/s) and 6-12% on the CPU (Qwen3.8-27B GGUF 68 -> 75), with the same results
- The thread pool takes one thread per physical core by default where the logical CPUs are SMT siblings (Linux), which decodes 4-19% faster on a 32-core / 64-thread CPU (Qwen3.8-27B GGUF 4.3 -> 4.9 tok/s) with prompts within 5%
- with AVX-512 the CPU prefill GEMM takes 16 rows x 16 tokens per step and is cache-blocked by columns, so prompts run 1.5-1.75x faster on the CPU (Qwen3.8-27B UD-Q3_K_XL pp512 41 -> 70 tok/s, Qwen3.5-9B q4 132 -> 201) with the same bits
- the grid-table i-quants (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) unpack with AVX2, so GGUF files made of them decode 1.5x faster on the CPU (Qwen3.8-27B UD-Q3_K_XL: 2.7 -> 4.2 tok/s) with the same bits
- darrellbest/Qwen3.8-27B-Heretic and its GGUF, NVFP4 and FP8 packagings are listed with what was measured against transformers bf16 and what was not run.
- compressed-tensors float-quantized FP8 weights (E4M3 with a factor per output row in weight_scale) load as stored instead of being refused for a missing weight_scale_inv.

## [0.0.16](https://github.com/KarpelesLab/oxinfer/compare/v0.0.15...v0.0.16) - 2026-11-22

### Other

- Inkling-2 Mini on iOS / iPadOS (device fit, options, entitlements, Simulator results); ios/README: steps for a real device
- Inkling-2 on iOS: decide streaming on the app's memory budget, keep the GPU engine within it, memory_limit_gb
- Inkling-2 Metal: expert lanes in row groups, NVFP4 file bytes given back after repacking, LoRA A x in the matvec's stage
- MiniMax-H3 on CUDA as measured: the stage split of a forward on both devices, memory, agreement with the CPU path and torch, and one 1344x768 forward in 302.5 s
- MiniMax-H3 on CUDA: the video VAE's 36 decoder blocks run on the GPU too, 124 frames of 448x256 in 6.4 to 8.1 s against 160 to 187 s on the CPU with frames within 3.8e-5, and the 4-step clip takes 54 s end to end against 943 s
- MiniMax-H3 on CUDA: the FP8 transformer's 50 blocks run on the GPU with the blocks that do not fit streamed through two slots, one forward of a 448x256 124-frame clip (4682 rows) in 8.6 s against 194 to 457 s on the CPU, within 4.1e-5 to 1.3e-4 of torch per forward
- Metal prefill round 3 (Q6_K / Q5_K word reads, device MoE routing, device first-logits head; what was measured and dropped)
- the prompt's last-row LM head on the GPU's matvec kernels
- Metal prefill: Q6_K / Q5_K blocks read as words; MoE layers routed on the device
- oxinfer serve and oxinfer web are one server (GUI, management API, /v1, /v1/messages; web opens the browser), default port 8080; GUI: downloaded models above the catalog, a Downloaded filter; catalog: OpenUncensored/Inkling-2-Mini-Uncensored
- Inkling-2 CUDA: prefill GEMMs on the weights' exact values (pp512 2900 -> 3560 tok/s), no ring upload for fresh sessions; docs: the CUDA engine, verification, speed against llama.cpp
- default-run = oxinfer, so `cargo run -- web` works beside the membench binary
- Inkling-2 drafter: checked against llama.cpp, the head product off the decode path, cost-aware draft length
- README, docs/cli.md: the install commands without trailing comments (they scrolled out of view)

## [0.0.15](https://github.com/KarpelesLab/oxinfer/compare/v0.0.14...v0.0.15) - 2026-11-22

### Other

- Merge remote-tracking branch 'origin/master'
- Merge inkling-cuda-rollback: CUDA rollback from the Metal side, joined with the CUDA engine's
- where a decode step's time goes now, what moved it and what did not (serial encoder, staging, fusions); Not done
- Inkling-2 CUDA: sessions go back, exact passes of up to 16 tokens, captured streams for drafts
- Inkling-2 Metal: the one-threadgroup kernels without latency chains; the message gates in fewer, wider kernels
- Inkling-2 on CUDA: sessions go back (prompt lookup on CUDA), convolution histories as rings
- Inkling-2 Metal: the one-threadgroup kernels without latency chains; the message gates in fewer, wider kernels
- torch_rng test: bit for bit on macOS, within 2 ulps elsewhere
- Inkling-2 CUDA: tiled prefill attention, gate projections per token, NaN-proof routing, sessions that outgrow the device go back to the host
- Inkling-2 Metal: the routed experts' gate / up LoRA updates on the GPU
- Inkling-2 Metal: a stage profiler, NVFP4 without table lookups, one expert output per SIMD-group
- Inkling-2 Metal: the LoRA factors through master's LoraDelta::links / factors and Lin::lora_delta
- Inkling-2-Mini's drafter on Metal: a whole draft pass in one submission
- Inkling-2 on Metal: whole decode and prefill passes on the GPU, rollback, speculative decoding, LoRA
- H.264 with CABAC, one encoder per second in parallel; WebM with its Duration and playable in Chrome; AAC from MP4 decodes
- CPU timings with the DMD2 and FameGrid LoRAs on a quieter machine
- speed after whole-pass Metal plans (before / after, CPU with LoRAs), verification rows, Base / SFT
- split float32 layers as one float32 convolution on Metal (conv_f32); moss_check single-branch reps
- whole transformer passes on Metal, ConvRot quants, single-file VAEs, Base / SFT, PyTorch noise
- LoRA merges into the GGUF block types, the ggml quantizers against llama.cpp
- ggml block quantizers; LoRA merges keep GGUF weights in their own type
- GPU side paths in the Metal / CUDA decode and prefill plans (Qwen, Gemma, per-expert MoE), MTP-layer adapters
- Inkling-2 CUDA: prefill GEMMs within ~5e-8 of f32, parallel convolutions, gates as GEMMs
- DevSession::as_any is used by the CUDA path only (no dead-code error elsewhere)
- Inkling-2 on CUDA: whole decode steps and whole prefill passes on the GPU
- Video as MP4 (H.264 + AAC) through oxideav by default; WebM (VP9 + Opus) and AVI on request
- Web GUI: MOSS-Image presets on the Image page and in the catalog; plan and download take a preset id
- ZONOS3 / Drama 3 listed as speech models before they load; a steadier video cancel test
- the page title without .localdomain; models without a probed config file are counted from their cache folder
- rebuilt with the accelerator panel, the update banner, voice chat and video
- Web GUI: tell when a newer oxinfer release is out, one-click update and restart
- Models page and --models: which accelerators this machine has and which one each model uses
- end-to-end video test on the tiny MiniMax-H3; Haru turns end on silence; LFM3-Omni codec fetch
- :tiny: tiny random MiniMax-H3 and MiniMax-H3-Image releases for end-to-end tests
- video jobs, spoken replies, SD3 / H3-Image, image progress, voices; GUI pages
- :tiny: run the test on the CPU, so the test process does not settle on Metal
- a tiny random SD 3.5 diffusers folder for end-to-end tests
- LoRA adapters (PEFT and GGUF), verification; catalog: AtomicChat/Inkling-2-Mini-GGUF with the Uncensored LoRA at run time
- llama.cpp GGUF adapters, user adapters on Qwen / Llama / Gemma / Inkling-2
- AtomicChat/Inkling-2-Mini-Uncensored-GGUF (AD-Q4_K, AD-IQ3_S, AD-IQ2_M)

## [0.0.14](https://github.com/KarpelesLab/oxinfer/compare/v0.0.13...v0.0.14) - 2026-11-21

### Other

- decode attention per key/value head, leaner KV caches, Mini docs and catalog
- the inkling2_loop decoder, GGUF (llama.cpp's and unsloth's layouts), mmproj vision, NVFP4 int8 kernels, quantized KV caches
- GGUF transformers (molbal/Kromoss-GGUF, arch moss_image), low-rank LoRAs as float32 matmuls beside the base one on the GPU (CPU: the low-rank kernel), oxinfer --presets, --help section; docs/moss-image.md (architecture, LoRAs, presets, verification against diffusers, speed), models table and README rows
- MOSS-Image (lodestones/Kromoss) text to image: Qwen3.5-9B conditioning, the 42-block SiTU DiT, FLUX.2 VAE decoding; LoRA (low-rank side paths, LyCORIS LoKr / LoHa merged), the release's schedule plus ComfyUI's er_sde / beta57; CLI (--preset), C API (oxi_moss_image_*), server; curated presets in the catalog (kromoss, kromoss-dmd2, kromoss-dmd, kromoss-famegrid)
- Thinking signatures: purecrypto's HMAC-SHA256 and OS RNG instead of a local SHA-256

## [0.0.13](https://github.com/KarpelesLab/oxinfer/compare/v0.0.12...v0.0.13) - 2026-11-21

### Other

- Anthropic /v1/messages: signed thinking blocks, Claude Code's request extras
- Browser build: no std::time on wasm32-unknown-unknown in a chat turn

## [0.0.12](https://github.com/KarpelesLab/oxinfer/compare/v0.0.11...v0.0.12) - 2026-11-21

### Other

- One-line installers (install.sh for macOS / Linux, install.ps1 for Windows) on GitHub Pages; oxinfer --version
- get started first, the model list moved to docs/models.md
- get started with oxinfer web
- Web GUI: native backend mode, model setup, every modality, Connect apps; docs/web.md
- oxinfer web backend: the GUI's management API, the model cache, Anthropic's /v1/messages
- MiniMax-H3 ref2va and audio VAE
- PixilabAI/Zawen-v0.1-35B-A3B and mradermacher's Q4_K_M GGUF of it
- a description that does not name models
- MiniMax-H3 ref2va: usage, what was checked, and a first run on the release's Ref2VA/ (an image reference and a melody copied as the score: the fox of the reference, the melody's pitches and envelope)
- MiniMax-H3 ref2va: video from references (the release's Ref2VA/): --ref FILE for images, videos with their soundtrack and audio clips, normalized as diffusers' setup step does; the presentation with <Picture i> / <Audio j> / <Video k> labels and timestamped Qwen3-VL video blocks (QwenVl::encode_video); the references through the video VAE's encoder and the audio VAE's; the [text | references | target audio | target video] layout (equal to diffusers' build_ref2va_packed_sequence on a mixed request: tools/minimax_h3_ref2va_layout.py, examples/h3_ref2va_check.rs); reference soundtracks held clean at t = 1 in the denoising loop
- MiniMax-H3 audio VAE: the encoder (DAC waveform encoder, causal attention projection, mean_proj) for ref2va's reference audio; within 7e-7 of diffusers on a tiny random VAE and 6.4e-5 on the release's weights over 5.2 s of stereo
- MiniMax-H3 FL2VA at the release's defaults on the CPU: 124 frames, 49 forwards on the bf16 transformer in 5001 s (attention 467 s with the blocked kernel), coherent frames, a quiet stereo soundtrack
- blocked CPU kernel with an online softmax
- MiniMax H3 video: the release's own FL2VA/ layout
- MiniMax-H3 DiT: read the AdaLN vectors from their table per row
- the MiniMax-H3 prompt conditioning against diffusers and transformers on the real Q8_0 text encoder: the dog prompt's token ids are the reference's and its embedding is transformers' hidden_states[50] on the same dequantized values within 3.6e-6 (1.8e-5 in the worst row; 24% against hidden_states[49] or [51]), so the blobs of the dog clip do not come from the text path; the speech prompt's <d> and </d> were split and are now the release's tokens, its 448x256 clip was redone and has blobs too; the release's bfloat16 arithmetic moves the embedding by 1.2%, Q4_K_M by 5%; the transformer takes no input the earlier torch runs did not build with diffusers' helpers, and the noise has the reference's layout and no scaling. Q8_0 against the bf16 weights stays unmeasured. tools/minimax_h3_text_ref.py run --dtype bf16.
- MiniMax H3 video: the prompt's tokenizer has the seven tokens MiniMax's tokenizer_config.json adds to Qwen's (<d>, </d>, <|cutoff|>, <|lyrics_start|>, <|lyrics_end|>, <|caption_start|>, <|caption_end|> at 151669 to 151675, as transformers and ComfyUI number them), whether the vocabulary comes from the release's tokenizer.json or from a GGUF: a line of dialogue's <d> and </d> were split into three tokens each. h3_text_check dump writes the pipeline's token ids and hidden states of a prompt on the real text encoder, and tools/minimax_h3_text_ref.py computes the same hidden states in transformers from the GGUF's dequantized tensors and compares.
- the MiniMax-H3 reference runs share oxinfer's prompt embedding, which they do not clear.
- the coloured blobs of the 4-step 768p LoRA at 448x256 are the weights' doing, not oxinfer's: torch on the same files agrees with every oxinfer forward within 3e-4 (each block within 2e-5) and gives the same blobs from the same noise, ComfyUI's model code agrees with diffusers within 7e-5 on equal weights and gives blobs too; the blobs first show in the third forward; ComfyUI rounds a merged LoRA back to FP8 on the CPU, which oxinfer does not; the cause in the weights is not found.
- MiniMax H3 video: OXINFER_H3_DUMP=DIR keeps every forward's rows and velocities (and one forward's sequence after every block), tools/minimax_h3_video_ref.py redoes a real request in torch from them (diffusers' transformer and scheduler on the decoded pruned FP8 file with the LoRA merged: block by block, one forward, or the whole sampling), tools/minimax_h3_video_comfy_ref.py does a forward or the sampling with ComfyUI's own code, and tools/minimax_h3_video_long.py with h3_video_check compares a tiny transformer with the real heads on a real request's 4682 rows.
- MiniMax-H3 video run on the real small files (pruned FP8 transformer, fp16 video VAE, fp32 audio VAE, 4- and 8-step LoRAs, Q8_0 and Q4_K_M text encoders): load times, memory, timings per forward at 448x256 and 1344x768, what the frames show, the soundtracks' statistics and Whisper transcripts, the coloured blobs of the 4-step 768p LoRA at 448x256, and what stays unverified.
- MiniMax H3 video: OXINFER_H3_LATENTS=FILE keeps the denoised video and audio rows (written when missing, decoded again without the transformer when present), and --profile prints the time by operation.
- MiniMax H3 video: --audio-vae DIR|FILE names the audio VAE (Sources.audio_vae), so a single-file --model run has a soundtrack: the release's audio_vae/ folder or ComfyUI's vae/minimax_h3_audio_vae_fp32.safetensors, its configuration read from the file's header; that file decodes within 3.7e-5 of the folder (h3_audio_check --write).
- MiniMax-H3 video from ComfyUI's quantized files (int8 ConvRot transformers and VAE, the W6A8 transformer, the text encoder as one file in bf16, int8 ConvRot or NVFP4): the formats as comfy_kitchen defines them, sampled rows of the real files against the bf16 ones, the agreement on tiny checkpoints, memory, what was not run and what stays unsupported.
- MiniMax H3 video: the text encoder from ComfyUI's single files (--text-encoder qwen3vl_32b_minimax_h3_{bf16,int8_convrot,nvfp4_awq}.safetensors, text-only prompts): the 50 stored layers with their configuration from the tensor shapes and no final norm; NVFP4 in comfy_kitchen's packing (high nibble first, block scales in cuBLAS's tiled order) repacked into ggml's blocks, pre_quant_scale on the input, the int8 embedding with a scale per row; tools/qwen3vl_comfy.py writes a tiny Qwen3-VL in the three forms and examples/h3_text_check.rs compares the conditioning with transformers.
- MiniMax H3 video: ComfyUI's W6A8 file (*_pruned_w6a8.safetensors): 6-bit codes with an FP8 scale per group and a scale per row, decoded at load to the int8 values comfy_kitchen computes with, on the ConvRot rotation; tools/minimax_h3_video_comfy.py writes the tiny transformer in that form (blocks and video head, the refiner as int8 ConvRot) and references through comfy_kitchen's int8-activation kernels beside the float32 ones.
- MiniMax H3 video: ComfyUI's int8 ConvRot files (the transformer's *_int8_convrot.safetensors, pruned or not, and the video VAE's): int8 rows with a scale per row used as stored, their input rotated by comfy_kitchen's grouped regular Hadamard matrix (src/comfy_quant.rs, from each module's comfy_quant entry); tools/minimax_h3_video_comfy.py writes a wide tiny transformer and the tiny VAE in that form with comfy_kitchen's quantizer, with references on the dequantized weights.
- The C API's request body pointer is cast with .cast::<u8>(), which clippy accepts where c_char is u8 (aarch64 Linux) as well as where it is i8.
- The `server` feature builds without `hf`: a model's load reports download progress only when downloads exist.
- The binary builds without the `media` feature: the Audio8 TTS command line needs none of it (WAV in and out), and CI's clippy covers --all-targets --no-default-features.
- MiniMax-H3 video from ComfyUI's single files, the turbo LoRAs and a GGUF text encoder: flags, what the files hold, what was checked on tiny checkpoints and on sampled rows, what was not run and what stays unsupported.
- MiniMax H3 video: tools/minimax_h3_video_comfy.py writes the tiny checkpoints as ComfyUI's single files (bf16, pruned, FP8 scaled, the fp16 VAE) and a LoRA in both namings with diffusers references; h3_video_check takes --transformer, --vae and --lora.
- MiniMax H3 video: the text encoder from --text-encoder, a Qwen3-VL-32B-Instruct folder or its language model as a GGUF file (llama.cpp's qwen3vl architecture, text-only prompts), or quantized at load with --quant q8.
- MiniMax H3 video: the video VAE from ComfyUI's fp16 single file (--vae FILE), its configuration read from the file's header and the encoder under MiniMax's tensor names.
- MiniMax H3 video: the transformer from ComfyUI's single files (--model FILE --vae DIR, --transformer): bf16, the pruned form with its AdaLN curve table, and pruned FP8 scaled weights used as stored.
- MiniMax H3 video: LoRA files on the transformer (--lora), the 4- and 8-step turbo LoRAs with the step count and sigma shifts their names stand for (--shift, --audio-shift).
- The NEON prefill GEMM takes float-stored matrices of any width.
- CI tests build with the `ci` profile (release without whole-program LTO), and every job has a time limit.
- MiniMax-H3's soundtrack, how it is written, what was checked of the audio VAE and that no generated soundtrack was decoded or listened to.
- MiniMax H3 video: the audio VAE's decoder checked against diffusers (tools/minimax_h3_audio_tiny.py, examples/h3_audio_check.rs), on a tiny random checkpoint (8.6e-8) and on the real audio_vae/ (8.8e-6 on the encoder's latents of a synthetic signal, 5.9e-5 on normal rows).
- MiniMax H3 video: the soundtrack is written from the command line, as a 16-bit PCM stream in the .avi (one chunk after each frame) and as a .wav next to an animated WebP or a PNG sequence.
- MiniMax H3 video: the audio VAE's decoder (BigVGAN with anti-aliased SnakeBeta activations), and the pipeline decodes the denoised audio rows into a 32 kHz stereo soundtrack.
- CPU prefill: llama.cpp's int8 rounding by default for language models' prompts; `exact` opts out
- Gemma 4 26B-A4B: Metal-vs-CPU prefill drift is routing amplification, not a bug
- Prefill plans with captured layers: prompts with drafts stay on the GPU
- second round of Metal prefill work, llama-bench matrix's Metal columns
- Metal matrix-unit GEMMs: Q8_0 and Q4_0 weights dequantized in half
- Metal prefill: residual adds in the GEMM stores
- Metal prefill: MoE router GEMMs on 8x the threadgroups
- Metal prefill GEMMs: 64-row tiles for narrow outputs
- Metal benches: K splits and kernel name patterns in mma_gemm_bench, moe_bench shapes
- matrix-unit GEMM kernel benchmark (mma_gemm_bench)
- Metal prefill: copy each layer's new keys and values while the GPU runs on
- Metal prefill GEMMs: a short last token tile in 32-row tiles
- count the BOS in the prompt length, as llama-bench does
- CPU prefill GEMMs and the re-measured CPU matrix; SME bit-equality test
- CPU prefill: bf16 weights on SME; `fast` hybrid of SME and int8
- CPU prefill: f32 GEMM on the SME tiles; int8 SDOT GEMM options
- SC117's GSQ-RCO abliterated Qwen3.8-Flash-Next GGUF; REPO:QUANT prefers the model over its draft sidecars
- allow clippy's const thread-local false positive on Android
- llama-bench matrix against llama.cpp master; whole-pass GPU prefill
- Metal decode: unpack Q4/Q4_0/Q4_K/Q5_K nibbles and Q5_K high bits as bytes
- Whole-pass GPU prefill for Llama, Qwen3, Qwen3.5 and Gemma 3/4
- Metal prefill plans: flash attention on the SIMD-group matrices
- MiniMax H3-Image: its VAE is no longer taken for the video VAE.
- MiniMax-H3 video generation, what was checked and what is not supported.
- The model catalog has a video kind with text-to-video and image-to-video capabilities, and MiniMax-H3 in it.
- MiniMax H3 video: text to video and first / last frame to video from the command line (--frames, --last-image), written as Motion JPEG AVI, animated WebP or PNG frames.
- MiniMax H3 video: the DiT's audio stream and the packed text / keyframe / audio / video sequence with its two schedules, checked against diffusers on tiny checkpoints.
- MiniMax H3 video: the video VAE, a causal 3D CNN encoder and the ViT decoder with 3-axis RoPE, temporal clips and tiling.
- LFM3-Omni in the model catalog, docs/models.md, docs/lfm3.md and the README index, with what was checked against the reference.
- tools/ref_lfm3_omni.py compares features, tokens, logits, greedy text, speech codes and the codec's waveform with the checkpoint's own code.
- LiquidAI/LFM3-Omni-2B reads audio and images through its own encoders, answers in text on the chat path, and speaks through the depth decoder and the Liquid codec (--speak, -o reply.wav).
- Streamed chat and completion responses say what they wait for before the first token.

## [0.0.11](https://github.com/KarpelesLab/oxinfer/compare/v0.0.10...v0.0.11) - 2026-11-14

### Other

- a newer release replaces the executable before any command runs, or is reported when it cannot be.
- The prompt-lookup test no longer asserts draft counts that depend on timing.
- Granite, LFM3 and EmbeddingGemma 2 notes say only what was checked.
- EmbeddingGemma 2: google/embeddinggemma-2 as an embedding backbone, with image and audio embeddings through Gemma 4's vision and audio towers.
- chat templates without a thinking block (taobao-mnn/MNN-Pocket-0.3B) get no <think> prefill after the assistant header.
- Liquid LFM3-1.7B runs on the Qwen path, its gated short convolutions as a mixer beside full and sliding-window attention, with its chat template and tool calls.
- Granite 4: IBM Granite 4.1 / 4.2 and fine-tunes such as TwIL-8B run on the Llama path, from safetensors and GGUF, with their chat template and tool calls.
- the catalog entry, the model table row, docs/haru.md with the measured agreement and its line in the README index.
- the comparison with the PyTorch reference (tools/ref_haru.py records a greedy conversation and every normal value it draws; examples/haru_check.rs replays them: the reference clip, the codec both ways, prompt tokens, and per frame the text token, the hidden state, the latent and the audio).
- the command line, in the shape of the reference's offline tool (--audio USER.wav -o REPLY.wav, --system for the card, --ref-audio for the voice; the model's text on standard output).
- Haru-4B (haru, higurashi-ai/Haru-4B), full-duplex speech to speech, from the PyTorch reference (oxinfer::haru): a frame's three streams summed into one position of the Qwen3.5-4B text model, the MeanFlow audio head and the projectors, VibeVoice's causal codec with a state per layer, the prompt (character card, voice reference), the text stream's sampling with the DRY penalty, and a session stepped one frame at a time.
- Audio8 TTS: the catalog entry, the model table row, docs/audio8-tts.md with the measured agreement, its line in the README index and the server's speech row.
- Audio8 TTS: the comparison with the checkpoint's own code (tools/ref_arktts.py, examples/arktts_check.rs: token ids, the RoPE table, the codes of a reference clip, prompt rows, greedy frames and logits, the decoder's waveform).
- Audio8 TTS: --speak on the command line (--ref-audio with --ref-text or a named clip of the voices folder, --speak-stream) and the server's /v1/audio/speech, streamed as it is generated.
- Audio8 TTS (arktts, Edge0/Audio8-TTS-Realistic-Air): the model from the checkpoint's own code (oxinfer::arktts): the chat prompt in rows of a token and ten codes, the slow and fast transformers with their bf16-rounded RoPE tables, the sampler with its redraw of repeated semantic tokens, and the codec read from codec.pth (causal DAC decoder and encoder, window transformers, residual quantizers), decoded in windows and piece by piece for streaming.
- documentation (docs/longcat.md with the sources of the architecture, the agreement on tiny checkpoints and the runs on LongCat-Flash-Lite-Sparse's real weights; the models table, the README index) and the --models catalog entries.
- longcat_check --nll (the likelihood a checkpoint gives a token sequence, for runs on real weights), and the n-gram mean taken as a division like the reference.
- the tiny checkpoint builder in the released layout (tools/longcat_tiny.py: LongCat-2.5's architecture, or LongCat-Flash-Lite's / LongCat-Flash-Chat's), the reference on transformers' LongcatFlash model and Meituan's NgramEmbedding with the indexer transcribed from SGLang-FluentLLM (tools/ref_longcat.py) and the comparison (examples/longcat_check.rs).
- LongCat from the CLI and the engine: streamed from storage when larger than memory, the chat format chosen from the checkpoint's template, prompt-lookup rounds.
- LongCat-2.5 (pro_v, LongcatCausalLM; also LongCat-2.0, LongCat-Flash-Lite-Sparse and the LongCat-Flash models they extend): the text model (two sublayers and a shortcut MoE per layer, MLA with LoRA scales and DeepSeek's YaRN, the sparse-attention indexer with keys always attended and a choice shared by the second attention, a softmax router with identity experts, the n-gram embedding read a few rows per token with the tokens left out of it) and the chat format with its tool calls; a config.json without model_type is recognized by its architecture.
- The GGUF matmul test no longer depends on which tests run beside it.
- Fish Audio Drama 3: the prompt cases of the reference check.
- Fish Audio Drama 3: the catalog entry, docs/fish-drama.md with the measured agreement (fish-speech's PyTorch reference on small checkpoints and on the released weights), speed and memory, the models table, the README index and the server's speech row.
- Fish Audio Drama 3: the server's memory estimate takes the checkpoint as stored whatever quant says (its FP8 experts are not requantized).
- Fish Audio Drama 3: the checks against fish-speech's PyTorch reference (examples/fish_check.rs dumps prompt rows, frames, logits and codec output; tools/ref_fish_drama.py compares; tools/fish_drama_tiny.py writes a small random checkpoint with bf16 or FP8 experts).
- Fish Audio Drama 3: --speak on the command line (--ref-audio with --ref-text, --voice as the speaker tag, --quant, --mmap; on the CPU) and the server's /v1/audio/speech.
- Fish Audio Drama 3: the model (fish_omni): the prompt rows, the backbone on the Qwen3.5 MoE code with its FP8 experts as stored, the codebook tower with its caches over the sequence, the reference's sampler and chunking of long texts, and the codec (the causal DAC decoder, and the encoder for reference clips).
- FP8 E4M3 rows are converted from their bits instead of through the table, in a form that vectorizes (AVX2 / AVX-512 where the CPU has them): the same values bit for bit, twice as fast on the conversion.
- catalog entries, the model table row, docs/ripple.md and its line in the README index.
- the model (sliding and full attention layers on Gemma's attention, gated attention, value residuals, a clamped MLP, an embedding scale) from Ricursive's modeling code, bf16 and NVFP4 checkpoints, CLI / engine dispatch, the check example.
- its chat format (untrimmed ChatML turns, JSON tool calls), held against the template's jinja rendering, and replies whose reasoning and tool calls are marked in plain text filtered in the text stream.
- catalog entry, the model table row, docs/raon.md and its line in the README index.
- the model (delta attention with a write gate, gated MLA, four Raon_mHC residual streams, per-layer embeddings, tied head) from KRAFTON's modeling code, CLI / engine dispatch and a check example.
- its chat format (Qwen3.5's ChatML template with its own no-thinking prompt), held against the template's jinja rendering.
- Kimi's KDA and gated MLA layers as functions other families can call, with what Raon-1's delta attention adds (a write gate, the decay's own rank, queries and keys normed as F.normalize does).
- the catalog entry, the model table row, docs/ocr.md and its line in the README index.
- the comparison with the checkpoint's own code (tools/ref_unlimited_ocr.py: token ids, pixel values, encoder features, packed embeddings, logits, the greedy reply).
- the command line (--image per page, the reply with its markup, the decoding rules as flags), the engine family and with it the OpenAI server's image input.
- the model from Baidu's own code: page views (global view and 640 tiles), the SAM ViT-B into CLIP ViT-L encoder and its projector, the MoE decoder with DASH block-sparse attention (per-layer router, entmax prior, page candidates), two-axis page RoPE, the page count guard and the no-repeat n-gram rule.
- Chat formats can ask for replies shown with their special tokens (ChatFormat::keeps_special_tokens), for models whose markup is made of them.
- documentation (docs/inkling.md, the models table, the README index) and the --models catalog entries.
- the tiny checkpoint builder with transformers' reference outputs (tools/inkling2_tiny.py: floats or packed NVFP4 / MXFP8 experts, chat prompts, an image), the reference for the vision tower alone (tools/ref_inkling2_vision.py) and the comparison (examples/inkling2_check.rs).
- Inkling-2 from the CLI and the engine: its chat format (typed messages, the thinking effort, tool declarations, calls and results, images as messages of their own), message headers left out of the text of a reply, and images through the vision tower.
- Inkling-2 (inkling2, thinkingmachines/Inkling-2-Small): the text decoder (attention with QK L2 clips, a relative-position bias, sinks and an output gate, short convolutions, sliding-window and full layers, the attention residual over block states, a soft-capped MoE and logits) and the vision tower (40-pixel tiles without resizing); experts read as the releases store them, interleaved gate / up rows in NVFP4, MXFP8 or floats.
- Nemotron 3.5: catalog entries, docs/nemotron.md with the measured agreement (transformers on tiny checkpoints and on the real Transcribe weights, llama.cpp on the real Lightning Q4_0), the models table and the README index.
- Nemotron 3.5 Transcribe: the audio side of the speech LM (NeMo's features, the speech recognition encoder, the Sortformer speaker encoder with its speaker cache, the projection), --transcribe and the server's transcription endpoints through whisper::Transcriber, with reference checks on a tiny checkpoint and on the real weights.
- Nemotron 3.5: the Mamba-2 time step follows the config's time_step_limit (no clamp, as NVIDIA's training and serving code and llama.cpp; transformers' scan floors it at time_step_min, which a session can reproduce); a GGUF block is MoE when it has a router; no prompt-lookup rounds on the command line; a tiny GGUF writer.
- Nemotron 3.5: the chat template (always a system turn, XML tool declarations, <think>, Qwen-style tool calls) and the command line and engine wiring.
- Nemotron 3.5: the Nemotron-H text model (nemotron_h: Mamba-2, attention without positions, MoE with relu^2 experts), the release's, NeMo's and GGUF tensor layouts, with a tiny-checkpoint reference check.
- Kimi K3.1: catalog entries, the model table row, docs/kimi.md and its line in the README index.
- Kimi K3.1: the text model (KDA, gated MLA with the K3.1 indexers, cross-layer residuals, latent MoE) from Moonshot's modeling code, safetensors and GGUF layouts, the tiktoken tokenizer, CLI / engine dispatch and a check example.
- Kimi K3.1: its chat format (encoding_k3.py: tagged messages, think / response / tools blocks, tool declarations and calls) and replies filtered by tag in the text stream.
- Kimi K3.1: the SiTU expert activation, compressed-tensors MXFP4 weights repacked into ggml blocks, tiktoken-ranked BPE merges, Mistral Large 4's MLA helpers shared.
- Fish Audio Drama 3: what the checkpoint holds and what each stage would need (docs/fish-drama.md); the model is not supported.
- the catalog entry and the documentation (docs/zonos.md).
- an example and a script that compare the tokenizer, the prompt, greedy generation, the decoder's waveform and the speaker embedding with Zyphra's PyTorch reference.
- --speak on the command line and the server's /v1/audio/speech.
- the language model, the ZAC 1 codec decoder and the speaker encoder of Zyphra/ZONOS3-Mini from its GGUF files (oxinfer::zonos).
- ERNIE 5.5: documentation (docs/ernie.md, the models table, the README index) and the --models catalog entries.
- ERNIE 5.5 from the CLI and the engine: the base model's prompt format (a text to continue, no system role), checkpoints whose shards have no index, and the tokenizer and the MTP layer in deepseek4_check --load.
- Tokenizer regex: a plus after an interval repeats it (Oniguruma's reading, which the Python tokenizers library has), so that ERNIE 5.5's tokenizer groups digits by three from the right.
- ERNIE 5.5: the reference in PyTorch (tools/ref_ernie55.py, from Baidu's vLLM plugin on DeepSeek's inference code), the tiny checkpoint builder, and the MTP layer in deepseek4_check.
- ERNIE 5.5 (ernie5_5_moe, baidu/ERNIE-5.5-Flash-Base) on the DeepSeek V4 model: HCA layers with the head mix and the output gate, MLA layers with the DSA indexer, the SiTU dense layer and latent MoE, MultiMax, the MTP layer and a greedy decoder with its drafts; bf16 and FP8 checkpoints in Baidu's naming.
- residency requested from eight sets in parallel; Flash-Next plans build concurrently
- Flash-Next prefill plans: QSA score rows in a 32 MB ring instead of 512 MB
- Metal MoE: grouped GEMM tiles of 128 / 32 / 16 rows; Q4_K and Q5_1 read as words
- allow clippy's const thread-local false positive on Android
- the fine-tunes run as smoke tests, and the count of types in the GSQ-RCO file.
- Catalog and docs: the GSQ-RCO and Ternary-Bonsai 2 GGUFs, what was checked on the trending Qwen and Gemma 4 derivatives, and what the Edge0 and E384-FP4 layouts would need.
- An example that dumps a Qwen model's greedy run in llama_logits_dump's format and compares two such runs.
- The AVX2 group products stop at the block for ggml blocks of 64 and 128 elements.
- AVX2 unpackers for the 1-bit and ternary GGUF types: 4 to 6 times fewer nanoseconds per weight than the portable decoder.
- DSpine drafts (tencent/Qwen3.8-27B-DSpine-b16) draft through their code bridge: a write after every draft layer, the last one redone per slot with the token drafted before it.
- A .gguf file without the GGUF magic is reported as damaged instead of as an unknown repo id.
- Qwen4-Exp GGUF files load again: the MiniMax lightning-indexer loader no longer claims their QSA indexer weights.
- Hadamard-folded GGUF checkpoints (prism.hadamard metadata, Ternary-Bonsai 2) run: folded weights get their input sign-flipped and rotated, the latent token embedding is rotated back.
- GGUF files with the 1-bit and ternary ggml types load: Q1_0, Q2_0, TQ1_0, TQ2_0 and the PrismML fork's PQ2_0 and PTQ1_0.
- catalog entries, docs/glm.md with the measured agreement (transformers on tiny checkpoints, llama.cpp on the real UD-Q2_K_XL), the models table and the README index; glm5_check --dump.
- no prompt-lookup rounds for GLM-5.3-Flash on the command line, whose recurrent state cannot roll a refuted draft back; the tiny GGUF writer copies a published file's tokenizer.
- the chat template (reasoning effort line, thinking, tool calls) and the command line, engine and streaming wiring.
- GGUF files keep -exp(A_log) in ssm_a, GLM-5.3's latent norms have their own epsilon; a tiny GGUF writer, a per-layer check and unit tests.
- the text model of GLM-5.3-Flash (glm5_next) and GLM-5.3 (glm_moe_dsa), with a tiny-checkpoint reference check.
- the transparent-picture run and the RGBA rule in the docs, a note in the C header.
- documentation (docs/qwen-image.md, models, the conditioning encoder) and the --models catalog entries.
- the session's DeepStack rows behind a box (the session stays under clippy's variant-size bound), an RGBA PNG only for a transparent region.
- editing with one or more input images (through the text encoder's vision tower and, as latent tokens, the transformer's sequence); an FP8 single file and edits in the tiny-checkpoint tool.
- Qwen3-VL DeepStack vision features for the conditioning encoder (qwen_vl): the tower's intermediate features through their mergers, added to the image tokens after the language model's first layers.
- Qwen-Image-2.1 and -2.1-Turbo: text to image through the Qwen-Image pipeline (Qwen3-VL text encoder, saved Turbo sigmas, GGUF transformers with or without metadata, LoRAs, RGBA output).
- the single-stream block-causal transformer, the prompt's keys and values computed once and reused by every step.
- the residual RGBA VAE (AutoencoderKLQwenImage21: 64 latent channels, 16x, a wider decoder, group shortcuts).
- DeepSeek V4.1 Flash: an engram table per layer (blk.N.engram_embd) is read too; where the two GGUF layouts' correspondence comes from.
- DeepSeek V4.1 Flash: catalog entries, the model table row and its section of the DeepSeek V4 page.
- DeepSeek V4.1 Flash: deepseek4_check --load opens a checkpoint without running it (the released GGUF layouts, headers only) and prints its tokenizer's ids.
- DeepSeek V4.1 Flash: a tiny GGUF writer in the layouts of the released conversions, integer GGUF tensors for the engram hash, image spans in the check example.
- DeepSeek V4.1 Flash: its chat format (a system token, the reasoning effort line, DSML tags with a leading space) and the CLI / engine dispatch.
- DeepSeek V4.1 Flash: the text model on the DeepSeek V4 code, from DeepSeek's naming and from deepseek41 GGUF files.

## [0.0.10](https://github.com/KarpelesLab/oxinfer/compare/v0.0.9...v0.0.10) - 2026-11-13

### Other

- httpsd 0.2.1; the static fullrust binary with the server again

## [0.0.9](https://github.com/KarpelesLab/oxinfer/compare/v0.0.8...v0.0.9) - 2026-11-13

### Other

- oxinfer --check-update / --update from the GitHub releases (compcol, fstool)
- capabilities (CAN column, --can filter), every model of the README table
- clippy (large enum variants boxed, redundant slicing) and rustfmt in the MiniMax code
- --models, what runs on this machine with an estimated decoding speed
- --control-image reaches both FLUX and Qwen-Image; README: transcription endpoint fields
- rustfmt
- Qwen-Image image to image, inpainting, ControlNet, Layered and FP8 files (flags, agreement)
- image to image, inpainting, ControlNet, Layered, FP8 scaled checkpoints
- response_format (json_object, json_schema), tool_choice required / function, logprobs
- Constrained decoding: JSON / JSON Schema grammars, forced tool calls and logprobs in the sampler
- reference checks for the new modes (tiny pipeline, real-weight steps) and README
- LoRAs, several Kontext references, image to image, inpainting, Fill, Canny / Depth, Redux, BFL single files
- OmniGen2 / BAGEL / Step1X-Edit step caches, DPM-Solver++ and posterior sampling as measured
- OmniGen2, BAGEL, Step1X-Edit: step caches, DPM-Solver++, VAE posterior sampling (all opt-in)
- JanusFlow, Janus image sizes and conversations, measured agreement
- JanusFlow (rectified flow, SDXL VAE), conversations, output size
- Stable Diffusion 3 / 3.5: tools/ref_sd3.py reference, README section and measured agreement
- Stable Diffusion 3 / 3.5: MMDiT transformer, CLIP-L / CLIP-G / T5 conditioning, text to image and image to image
- Stable Diffusion XL: diffusers reference script and measured agreement
- Stable Diffusion XL: CLI, C API and server defaults, library example
- Stable Diffusion XL: two text encoders, added conditioning, kohya LoRA names
- batched utterances
- batched decoding of several clips
- decode steps of independent sequences in one pass
- adapters on routed MoE experts, per selected expert
- document beam search and batches, reference check against openai-whisper
- beam search and batched transcription
- x86-64 AVX2 kernels executed and verified on real hardware
- x86-64 kernels: f16 scales through F16C inside the Q4 and GGUF kernels
- AVX2 score lanes and value accumulation on x86-64
- AVX2 decode kernels and dequantization, bit-identical to the portable path
- x86-64 kernels: direct AVX2 tests against the scalar fallbacks, OXINFER_SIMD=scalar
- README (platform row, section with the measured agreement, --device)
- prefill GEMMs on a Vulkan compute device (bf16, Q8, Q4, affine Q4)
- DeepSeek V4: runtime interventions (residual hooks on the hyper-connection copies, shared / routed expert neurons)
- residual hooks on a stream of several copies per token
- Qwen2-based embedders (gte-Qwen2, stella) with bidirectional attention and per-size heads
- fix the pool deadlock in the VAE decode; README row
- skip text encoder folders without weights
- text to image (DiT, PDD sampler, ViT VAE decoder)
- Qwen3-VL text models (`qwen3_vl`) on the Qwen path
- NVFP4 in ModelOpt's packaging (MiniMax-H3-Image-PE)
- MiniMax-VL-01 image input; MiniMax-01 reference fixes
- MiniMax M3 / M3.1 image input
- Qwen2 / Qwen2.5 text models (MiniMax SynLogic), GGUF `qwen2` too
- Always leave the system 20% of its memory (at most 2 GB)
- MiniMax M3 / M3.1 and Text-01 / M1 rows
- MiniMax-Text-01 / VL-01 (text) / M1: lightning attention, post-norm residuals
- MXFP8 and NVFP4 checkpoints (MiniMax-M3.1-Flash, M3-MXFP8)
- MiniMax M3 / M3.1 text: MSA sparse attention, swigluoai MoE, chat format
- MiniMax M2 / M2.1 / M2.5 / M2.7 on the Qwen path; M3 text groundwork
- the whole tokenizer.json format and encode API
- 2048-token prefill plan steps
- whole prefill passes on Metal as a prefill plan
- GPU decoding with images in the context
- Gated DeltaNet rule, attention and MoE router of prefill on Metal
- QSA sparse attention in the GPU decode plan past 2051 tokens of context
- Qwen3.8-Flash-Next image input: Qwen3-VL mmproj GGUF loading (qwen3vl_merger) for Qwen3.5-family towers
- GPU decoding with streamed weights for Gemma 4 / Gemma 3 (dense, E2B/E4B, 26B-A4B)
- CPU decode attention reading shared key/value rows once; DeepSeek V4 / Mistral Large 4 indexer skips
- Streamed MoE on the GPU: release kept expert wraps after every step; README measurements
- stream_gpu=auto in the engine options; README option row
- Streaming GPU decode: no page touching for device-read units, slower eviction retries, measured GPU/CPU choice for streamed MoE
- GPU decoding with streamed weights (dense and MoE Qwen), device memory defaults
- :ops: f32 matmuls are float-stored, so they never reach the decode kernels
- Prompt lookup and prompt cache: measured defaults, README results
- Prompt-lookup drafting with a verification-outcome memory; session snapshots and a prompt cache
- CPU multi-token column-group kernels and batched MoE experts (measurements)
- `old` mode (token pairs and per-expert MoE matmuls)
- multi-column decode kernels for blocks-of-32 formats, batched MoE experts
- Tokenizer in the crate: drop the tokenizers dependency
- cleanroom specs of llama-modchip's performance changes (quant kernels, CPU runtime, model/server, speculative)
- CUDA decoding (speeds, agreement, speculative verification, defaults)
- whole decode steps on the GPU (single- and multi-token plans), streamed MoE experts
- CUDA measurements for OmniGen2, BAGEL, Janus-Pro and device MoE experts
- routed MoE experts on the device (gather, per-expert GEMMs, activation, combination)

## [0.0.8](https://github.com/KarpelesLab/oxinfer/compare/v0.0.7...v0.0.8) - 2026-11-05

### Other

- Qwen3.8-Flash-Next (model table, section with agreement and speed numbers)
- multi-token GPU verification for MTP (shared expert wraps between plans), MTP from unsloth's GGUF heads
- GPU decode on the real model (per-pass expert wrapping for huge MoE), auto-streaming excludes the n-gram table, split-GGUF metadata fixes, tools
- Qwen4-Exp (Qwen3.8-Flash-Next): hyper-connections, n-gram embedding, QSA, MTP; CPU + Metal decode
- Fast verification by default; --exact-verify opts out; Q4 Gemma 4 31B / Qwen3.8-27B drafts default with it
- Gemma 4 26B-A4B (MoE) measured on CUDA
- Fast verification: README speed / drift tables, C header key, CLI banner, specialized Q5_K / Q6_K loaders
- Fast verification (opt-in): batched simdgroup-matrix matmuls for speculative verification
- FLUX Kontext, Qwen-Image and Step1X-Edit measured on CUDA
- httpsd 0.2.0; drop the 20 s late-response workaround, --max-body-mb sets httpsd's limit
- Build the binary without the `media` feature again (wasi)
- Start-up banner: only claim GPU decoding for a backend that has it
- Speculative decoding defaults: DSpark for Qwen3 4B / 8B / 14B and Gemma 4 12B, MTP for Qwen3.5-4B / 9B; README
- DSpark / MTP: faster exact GPU verification, MoE multi-token passes, cost-aware rounds, GGUF drafts, draft discovery
- OpenAI-compatible server: oxinfer serve, oxinfer::server (httpsd), Engine::chat, C API
- no-reassociation only where decoding plans need it
- DSpark drafts for Qwen and Gemma 4 (agreement, acceptance, speed, CLI)
- Qwen3 / Qwen3.5 / 3.8 and Gemma 4 drafts; multi-token GPU verification
- DeepSeek V4: README section (architecture, checkpoints, agreement, speed, DSpark) and engine docs
- DeepSeek V4: NEON MXFP4 kernel, draft mapped when the target streams, 3 drafts per round by default
- DeepSeek V4: DSpark draft (DeepSeek V4 stages behind dspark::Target), per-group wo_a on the decode kernels
- DeepSeek V4: GGUF tokenizer specials in the BPE vocabulary; streamed MoE prefill wraps only the routed experts
- DeepSeek V4: text model (mHC, CSA / HCA compressed attention, lightning indexer, hash and clamped-SwiGLU MoE), GGUF and DeepSeek-layout checkpoints, MXFP4
- Mistral Large 4: short-prompt prefill on Metal, bounded DSpark context, draft on the GPU
- Mistral Large 4: DSpark speculative decoding, on by default with the draft beside the GGUF
- record what was measured on the RTX 5080
- list the weight formats in the module docs
- FP8 E4M3 GEMMs (f32 and matrix units, dense and grouped MoE)
- Mistral Large 4: explicit mmproj option, tri-state weight streaming
- Mistral Large 4: runtime interventions (residual hooks, dense / shared / routed expert neurons)
- make the context current per call; direct tests of every kernel
- A device asked for by name no longer falls back to the CPU
- fix NVRTC kernel compilation, load native binaries; first run on NVIDIA

## [0.0.7](https://github.com/KarpelesLab/oxinfer/compare/v0.0.6...v0.0.7) - 2026-11-01

### Other

- Mistral Large 4: document streaming and image options in the library and C API
- Mistral Large 4: README (architecture, speed, agreement), reference tools
- Mistral Large 4: streaming by default when too big for RAM, GPU experts in prefill, Pixtral vision
- Mistral Large 4: MLA + DSA indexer + MoE text model, split GGUF, Mistral-native and FP8 checkpoints
- exact attention on the matrix units with f32 operands; Step1X half-attention cost was noise
- quantized Lightning runs lose far less (merge LoRA in f32, exact modulation channels)
- v1.1 template, padding-token masking and reference offsets; README
- Step1X-Edit (v1.2, v1.1): connector + FLUX MMDiT, Qwen2.5-VL prompt encoding, CLI, C API
- instruction-based image editing, text to image and image understanding
- README numbers, calcuis GGUF transformers, mapped text encoder; VAE mid-attention in query chunks
- instruction editing, in-context generation and text to image
- Qwen-Image-Edit (2511 / 2509 / Edit) and Qwen-Image text to image; Qwen2.5-VL
- FLUX CLI: --size is the output size, and the reference image is resized to it
- README section and model table rows; CLI shares --init-image with SD editing
- 128-wide-head attention on the matrix units; examples/flux_edit.rs
- public DoubleBlock / SingleBlock (load + forward) for reuse by other FLUX-style DiTs
- exact modulation vectors with quantized weights, F16 weights as stored, T5 GGUF encoders
- FLUX.1 Kontext: instruction-based image editing, FLUX.1 text to image
- Image editing: README section, sd_edit example, PyTorch .bin diffusers weights (MagicBrush)
- Stable Diffusion image editing: img2img, inpainting, InstructPix2Pix

## [0.0.6](https://github.com/KarpelesLab/oxinfer/compare/v0.0.5...v0.0.6) - 2026-10-28

### Other

- runtime interventions (spec, formats, CLI, library, C API, agreement, results, GPU coverage, limits)
- Runtime interventions: neuron edits, steering, directional ablation, SAE features
- decoding on the GPU (what runs where, speed vs CPU and llama.cpp, agreement), --gpu-decode
- GPU decode: Gemma 4 26B-A4B MoE layers
- whole single-token decode pass on the GPU
- Gemma 4 26B-A4B: MLX experts, GEMM prefill attention, GPU vision MLP, README
- Gemma 4 26B-A4B (MoE): routed experts, vision, GGUF, decision bundles
- voice cloning, SNAC encoder and 32/44 kHz codecs, multilingual info, loop guard
- Llama 3 GGUF and Orpheus GGUF, agreement and speed vs llama.cpp
- Llama GGUF: Llama 3.x and Orpheus TTS GGUF files

## [0.0.5](https://github.com/KarpelesLab/oxinfer/compare/v0.0.4...v0.0.5) - 2026-10-25

### Other

- streaming context 2/2 by default, faster SNAC, README section
- Orpheus text to speech: Llama 3 on the native engine, SNAC decoder, oxinfer::tts
- README section, model table rows, tools/ref_janus.py
- text to image and image understanding
- oxideav-core types in the API; `oxideav` feature; media without oxideav-meta
- Typed decisions over images (JEV-27B-VL, JEV-9B vl/)
- image, video and audio input (Qwen and Gemma 4), agreement and speed
- Vision towers: torchvision-exact resize, GPU matmuls, bf16 Qwen tower
- Qwen3.5/3.6/3.8 image and video input, Gemma 4 video input
- Whisper speed table (final measurements, 6-thread rows)
- --threads
- bf16 cross-attention keys and values below f16 decoder precision
- Whisper agreement for base, medium, large-v3 and tiny.en
- share the engine's run lock, en for English-only models, rule and segment tests
- Whisper speech to text (models, usage, agreement with transformers, speed); tools/ref_whisper.py
- fused attention kernel for 64-wide heads (Whisper encoder, SD 2.x)
- Whisper speech to text: transformers-exact features, encoder/decoder, long-form decoding, timestamps
- project goals (run everything everywhere, then make it fast)
- JEV-35B (merged, LM-head readout) measurements
- typed decisions (Jev models), measured agreement and latency
- Jev typed decisions: runtime LoRA, Engine::decide, C API oxi_decide, CLI --decide
- Core ML converter: block-shifting Gemma local cache, prefill and infer bit-identical
- Core ML runtime: shifting local caches (local_cache_length) are fed exactly once, never padded
- Core ML converter: Fisher-weighted LUTs, mixed precision, shifting Gemma local cache, Qwen3.5 MoE
- llama.cpp comparison rerun for oxinfer after the matrix-unit and multi-token kernel merges
- interleaved oxinfer vs llama.cpp benchmark; README comparison tables
- SD 1.5 with the LCM-LoRA as the default image model, LoRA files in the browser build

## [0.0.4](https://github.com/KarpelesLab/oxinfer/compare/v0.0.3...v0.0.4) - 2026-10-25

### Other

- multi-token GGUF kernels, MoE expert streaming, thread policy, measurements
- Multi-token kernels: SMMLA tiles only for per-16 integer-scale formats, pair kernels for 2 tokens
- optional read-ahead of guessed MoE experts; vector, parallel activation quantization
- evict on a background thread; fix the miss count of a file's last page
- Thread QoS policy, embedding rows read ahead when streaming
- read the routed MoE experts on demand instead of whole layers
- GGUF multi-token decode kernels: weights unpacked once per pass, SMMLA (i8mm) tiles
- Engine options gpu_exact and gpu_moe (process-wide switches in oxinfer::gpu)
- Metal matrix units (M5/A19): prefill and GEMM measurements, MoE on the GPU, decode assessment
- 32-token matrix-unit tiles for short inputs; fail loudly on a broken MMA library
- pad matrix-unit GEMM rows to whole tiles, 32-row tiles for MoE experts
- prefill GEMMs and MoE experts on the M5/A19 matrix units
- Core ML runtime: Qwen3.5 and Gemma 4 packages, Core ML models in the Engine API
- cargo fmt (stream trace lines)
- Core ML converter: docs for Gemma 4 and ANE findings, README section with measurements
- Core ML (ANE) converter in ANEMLL format for Qwen3 and Qwen3.5
- release Metal buffers of streamed weights, resident copies, measurements
- Weight streaming for models larger than RAM (--stream), cost-aware MTP drafts
- Fix the merge of the Core ML backend onto the engine API (Path import; clippy drop_non_drop)
- Core ML: library helpers, example, README section with measurements
- Core ML: auto prefill mode as chat.py, padded prefill option, more layouts
- Core ML backend: run ANEMLL models on the Apple Neural Engine
- Library engine API, C API (capi feature) and an iOS test app
- Qwen3.5/3.8 MTP speculative decoding (--mtp), greedy and sampled
- batch-invariant multi-token decode tiles, quantized passes in token pairs
- load ggml-quantized matrices, tables and experts in their own format
- GGUF NEON: centered nibbles through the integer activation sums; vector IQ4_XS scales
- GGUF decode: center the weights of formats with mins (Q4_K, Q5_K, Q2_K, Q4_1, Q5_1)
- NEON dequantization for the prefill path (K-quants, IQ2/IQ3, IQ4_XS)
- GGUF F32/F16/Q4_1/Q5_0/Q5_1 GEMM as well
- prefill GEMM over GGUF weights (K-quants, i-quants, Q8_0, Q4_0)
- GGUF weight formats: llama.cpp block types as a Weight / Table kind
- Zawen-v0.1-35B-A3B checked on its real weights; GGUF: expose FastMTP d2t maps
- GGUF reader: qwen35 / qwen35moe / qwen3 files with their tokenizer, config and chat template
- Qwen3.5 MoE (Qwen3.6-35B-A3B, Zawen): routed + shared experts, grouped prefill matmuls
- Library API: hf::set_hub, Embedding::truncate, Embedder::sparse_tokens; embed and sd_lora examples
- Stable Diffusion: LoRA / LoCon merging (--lora FILE[:SCALE]), checked against diffusers
- ModernBERT (modernbert-embed, gte-modernbert)
- NomicBERT (nomic-embed-text v1 and v1.5)
- MPNet (all-mpnet-base-v2)
- MiniLM, bge-small, e5 and mxbai embedders checked against sentence-transformers
- EmbeddingGemma, Qwen3-Embedding, BGE-M3 (dense, sparse, ColBERT)

## [0.0.3](https://github.com/KarpelesLab/oxinfer/compare/v0.0.2...v0.0.3) - 2026-10-24

### Other

- MLX checkpoints, the mirror, Gemma 3 and Qwen3; Qwen3 tool-call test
- convolution weights are channels-last; permute them for the Gemma 4 audio tower
- MLX models and the ATOnline mirror
- CUDA and WebGPU: affine Q4 GEMMs for MLX weights
- affine Q4 GEMM for MLX weights; vectorized bf16 dot fallback
- MLX checkpoints, the ATOnline mirror, Qwen3 and Gemma 3

## [0.0.2](https://github.com/KarpelesLab/oxinfer/compare/v0.0.1...v0.0.2) - 2026-10-24

### Other

- reasoning-effort instruction only for templates that have it
- attention and fused group/layer norms; GPU check summary
- attention and fused group/layer norms
- Diffusion on the GPU: attention, and group/layer norms fused into their consumers (Metal)

## [0.0.1](https://github.com/KarpelesLab/oxinfer/compare/v0.0.0...v0.0.1) - 2026-10-24

### Other

- rustfmt src/web/mod.rs
- Browser chat: tools (date/time, sandboxed JavaScript) and an environment-aware system prompt
- Tool calling and a default system prompt (CLI)
- Image generation in the browser: WebGPU convolution, SD exports, Image mode on the site
- implicit-GEMM convolution kernels (conv2d backend hook)
- Diffusion speed: token-split matmul driver, cache-blocked prefill tiles, Metal implicit-GEMM convolution
- Image generation: Stable Diffusion 1.x / 2.x and SD-Turbo from diffusers folders
