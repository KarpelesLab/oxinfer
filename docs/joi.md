# Joi C1-Avatar Turbo

[Tencent’s public release](https://huggingface.co/tencent/Joi-C1-Avatar) animates one portrait from speech and an optional motion prompt. With no speech, it can make a silent clip. It uses a 44-layer H3 LipSync backbone with a dedicated TAEH3 decoder. The ordinary MiniMax-H3 pipeline cannot load this checkpoint.

Review the [MiniMax H3 Community License](https://huggingface.co/tencent/Joi-C1-Avatar/blob/main/LICENSE-Model.txt) before use. Its territory excludes the EU, UK, Republic of Korea and US. The release has commercial, attribution and redistribution conditions. Use portraits and recordings with permission and label generated media.

## Prepare the local service

Use [Tencent’s installation instructions](https://github.com/Tencent/Joi-C1-Avatar#readme) on a supported machine. Tencent targets Linux x86-64 or Windows x64 with an RTX 4090 (24 GB) or RTX 50-series GPU (at least 16 GB). The default profile uses QuickSRNet. The optional 720p profile needs an RTX 5090 or 5090 D with 32 GB.

From the Tencent checkout, in its activated environment, run the following commands. Set `JOI_MODEL_ROOT` first to put the weights and layer cache on a particular disk.

```sh
python run.py assets prepare --scope upload
python run.py assets verify --scope upload
python run.py serve --port 8834
```

Keep the service bound to loopback. It stores prepared inputs and outputs under its own checkout by default. Manage those files there. The oxinfer cache and the Tencent cache are independent.

| Component | Disk space in decimal GB |
| --- | ---: |
| Turbo W4A8 checkpoint and TAEH3 decoder | 10.47 |
| MiniMax H3 video and audio VAEs, text shard 14 and processor, Qwen3-VL Q4_K_M and QuickSRNet | 34.06 |
| Total download for custom portraits | 44.53 |
| Local Qwen layer cache built during setup | 50.32 |
| Optional ReCaVSR 720p weights | 10.84 |

Allow additional room for the Python environment, extracted vision tower, temporary files, input cache and generated clips. See the [asset manifest](https://github.com/Tencent/Joi-C1-Avatar/blob/main/scripts/turbo_assets.json) for the individual checksums. The oxinfer catalog counts the default upload download. It cannot tell whether this external cache is ready or estimate native performance for it.

## Request a clip from oxinfer

With the `server` feature (enabled by default), pass the port explicitly. To generate a clip from the command line, run this while the Tencent service is running on this machine.

```sh
oxinfer --model tencent/Joi-C1-Avatar --joi-port 8834 \
  --init-image portrait.png --audio speech.wav \
  -p "The speaker smiles and looks at the camera." -o greeting.mp4
```

To serve it through oxinfer, add the port to your existing server options. The flag adds the catalog ID automatically. Use `--model avatar=tencent/Joi-C1-Avatar` alongside the port to select an alias.

```sh
oxinfer serve --joi-port 8834 --api-key "$OXINFER_KEY"
```

Post to the normal video endpoint with your oxinfer credentials. Set `OXINFER_URL` to your oxinfer server origin.

```sh
curl -fsS -H "Authorization: Bearer $OXINFER_KEY" "$OXINFER_URL/v1/videos" \
  -F model=tencent/Joi-C1-Avatar -F first_frame=@portrait.png \
  -F audio_input=@speech.wav -F 'prompt=The speaker nods.'
```

Poll `GET /v1/videos/{id}` and fetch `GET /v1/videos/{id}/content` when completed. The service returns one MP4 with embedded sound. It does not supply separate WAV and thumbnail variants. Cancelling stops oxinfer waiting for the result. Work already submitted to Tencent's service may continue on its GPU.

The JSON endpoint and the [MCP](mcp.md) tool `oxinfer_generate_video` accept the same fields. Send `first_frame` and `audio_input` as inline data URLs. Select the alias on the web UI’s Video page or find the configured ID with `oxinfer_models` and poll with `oxinfer_video_jobs`. The prompt is optional. For a silent clip omit the audio and optionally specify `seconds` (CLI `--seconds`, 0.1 to 60, default 5). With speech the service derives the duration from the recording. Keep the combined media under 70 MiB and within the oxinfer request limit (64 MiB by default, including base64).

Only an operator can configure the loopback port. The client cannot select the upstream address, service profile, sample cache or output location. Ordinary inference keys have access to explicitly configured aliases. The service accepts a single GPU job at a time. Use Tencent’s own player for live sessions.

## Faster first setup

If you have already downloaded [Unsloth’s Qwen3-VL Q4_K_M](https://huggingface.co/unsloth/Qwen3-VL-32B-Instruct-GGUF/blob/b9262a359f54dead8e2609f6146e2fc3398fd0d9/Qwen3-VL-32B-Instruct-Q4_K_M.gguf), oxinfer can build the text encoder cache before you run Tencent’s asset preparation. The `hf` feature is required. This conversion uses the CPU and makes no network requests.

Place the pinned 19,762,151,200-byte file at `$JOI_MODEL_ROOT/models/Qwen3-VL-32B-Instruct-Q4_K_M.gguf` and run the following command. Leave room for 50.32 GB of additional files.

```sh
oxinfer --model tencent/Joi-C1-Avatar --joi-cache "$JOI_MODEL_ROOT" --threads 8
```

The converter writes the embedding and the first 50 layers to `models/qwen_text_encoder/llm_layers/`. It checks each SHA-256 against Tencent’s manifest before installing the file. Restart the same command to verify and reuse completed layers. A conflicting file stops conversion and stays untouched. Run Tencent’s `assets prepare` and `assets verify` commands afterward for the other components and GPU checks.

On a Threadripper 9970X pinned to eight logical CPUs, conversion and hashing took 216 seconds, with 47.3 MiB peak resident memory. The embedding and first ten layers took 38 seconds versus 397 seconds for the same subset with Tencent’s Python converter at `cf860e4`. Those eleven files matched byte for byte. All 51 outputs matched the release hashes. These timings include disk I/O on a busy machine.

## Checked locally

On a 16 GB RTX 5080 with Tencent's `h3only352` profile, an original robot portrait
and synthetic speech produced 39 frames at 352×352 and 24 fps with embedded AAC.
Both the CLI and an authenticated MCP job returned playable MP4s. The test followed
the job through the HTTP endpoint, decoded the downloaded clip and deleted the job.

The Rust cache builder converted the full 51 files in 216 seconds on eight CPU cores
with peak resident memory of 47.3 MiB. The embedding and first ten layers took
38 seconds versus 397 seconds in the Python preparation run on the same cores.
Those eleven files were byte-identical. Tencent's full asset verifier accepted
the generated cache. These times depend on storage and host load.
