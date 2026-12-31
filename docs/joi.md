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

The JSON endpoint and the [MCP](mcp.md) tool `oxinfer_generate_video` accept the same fields. Send `first_frame` and `audio_input` as inline data URLs. Find the configured ID with `oxinfer_models` and poll with `oxinfer_video_jobs`. The prompt is optional. For a silent clip omit the audio and optionally specify `seconds` (CLI `--seconds`, 0.1 to 60, default 5). With speech the service derives the duration from the recording. Keep the combined media under 70 MiB and within the oxinfer request limit (64 MiB by default, including base64).

Only an operator can configure the loopback port. The client cannot select the upstream address, service profile, sample cache or output location. Ordinary inference keys have access to explicitly configured aliases. The service accepts a single GPU job at a time. Use Tencent’s own player for live sessions.
