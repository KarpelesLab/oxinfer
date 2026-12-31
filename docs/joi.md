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
