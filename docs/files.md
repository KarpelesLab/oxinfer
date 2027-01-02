# Temporary files

Use a file ID to pass an attachment to a model or reuse an output without
putting base64 in a conversation. The [web UI](web.md), [MCP](mcp.md#transfer-media-without-putting-bytes-in-the-conversation)
and HTTP API share the same files when they use the same credentials.
Inline responses remain the API default.

## Upload, edit and download

This example uses `curl` and `jq`. Set `OXINFER_API_KEY` to your key and
`EDITOR_MODEL` to a served model ID that supports image edits. Use an
origin without `/v1` for `base`. Use HTTPS outside a trusted local network.

```sh
base=http://127.0.0.1:8080
auth="Authorization: Bearer $OXINFER_API_KEY"
pending=$(curl -fsS -H "$auth" -H 'Content-Type: application/json' \
  -d '{"filename":"input.png","content_type":"image/png"}' "$base/v1/files")

# A different process can transfer the bytes with just this short-lived URL.
upload=$(printf '%s' "$pending" | jq -er .upload_url)
ready=$(curl -fsS -H 'Content-Type: image/png' --upload-file input.png "$base$upload")
id=$(printf '%s' "$ready" | jq -er .file_id)

result=$(jq -n --arg id "$id" --arg model "$EDITOR_MODEL" \
  '{model:$model,image:$id,prompt:"Make the sky pink",file_mode:"reference"}' |
  curl -fsS -H "$auth" -H 'Content-Type: application/json' --data-binary @- \
    "$base/v1/images/edits")
download=$(printf '%s' "$result" | jq -er '.data[0].download_url')
curl -fsS "$base$download" -o output.png

# The output has its own file_id and remains usable after deleting the input.
curl -fsS -X DELETE -H "$auth" "$base/v1/files/$id"
```

For direct uploads you can replace the first two requests with
`curl -fsS -H "$auth" -F file=@input.png "$base/v1/files"`.
For MCP, call `oxinfer_create_file` and have the harness perform the
HTTP PUT. The tool result and the PUT response have the same `file_id`.

## Operations

| Method and path | Authorization | Result |
|---|---|---|
| `POST /v1/files` with JSON | Owner | Reserve an upload with `filename`, `content_type` and optional exact positive `bytes` |
| `POST /v1/files` with multipart form data | Owner | Store one nonempty `file` and return a ready descriptor |
| `PUT /v1/files/{id}/content?expires=…&sig=…` | Signed upload URL | Store the raw body once. Another successful write is impossible |
| `GET /v1/files/{id}` | Owner | Check status and obtain a fresh URL without extending the file lifetime |
| `GET /v1/files/{id}/content` | Owner or signed download URL | Download the original bytes |
| `DELETE /v1/files/{id}` | Owner | Delete a pending or ready file and invalidate its URLs |

Owner operations use the API key that created the file, including user
keys, or the server's trusted local access. A different key receives
HTTP 404, including an administrator key. The ID alone grants no access.
An anonymous remote session cannot reserve or reuse files.

A descriptor includes `id`, `file_id`, `filename`, `content_type`,
`bytes`, `status`, `expires_at` and `url_expires_at`. Times are Unix
seconds. Pending files have an `upload_url`, ready files a `download_url`.
The upload size can be unknown until PUT completes. Use the descriptor's
`content_type` as the media type. Browser downloads of other file types
may use `application/octet-stream`.

**Treat each signed URL as a secret.** Anyone who has it can perform
that one method on that file until it expires. Omit credentials on these
requests. Keep the query intact, avoid logging it and resolve the path
against your configured oxinfer origin. Both URL types last up to five
minutes. A failed length check leaves the upload pending. After a lost
PUT response, check the file status before trying to upload again.

## Using files in inference

Use the returned ID as a string or `{"file_id":"file-…"}` in a media
field. A multipart client can send the ID as a plain text field with
the same name as the usual binary part. Prompts, arbitrary JSON, tool
arguments and assistant history never trigger file retrieval.

| Input | Examples |
|---|---|
| Chat and Responses | `{"type":"image_url","image_url":{"url":"file-…"}}`, `{"type":"input_image","file_id":"file-…"}`, `{"type":"input_file","file_id":"file-…"}` |
| Chat or audio embeddings | `{"type":"input_audio","input_audio":{"file_id":"file-…","format":"wav"}}` |
| Messages | `{"type":"image","source":{"type":"url","url":"file-…"}}` |
| [3D export](hunyuan-world.md#export-a-3d-scene-over-http) | `image`, `depth_map`, `foreground_masks` and `sky_mask` |
| Generation and editing | `image`, `images`, `mask`, `control_image` where supported |
| Speech and voice chat | `voice_reference` or `audio.voice_reference` for a supported voice model |
| Transcription, translation, isolation, segmentation, depth, OCR | `file` or a top-level `file_id`. Transcription and translation accept JSON with a file ID or multipart |
| Video jobs | `first_frame`, `last_frame`, `input_reference`, `references`, `audio_input`, `video_input`, `video_conditioning`, `conditioning_attention_mask`, `dubit` according to pipeline |
| [SkyCUA](skycua.md) | `image` and each entry in `history_frames` |
| Decisions | `images`, Clef-2 `videos`, JEV/GEV `attachments.images` or image parts in the `state` array |

To receive file references, set `file_mode` to `reference` in the JSON
body, multipart form or query. The setting applies to this response only.
Text, usage, seeds and other metadata remain available. Use `inline` for
the usual response format. The server never silently switches modes when
storage is full.

| Output | Where to find the file |
|---|---|
| Binary audio, video, depth, 3D scene or image | Top-level descriptor |
| Images, layers and batch speech | Each `data[]` entry has `file_id` and `download_url`. Streamed images retain progress and deliver the file in the completed event |
| Spoken chat | `choices[].message.audio` retains its audio ID and gains a separate `file_id`. Streamed speech accumulates PCM until the final audio event |
| Segmentation, depth and isolation JSON | Descriptors replace `instances[].mask`, `png`, `png16`, `depth`, `voice` or `background` as applicable |
| Base64 embeddings | A descriptor replaces the encoded `embedding`. Numeric vectors are unchanged |
| Finished video | Request `GET /v1/videos/{job}/content?variant=video&file_mode=reference`, or choose `audio` or `thumbnail` |

For a [background media job](server.md#background-media-jobs), omit
`file_mode` and use the same file IDs as for a synchronous request.
The gateway resolves input references before it accepts the job.
Poll its `status_url` to get the output file descriptors in `result`.
An [HTTPS callback](server.md#https-job-callbacks) sends the job ID and
status without including signed URLs. Short transcripts and OCR pages
are available directly in `result`. Encoded documents larger than 512 KiB
use a single file, with the original JSON, text, Markdown, SRT or VTT bytes.

## Lifetime, size and clusters

Each server keeps at most 256 files and 256 MiB of contents in memory,
with up to 32 pending uploads per owner. Files expire 30 minutes after
reservation or generation, or earlier on deletion or server restart.
Download anything you need to keep. Existing signed URLs remain valid
until deletion or expiry even if you change credentials.

Uploads are limited to the smaller of 256 MiB and the request body
limit (64 MiB by default). A request may use up to 64 references.
The complete request must also fit after the gateway resolves them.
Allow for base64 expansion in JSON and form headers in multipart.
When a multipart request needs a new body, the gateway checks its size
before copying the attachments into one allocation. An ordinary upload
without references, job options or a file mode keeps its original body.
`oxinfer_system` reports the limits in `temporary_files`.
HTTP 409 indicates an unfinished upload or an already completed PUT,
413 a size limit, and 507 a full store. Delete unused files to free space.

In a [cluster](cluster.md#temporary-files-between-members) the server
that created the file retains it. Use a reachable cluster member as the
gateway even if you cannot reach the storage member. If that member goes
offline the bytes are unavailable. The cluster does not replicate them.
