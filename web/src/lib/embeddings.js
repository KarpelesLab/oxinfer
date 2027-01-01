import { decodeBase64, encodeBase64 } from './binary.js';

export function cosine(a, b) {
  let d = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    d += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return d / Math.sqrt(na * nb || 1);
}

// The query takes one of the 2048 text inputs to /v1/embeddings.
// /v1/rerank counts documents separately from the query.
export const documentLimit = (rerank) => rerank ? 128 : 2047;
export const validCount = (n) => n === '' || (Number.isSafeInteger(n) && n > 0);

// The audio endpoint takes the original clips, each as a chat audio
// part. Request packed floats to keep per-frame replies manageable.
export async function embedAudio(api, model, files, pooling, signal) {
  const input = [];
  for (const f of files) {
    const file_id = await api.files?.input(f, signal);
    if (file_id) {
      input.push({ type: 'input_audio', file_id });
      continue;
    }
    const bytes = await f.arrayBuffer();
    signal.throwIfAborted();
    const format = f.name.match(/\.([a-z0-9]+)$/i)?.[1].toLowerCase();
    input.push({ type: 'input_audio', input_audio: { data: encodeBase64(new Uint8Array(bytes)), format } });
  }
  const request = { model, input, pooling, encoding_format: 'base64' };
  if (api.files?.reference()) request.file_mode = 'reference';
  const response = await api.post('v1/embeddings', request, { signal });
  const items = [...response.data].sort((a, b) => a.index - b.index);
  const results = [];
  for (const { index, embedding, frames, frame_secs } of items) {
    const bytes = embedding?.file_id
      ? new Uint8Array(await api.files.bytes(api.files.remember(embedding, { name: files[index].name + '.f32' }), signal))
      : decodeBase64(embedding);
    const rows = pooling === 'mean' ? 1 : frames;
    const dim = bytes.length / (4 * rows);
    if (!Number.isSafeInteger(dim) || dim <= 0) throw new Error('Invalid audio embedding size.');
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const vector = (row) => Array.from({ length: dim }, (_, i) => view.getFloat32(4 * (row * dim + i), true));
    results.push({ index, name: files[index].name, bytes, frames, frame_secs, rows, dim, vector });
  }
  return results;
}
