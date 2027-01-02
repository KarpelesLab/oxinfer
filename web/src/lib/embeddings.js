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

// Structured documents may have arbitrary metadata. The caller extracts
// text before submitting unless the user asks to include those documents.
export function readDocuments(raw, format, rerank) {
  const lines = () => raw.split('\n').map(s => s.trim()).filter(Boolean);
  if (format === 'lines') return lines();
  if (!raw.trim()) return [];
  let docs;
  if (format === 'jsonl') {
    docs = lines().map((line, i) => {
      try { return JSON.parse(line); }
      catch { throw new Error(`Invalid JSON in document ${i + 1}.`); }
    });
  } else {
    try { docs = JSON.parse(raw); }
    catch { throw new Error('Enter a JSON array of documents.'); }
    if (!Array.isArray(docs)) throw new Error('Enter a JSON array of documents.');
    if (!rerank && typeof docs[0] === 'number') docs = [docs];
  }
  for (const [i, doc] of docs.entries()) {
    if (Array.isArray(doc) && !rerank) {
      if (!doc.length || !doc.every(n => Number.isInteger(n) && n >= 0 && n <= 0xffffffff)) {
        throw new Error(`Document ${i + 1} needs token IDs between 0 and 4294967295.`);
      }
    } else {
      const text = typeof doc === 'string' ? doc : doc?.text;
      if (typeof text !== 'string' || !text.trim()) throw new Error(`Document ${i + 1} needs text or an object with a text field.`);
    }
  }
  return docs;
}

export function documentText(doc) {
  return Array.isArray(doc) || typeof doc === 'string' ? doc : doc.text;
}

// Compact responses pack little-endian float32 values. Leave the original
// response intact for download. Only the dense vectors are needed to search.
export function denseVectors(response, count) {
  const data = [...response.data].sort((a, b) => a.index - b.index);
  if (data.length !== count) throw new Error(`Expected ${count} embeddings, received ${data.length}.`);
  let width = 0;
  return data.map(({ index, embedding }, i) => {
    if (index !== i) throw new Error('Unexpected embedding index.');
    let vector = embedding;
    if (typeof embedding === 'string') {
      const bytes = decodeBase64(embedding);
      if (bytes.length % 4) throw new Error('Incomplete float32 embedding.');
      const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      vector = new Float32Array(bytes.length / 4);
      for (let j = 0; j < vector.length; j++) vector[j] = view.getFloat32(j * 4, true);
    } else if (!Array.isArray(vector)) {
      throw new Error('Expected an embedding vector.');
    }
    if (!vector.length || (width && width !== vector.length)) throw new Error('Inconsistent embedding dimensions.');
    if (!vector.every(Number.isFinite)) throw new Error('Invalid embedding value.');
    width = vector.length;
    return vector;
  });
}

// Dense vectors in input order. Include the query first for a similarity
// search. Specify byte order so the file can be read on any architecture.
export function packDense(vectors) {
  const width = vectors[0].length;
  const bytes = new Uint8Array(vectors.length * width * 4);
  const view = new DataView(bytes.buffer);
  for (let row = 0; row < vectors.length; row++) {
    const vector = vectors[row];
    for (let col = 0; col < width; col++) view.setFloat32((row * width + col) * 4, vector[col], true);
  }
  return bytes;
}

// Keep one dense document set, excluding the original query. The items
// share storage with the response for exact JSON export across searches.
// Count packed strings and decoded vectors, or the numeric array once.
export function documentVectors(response, vectors, limit = 32 * 1024 * 1024) {
  const items = response.data.filter(item => item.index > 0).sort((a, b) => a.index - b.index);
  let bytes = 0;
  for (const item of items) {
    if (item.sparse || item.colbert) return null;
    bytes += typeof item.embedding === 'string'
      ? item.embedding.length * 2 + vectors[item.index].byteLength
      : item.embedding.length * 8;
    if (bytes > limit) return null;
  }
  return { items, vectors: vectors.slice(1), model: response.model };
}
