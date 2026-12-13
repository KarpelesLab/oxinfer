// Fetches model files into the module: from the ATOnline mirror or Hugging Face by repo id, or
// any URL (kept in the browser's Cache Storage so a reload does not download gigabytes again), or
// from a folder the user picks.
import { isHostShard } from './oxinfer.js';

const CACHE = 'oxinfer-models-v1';
const ROOT = '/model';
/// Lists a repo's files with download URLs (presigned, so they change on every listing).
export const MIRROR_API = 'https://ws.atonline.com/_special/rest/AI/Model:get';
/// Host shards are at most this big (one JavaScript allocation each, and offsets that fit the
/// module's 32-bit address space).
const SHARD = 1 << 30;

function isRepo(s) {
  return !s.startsWith('./') && !s.startsWith('../') && /^[\w.-]+\/[\w.-]+$/.test(s);
}

/// "org/name" -> its Hugging Face file URL base; URLs and paths ("./x", "/x") are used as they are.
export function sourceBase(spec) {
  const s = spec.trim().replace(/\/+$/, '');
  if (isRepo(s)) return `https://huggingface.co/${s}/resolve/main`;
  return s;
}

async function fetchJson(base, name) {
  const r = await fetch(`${base}/${name}`);
  if (!r.ok) return null;
  try {
    return await r.json();
  } catch {
    return null;
  }
}

const SMALL = ['config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'];

/// The mirror's listing of `repo` as [{ name, url, size, key }], or null when it does not carry it.
async function mirrorFiles(repo) {
  let r;
  try {
    r = await fetch(`${MIRROR_API}?key=${encodeURIComponent(repo)}`);
  } catch {
    return null;
  }
  if (!r.ok) return null;
  const data = (await r.json())?.data;
  if (!data?.Files) return null;
  const all = new Map(data.Files.map((f) => [f.Filename, f]));
  const names = SMALL.filter((n) => all.has(n));
  if (all.has('model.safetensors')) names.push('model.safetensors');
  else if (all.has('model.safetensors.index.json')) {
    const index = await (await fetch(all.get('model.safetensors.index.json').Url)).json();
    names.push('model.safetensors.index.json', ...new Set(Object.values(index.weight_map)));
  } else return null;
  // Stable cache keys: the download URLs are signed per listing.
  const rev = data.HF_Hash || data.Version || 'main';
  return names.map((name) => {
    const f = all.get(name);
    return { name, url: f.Url, size: Number(f.Size) || 0, key: `https://cache.oxinfer.invalid/${repo}@${rev}/${name}` };
  });
}

/// The files a model folder needs, discovered from its config and index.
export async function listFiles(base) {
  if (!(await fetchJson(base, 'config.json'))) {
    throw new Error(`No config.json at ${base}. Check the repo id or URL.`);
  }
  const files = ['config.json', 'tokenizer.json'];
  if (await fetchJson(base, 'generation_config.json')) files.push('generation_config.json');
  // The chat template decides prompt details (Qwen's reasoning-effort line, for one).
  if (await fetchJson(base, 'tokenizer_config.json')) files.push('tokenizer_config.json');
  if ((await fetch(`${base}/chat_template.jinja`, { method: 'HEAD' }).catch(() => null))?.ok) files.push('chat_template.jinja');
  const index = await fetchJson(base, 'model.safetensors.index.json');
  if (index && index.weight_map) {
    files.push('model.safetensors.index.json', ...new Set(Object.values(index.weight_map)));
  } else {
    files.push('model.safetensors');
  }
  return files;
}

async function openCache() {
  try {
    return typeof caches !== 'undefined' ? await caches.open(CACHE) : null;
  } catch {
    return null;
  }
}

// Fetch delivers decoded bytes. Content-Length can describe the compressed transfer, and a
// cross-origin server need not expose Content-Encoding. Mirror listings give the file size.
function decodedSize(response) {
  const encoding = response.headers.get('content-encoding');
  if (response.type === 'cors' || (encoding && encoding !== 'identity')) return 0;
  return Number(response.headers.get('content-length')) || 0;
}

/// A Response for `url`, from the cache when present; otherwise downloaded into the cache first
/// (written straight to disk, so a multi-GB file never sits in memory twice).
async function cachedResponse(url, onBytes, key = url, expected = 0) {
  let cache = await openCache();
  if (cache) {
    try {
      const hit = await cache.match(key);
      if (hit && (!expected || decodedSize(hit) === expected)) return { response: hit, cached: true };
      if (hit) await cache.delete(key);
    } catch {
      cache = null;
    }
  }

  // Retry a broken transfer once. A storage failure uses the same retry budget but bypasses
  // Cache Storage, so a full disk cannot prevent a direct, streaming load.
  for (let attempt = 0; ; attempt++) {
    let response;
    try {
      response = await fetch(url);
    } catch (error) {
      if (attempt) throw error;
      continue;
    }
    if (!response.ok || response.status === 206 || !response.body) {
      throw new Error(`${url}: HTTP ${response.status}, expected a complete file`);
    }
    if (!cache) return { response, cached: false };

    const size = expected || decodedSize(response);
    const reader = response.body.getReader();
    let got = 0;
    let transferError;
    const counted = new ReadableStream({
      async pull(controller) {
        try {
          const { done, value } = await reader.read();
          if (!done) got += value.byteLength;
          // Reject before closing the stream. Cache.put commits only a completed body.
          if (size && (got > size || (done && got !== size))) {
            throw new Error(`${url}: got ${got} of ${size} bytes`);
          }
          if (done) return controller.close();
          onBytes(got, size);
          controller.enqueue(value);
        } catch (error) {
          transferError = error;
          throw error;
        }
      },
      cancel: () => reader.cancel(),
    });
    try {
      const headers = new Headers(response.headers);
      headers.delete('content-encoding'); // the stored response contains decoded bytes
      if (size) headers.set('content-length', size);
      else headers.delete('content-length');
      await cache.put(key, new Response(counted, { headers }));
      const stored = await cache.match(key);
      if (stored) return { response: stored, cached: false, decoded: got };
      throw new Error(`${url}: cache entry disappeared`);
    } catch (error) {
      await reader.cancel().catch(() => {});
      if (attempt) throw transferError || error;
      if (!transferError) cache = null;
    }
  }
}

async function readInto(g, name, size, stream, onBytes, host = isHostShard(name)) {
  const path = `${ROOT}/${name}`;
  const reader = stream.getReader();
  let writer;
  try {
    const bytes = host ? new Uint8Array(size) : null;
    if (!host) writer = g.putFileStream(path, size);
    let off = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (off + value.byteLength > size) throw new Error(`${name}: more than ${size} bytes`);
      if (host) bytes.set(value, off);
      else writer.write(value);
      off += value.byteLength;
      onBytes(off);
    }
    if (off !== size) throw new Error(`${name}: got ${off} of ${size} bytes`);
    if (host) g.putHostFile(path, bytes);
    else writer.done();
  } catch (error) {
    writer?.abort?.();
    await reader.cancel().catch(() => {});
    throw error;
  } finally {
    reader.releaseLock();
  }
}

// Keep known-size weights streaming. For an unknown decoded size, let the browser spool the file
// to a Blob before reserving its final buffer in the module or host.
async function readResponse(g, name, response, size, report, host = isHostShard(name)) {
  let stream = response.body;
  if (!size || !stream) {
    const blob = await response.blob();
    size = blob.size;
    stream = blob.stream();
  }
  await readInto(g, name, size, stream, (got) => report(got, size), host);
  return size;
}

/// Reads one MLX safetensors file (any size) as host shards of at most SHARD bytes, split at tensor
/// boundaries, each with its own header (offsets rebased, data 16-byte aligned). Returns the
/// tensor -> shard map for the index that replaces the original file names, and bytes read.
async function readMlxSharded(g, name, stream, onBytes) {
  const reader = stream.getReader();
  let pending = new Uint8Array(0);
  let got = 0;
  const next = async () => {
    const { done, value } = await reader.read();
    if (done) return false;
    got += value.byteLength;
    onBytes(got);
    const p = new Uint8Array(pending.byteLength + value.byteLength);
    p.set(pending);
    p.set(value, pending.byteLength);
    pending = p;
    return true;
  };
  while (pending.byteLength < 8) if (!(await next())) throw new Error(`${name}: truncated`);
  const n = Number(new DataView(pending.buffer).getBigUint64(0, true));
  while (pending.byteLength < 8 + n) if (!(await next())) throw new Error(`${name}: truncated header`);
  const header = JSON.parse(new TextDecoder().decode(pending.subarray(8, 8 + n)));
  const meta = header.__metadata__;
  const tensors = Object.entries(header)
    .filter(([k]) => k !== '__metadata__')
    .sort((a, b) => a[1].data_offsets[0] - b[1].data_offsets[0]);
  // Plan: consecutive tensors per shard, [start, end) in the original data section.
  const shards = [];
  for (const [k, t] of tensors) {
    const [a, b] = t.data_offsets;
    const cur = shards[shards.length - 1];
    if (cur && b - cur.start <= SHARD) {
      cur.names.push(k);
      cur.end = b;
    } else shards.push({ start: a, end: b, names: [k] });
  }
  const enc = new TextEncoder();
  const stem = name.replace(/\.safetensors$/, '');
  for (const [i, sh] of shards.entries()) {
    const h = {};
    if (meta) h.__metadata__ = meta;
    for (const k of sh.names) {
      const t = header[k];
      h[k] = { dtype: t.dtype, shape: t.shape, data_offsets: [t.data_offsets[0] - sh.start, t.data_offsets[1] - sh.start] };
    }
    let json = JSON.stringify(h);
    json += ' '.repeat((16 - ((8 + enc.encode(json).byteLength) % 16)) % 16);
    const hb = enc.encode(json);
    sh.file = `${stem}-oxinfer-${String(i + 1).padStart(3, '0')}.safetensors`;
    sh.base = 8 + hb.byteLength;
    sh.bytes = new Uint8Array(sh.base + (sh.end - sh.start));
    new DataView(sh.bytes.buffer).setBigUint64(0, BigInt(hb.byteLength), true);
    sh.bytes.set(hb, 8);
  }
  // Route the data section into the shards as it streams in.
  let pos = 0; // offset in the original data section of pending[8 + n]
  let si = 0;
  const route = (chunk) => {
    let off = 0;
    while (off < chunk.byteLength && si < shards.length) {
      const sh = shards[si];
      if (pos + off >= sh.end) {
        si++;
        continue;
      }
      const from = Math.max(pos + off, sh.start);
      const len = Math.min(chunk.byteLength - (from - pos), sh.end - from);
      if (len <= 0) {
        off = chunk.byteLength;
        break;
      }
      sh.bytes.set(chunk.subarray(from - pos, from - pos + len), sh.base + (from - sh.start));
      off = from - pos + len;
    }
    pos += chunk.byteLength;
  };
  route(pending.subarray(8 + n));
  pending = null;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    got += value.byteLength;
    onBytes(got);
    route(value);
  }
  const weightMap = {};
  for (const sh of shards) {
    if (pos < sh.end) throw new Error(`${name}: got ${pos} of ${sh.end} data bytes`);
    g.putHostFile(`${ROOT}/${sh.file}`, sh.bytes);
    for (const k of sh.names) weightMap[k] = sh.file;
  }
  return { weightMap, got };
}

/// Downloads (or reuses) every file of a model into the module: `spec` is a repo id (the mirror
/// when it carries it, else Hugging Face), a URL or a path ("./x", "/x").
/// `progress({ file, index, count, got, size, phase })`, phase: 'download' | 'read'.
export async function loadModel(g, spec, progress) {
  const s = spec.trim().replace(/\/+$/, '');
  let files = isRepo(s) ? await mirrorFiles(s) : null;
  if (!files) {
    const base = sourceBase(s);
    files = (await listFiles(base)).map((name) => ({ name, url: `${base}/${name}`, size: 0, key: `${base}/${name}` }));
  }
  let total = 0;
  let mlx = false;
  const weightMap = {};
  for (const [index, f] of files.entries()) {
    const { name } = f;
    const report = (phase, known) => (got, size = known) => progress({ file: name, index, count: files.length, got, size, phase });
    if (mlx && name === 'model.safetensors.index.json') continue; // replaced below
    const { response, decoded } = await cachedResponse(f.url, report('download', f.size), f.key, f.size);
    const size = f.size || decoded || decodedSize(response);
    if (name === 'config.json') {
      const config = await response.blob();
      try {
        // MLX checkpoints say how they are quantized; their weights are resharded below.
        mlx = !!JSON.parse(await config.text()).quantization;
      } catch {
        /* not JSON: the loader reports it */
      }
      await readInto(g, name, size || config.size, config.stream(), report('read', size || config.size));
      total += config.size;
    } else if (mlx && name.endsWith('.safetensors')) {
      const shards = await readMlxSharded(g, name, response.body, report('read', size));
      Object.assign(weightMap, shards.weightMap);
      total += shards.got;
    } else {
      total += await readResponse(g, name, response, size, report('read', size));
    }
  }
  if (mlx) g.putFile(`${ROOT}/model.safetensors.index.json`, new TextEncoder().encode(JSON.stringify({ metadata: {}, weight_map: weightMap })));
  return total;
}

/// Downloads (or reuses) every file of the model at URL `base` into the module.
export async function loadFromUrl(g, base, progress) {
  return loadModel(g, base, progress);
}

const WANTED = /^(config\.json|generation_config\.json|tokenizer\.json|tokenizer_config\.json|chat_template\.jinja|model\.safetensors\.index\.json|.*\.safetensors)$/;

/// Reads a folder picked with <input webkitdirectory> into the module.
export async function loadFromFolder(g, fileList, progress) {
  // The picker also returns every file in draft, adapter and other subdirectories.
  const files = [];
  const names = new Set();
  let root;
  for (const f of fileList) {
    const parts = (f.webkitRelativePath || f.name).split('/');
    if (parts.length > 2 || !WANTED.test(f.name)) continue;
    const folder = parts.length === 2 ? parts[0] : '';
    root ??= folder;
    if (folder !== root || names.has(f.name)) throw new Error(`Ambiguous model folder at ${f.name}. Select a single model folder.`);
    files.push(f);
    names.add(f.name);
  }
  const config = files.find((f) => f.name === 'config.json');
  if (!config) throw new Error('That folder has no config.json, so it is not a model folder.');
  let mlx = false;
  try {
    mlx = !!JSON.parse(await config.text()).quantization;
  } catch {
    /* the loader reports a bad config */
  }
  let total = 0;
  const weightMap = {};
  for (const [index, f] of files.entries()) {
    const report = (got) => progress({ file: f.name, index, count: files.length, got, size: f.size, phase: 'read' });
    if (mlx && f.name === 'model.safetensors.index.json') continue;
    if (mlx && f.name.endsWith('.safetensors')) Object.assign(weightMap, (await readMlxSharded(g, f.name, f.stream(), report)).weightMap);
    else await readInto(g, f.name, f.size, f.stream(), report);
    total += f.size;
  }
  if (mlx) g.putFile(`${ROOT}/model.safetensors.index.json`, new TextEncoder().encode(JSON.stringify({ metadata: {}, weight_map: weightMap })));
  return total;
}

/// Bytes this site keeps in Cache Storage, and a way to drop them.
export async function cachedBytes() {
  try {
    const est = await navigator.storage?.estimate?.();
    return est?.usageDetails?.caches ?? est?.usage ?? 0;
  } catch {
    return 0;
  }
}

export async function clearCache() {
  if (typeof caches !== 'undefined') await caches.delete(CACHE);
}

// ---- diffusers pipelines (image generation) ------------------------------------------------------

const DIFFUSERS_SMALL = [
  'model_index.json',
  'scheduler/scheduler_config.json',
  'text_encoder/config.json',
  'tokenizer/vocab.json',
  'tokenizer/merges.txt',
  'tokenizer/tokenizer_config.json',
  'unet/config.json',
  'vae/config.json',
];
const DIFFUSERS_WEIGHTS = [
  ['text_encoder/model.fp16.safetensors', 'text_encoder/model.safetensors'],
  ['unet/diffusion_pytorch_model.fp16.safetensors', 'unet/diffusion_pytorch_model.safetensors'],
  ['vae/diffusion_pytorch_model.fp16.safetensors', 'vae/diffusion_pytorch_model.safetensors'],
];

/// True when `base` serves a diffusers pipeline (it has model_index.json).
export async function isDiffusers(base) {
  return !!(await fetchJson(base, 'model_index.json'));
}

/// Downloads (or reuses) a Stable Diffusion pipeline. Weights stay in JavaScript memory (the
/// module converts them tensor by tensor), configs and the tokenizer go into module memory.
export async function loadDiffusersFromUrl(g, base, progress) {
  const count = DIFFUSERS_SMALL.length + DIFFUSERS_WEIGHTS.length;
  let index = 0;
  for (const name of DIFFUSERS_SMALL) {
    const { response } = await cachedResponse(`${base}/${name}`, () => {});
    const bytes = new Uint8Array(await response.arrayBuffer());
    g.putFile(`${ROOT}/${name}`, bytes);
    progress({ file: name, index: index++, count, got: bytes.byteLength, size: bytes.byteLength, phase: 'read' });
  }
  for (const choices of DIFFUSERS_WEIGHTS) {
    let done = false;
    for (const name of choices) {
      let response, decoded;
      try {
        ({ response, decoded } = await cachedResponse(`${base}/${name}`, (got, size) => progress({ file: name, index, count, got, size, phase: 'download' })));
      } catch {
        continue; // try the other variant
      }
      const report = (got, size) => progress({ file: name, index, count, got, size, phase: 'read' });
      await readResponse(g, name, response, decoded || decodedSize(response), report, true);
      done = true;
      break;
    }
    if (!done) throw new Error(`${base}: none of ${choices.join(', ')} could be downloaded`);
    index++;
  }
}

/// "org/name/file.safetensors" (on Hugging Face) or a URL, with an optional ":SCALE" suffix ->
/// { url, scale, name }.
export function loraSource(spec) {
  let s = spec.trim();
  let scale = 1;
  const m = s.match(/^(.*\.safetensors):(-?\d*\.?\d+)$/);
  if (m) {
    s = m[1];
    scale = Number(m[2]);
  }
  if (!/\.safetensors$/.test(s)) throw new Error(`${spec}: a LoRA is a .safetensors file (org/name/file.safetensors or a URL)`);
  const hf = s.match(/^([\w.-]+\/[\w.-]+)\/(.+)$/);
  const url = /^(https?:|\.?\/)/.test(s) || !hf ? s : `https://huggingface.co/${hf[1]}/resolve/main/${hf[2]}`;
  return { url, scale, name: s.split('/').pop() };
}

/// Downloads (or reuses) LoRA files into the module's filesystem as host files; resolves to the
/// [{ path, scale }] list `sdLoad` takes.
export async function loadLoras(g, specs, progress) {
  const out = [];
  for (const [index, spec] of specs.entries()) {
    const { url, scale, name } = loraSource(spec);
    const file = `lora/${index}-${name}`;
    const { response } = await cachedResponse(url, (got, size) => progress({ file: name, index, count: specs.length, got, size, phase: 'download' }));
    const bytes = new Uint8Array(await response.arrayBuffer());
    g.putHostFile(`${ROOT}/${file}`, bytes);
    progress({ file: name, index, count: specs.length, got: bytes.byteLength, size: bytes.byteLength, phase: 'read' });
    out.push({ path: `${ROOT}/${file}`, scale });
  }
  return out;
}

/// Reads a diffusers folder picked with <input webkitdirectory>, keeping its subfolders.
export async function loadDiffusersFromFolder(g, fileList, progress) {
  const files = [...fileList];
  const rel = (f) => (f.webkitRelativePath || f.name).split('/').slice(1).join('/');
  if (!files.some((f) => rel(f) === 'model_index.json')) throw new Error('That folder has no model_index.json, so it is not a diffusers pipeline.');
  const wanted = files.filter((f) => /^(model_index\.json|scheduler\/.*\.json|tokenizer\/.*|(text_encoder|unet|vae)\/.*\.(json|safetensors))$/.test(rel(f)));
  for (const [index, f] of wanted.entries()) {
    const name = rel(f);
    if (name.endsWith('.safetensors')) {
      await readInto(g, name, f.size, f.stream(), (got) => progress({ file: name, index, count: wanted.length, got, size: f.size, phase: 'read' }), true);
    } else {
      g.putFile(`${ROOT}/${name}`, new Uint8Array(await f.arrayBuffer()));
    }
  }
}
