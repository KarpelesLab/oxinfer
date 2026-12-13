import assert from 'node:assert/strict';
import { loadFromFolder, loadModel, readMlxSharded } from '../src/lib/loader.js';

const encode = (obj) => new TextEncoder().encode(JSON.stringify(obj));
const meta = { format: 'mlx' };
const tensor = (a, b) => ({ dtype: 'U8', shape: [b - a], data_offsets: [a, b] });
const header = { __metadata__: meta, 'δ': tensor(128, 192), b: tensor(64, 128), a: tensor(0, 64) };
const data = Uint8Array.from({ length: 192 }, (_, i) => i);
function pack(h, bytes = data) {
  const json = encode(h);
  const file = new Uint8Array(8 + json.length + bytes.length);
  new DataView(file.buffer).setBigUint64(0, BigInt(json.length), true);
  file.set(json, 8);
  file.set(bytes, 8 + json.length);
  return file;
}
const full = pack(header);
const files = new Map();
const g = {
  putHostFile: (path, bytes) => files.set(path, bytes),
  putFile: (path, bytes) => files.set(path, bytes),
  putFileStream: () => ({ write() {}, done() {} }),
};
const noop = () => {};
function read(file, step, limit = 224) {
  files.clear();
  let pos = 0;
  const stream = new ReadableStream({
    pull(controller) {
      if (pos >= file.length) return controller.close();
      controller.enqueue(file.subarray(pos, pos + step));
      pos += step;
    },
  });
  return readMlxSharded(g, 'model.safetensors', stream, noop, { limit });
}

for (const step of [1, 7, 64, 1024]) {
  const { weightMap, got } = await read(full, step);
  assert.equal(got, full.length);
  assert.equal(files.size, 3); // data alone fits the cap, the headers require a split
  for (const [i, name] of ['a', 'b', 'δ'].entries()) {
    const file = files.get('/model/' + weightMap[name]);
    assert.ok(file.length <= 224);
    const base = 8 + Number(new DataView(file.buffer).getBigUint64(0, true));
    assert.equal(base % 16, 0);
    const h = JSON.parse(new TextDecoder().decode(file.subarray(8, base)));
    assert.deepEqual(h.__metadata__, meta);
    assert.deepEqual(h[name], tensor(0, 64));
    assert.deepEqual(file.subarray(base), data.subarray(i * 64, (i + 1) * 64));
  }
}

for (const [file, err] of [
  [full.slice(0, 7), /truncated header/],
  [full.slice(0, 30), /truncated header/],
  [full.slice(0, -1), /truncated tensor/],
  [new Uint8Array([...full, 0]), /unexpected data/],
  [new Uint8Array(8).fill(255), /invalid header length/],
  [pack({ ...header, a: tensor(0, 20) }), /non-contiguous/],
  [pack({ ...header, a: tensor(0, 79) }), /non-contiguous/],
  [pack({ ...header, a: tensor(3, 1) }), /invalid data offsets/],
  [pack({ ...header, a: tensor(0, 2 ** 53) }), /invalid data offsets/],
  [pack({ a: tensor(0, 160) }), /cannot fit/],
]) {
  await assert.rejects(read(file, 11), err);
  assert.equal(files.size, 0);
}

const config = encode({ quantization: { bits: 4 } });
await loadFromFolder(g, [new File([full], 'model.safetensors'), new File([config], 'config.json')], noop);
const index = JSON.parse(new TextDecoder().decode(files.get('/model/model.safetensors.index.json')));
assert.equal(index.weight_map.a, 'model-oxinfer-001.safetensors');
assert.equal(index.weight_map.b, index.weight_map.a);
assert.equal(index.weight_map['δ'], index.weight_map.a);

// A chunked response has no advertised length. Evict the incomplete entry on a parse error.
const entries = new Map();
globalThis.caches = { open: async () => ({
  async match(key) { return entries.get(key)?.clone(); },
  async delete(key) { entries.delete(key); },
  async put(key, response) { entries.set(key, new Response(await response.arrayBuffer())); },
}) };
let attempts = 0;
globalThis.fetch = async (url) => {
  if (url === './mlx/config.json') return new Response(config);
  if (url === './mlx/tokenizer.json') return new Response('{}');
  if (url === './mlx/model.safetensors') return new Response(++attempts === 1 ? full.slice(0, -1) : full);
  return new Response(null, { status: 404 });
};
files.clear();
await assert.rejects(loadModel(g, './mlx', noop), /header implies/);
assert.equal(entries.has('./mlx/model.safetensors'), false);
assert.equal(files.size, 0);
await loadModel(g, './mlx', noop);
await loadModel(g, './mlx', noop);
assert.equal(attempts, 2);
assert.ok(files.has('/model/model-oxinfer-001.safetensors'));
console.log('MLX streaming and shard checks passed');
