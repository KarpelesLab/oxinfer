// Cache Storage can be missing, full or populated by a previous browser build.
import assert from 'node:assert/strict';
import { cacheJobFraction, cacheJobRunning, fmtWeights, verificationLine } from '../src/lib/native.js';
import { MIRROR_API, loadModel, sourceBase } from '../src/lib/loader.js';
import { Oxinfer } from '../src/lib/oxinfer.js';

assert.equal(sourceBase('./tiny/'), './tiny');
assert.equal(sourceBase('../tiny'), '../tiny');
assert.equal(sourceBase('org/tiny'), 'https://huggingface.co/org/tiny/resolve/main');

assert.equal(fmtWeights(16358746144), '16.36 GB');
assert.equal(fmtWeights(15686273120), '15.69 GB');
assert.equal(fmtWeights(4500000), '5 MB');
assert.equal(fmtWeights(null), '?');

const entries = new Map();
const cache = {
  async match(key) { return entries.get(key)?.clone(); },
  async delete(key) { entries.delete(key); },
  async put(key, response) {
    const bytes = await response.arrayBuffer();
    entries.set(key, new Response(bytes, { headers: response.headers }));
  },
};
const key = 'https://cache.oxinfer.invalid/org/tiny@abc/model.safetensors';
const config = '{"model_type":"qwen3"}';
const weights = '123456';
let attempts = 0;
let transfer;
globalThis.fetch = async (url) => {
  if (url.startsWith(MIRROR_API)) {
    const Files = [['config.json', config], ['model.safetensors', weights]]
      .map(([Filename, body]) => ({ Filename, Size: body.length, Url: `https://mirror/${Filename}?signed=${attempts}` }));
    return Response.json({ data: { Files, HF_Hash: 'abc' } });
  }
  if (url.startsWith('https://mirror/config.json?')) return new Response(config);
  assert.ok(url.startsWith('https://mirror/model.safetensors?'));
  return transfer(++attempts);
};

// Exercise the real file writer, tracking every allocation handed to the module or freed.
const g = new Oxinfer();
g.memory = new WebAssembly.Memory({ initial: 1 });
const live = new Map();
const files = new Map();
let next = 8;
g.ex = {
  web_alloc(n) {
    const p = next;
    next += n;
    live.set(p, n);
    return p;
  },
  web_free(p, n) {
    assert.equal(live.get(p), n);
    live.delete(p);
  },
  web_put_file(pp, pn, p, n) {
    assert.equal(live.get(p), n);
    files.set(g.str(pp, pn), g.str(p, n));
    live.delete(p);
  },
};
const load = () => loadModel(g, 'org/tiny', () => {});
const good = () => new Response(weights, { headers: { 'content-encoding': 'gzip', 'content-length': 32 } });
const broken = () => new Response(new ReadableStream({
  pull(controller) { controller.error(new Error('network interrupted')); },
}));

for (const fail of [() => new Response('short'), () => new Response('too long'), broken,
  () => { throw new TypeError('connection failed'); }]) {
  globalThis.caches = { open: async () => cache };
  entries.set(key, new Response('stale')); // old incomplete entry, no decoded length
  attempts = 0;
  transfer = (attempt) => attempt === 1 ? fail() : good();
  for (let pass = 0; pass < 2; pass++) {
    files.clear();
    assert.equal(await load(), config.length + weights.length);
    assert.equal(files.get('/model/model.safetensors'), weights);
    assert.equal(attempts, 2);
    assert.equal(live.size, 0);
  }
  assert.equal(entries.get(key).headers.get('content-length'), String(weights.length));
  assert.equal(entries.get(key).headers.get('content-encoding'), null);
}
entries.clear();
transfer = () => new Response('short');
attempts = 0;
await assert.rejects(load(), /got 5 of 6/);
assert.equal(attempts, 2);
assert.equal(entries.has(key), false);
transfer = () => new Response('part', { status: 206 });
await assert.rejects(load(), /HTTP 206/);

for (const unavailable of [
  { async put() { throw new Error('quota'); } },
  { async match() { throw new Error('denied'); } },
]) {
  globalThis.caches = { open: async () => ({ ...cache, ...unavailable }) };
  transfer = good;
  assert.equal(await load(), config.length + weights.length);
}

delete globalThis.caches;
for (const fail of [broken, () => new Response('short'), () => new Response('too long')]) {
  files.clear();
  transfer = fail;
  await assert.rejects(load(), /network interrupted|got 5 of 6|more than 6/);
  assert.equal(files.has('/model/model.safetensors'), false);
  assert.equal(live.size, 0);
}
const writer = g.putFileStream('partial', 12);
assert.throws(() => writer.done(), /got 0 of 12/);
writer.abort();
writer.abort();
assert.throws(() => writer.write(new Uint8Array(1)), /closed/);
assert.equal(live.size, 0);
assert.throws(() => g.putFileStream('oversize', 2 ** 32), /invalid file size/);
console.log('Model retry and cache checks passed');

// Native file checks have a count before they know the byte total.
// A finished check can include both verified and mismatched files.
const check = { operation: 'verify', status: 'verifying', index: 2, count: 4, file: 'b', files: [{ name: 'b', done: 10, total: 20 }] };
assert.equal(cacheJobRunning(check), true);
assert.equal(cacheJobFraction(check), 0.375);
assert.match(verificationLine(check), /2 of 4/);
const result = { ...check, status: 'done', verification: { wrong: 1, missing: 2, recorded: 10, no_hash: 3, checked: 7 } };
assert.equal(cacheJobRunning(result), false);
assert.equal(cacheJobFraction(result), 1);
assert.match(verificationLine(result), /7 checked now.*10 verified earlier.*1 mismatched.*3 without a checksum.*2 missing/);
assert.equal(cacheJobFraction({ done: 20, total: 40 }), 0.5);
assert.equal(cacheJobRunning({ status: 'cancelled' }), false);
