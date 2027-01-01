// Invoked by cargo test --lib wasm_switchable_loras -- --ignored after npm run wasm.
// The native test generates the tiny diffusers model and adapters in a scratch folder.
import assert from 'node:assert/strict';
import { readFile, readdir } from 'node:fs/promises';
import { join, sep } from 'node:path';
import { Oxinfer, WebGpuHost, hasJspi } from '../src/lib/oxinfer.js';
import { loadDiffusersFromFolder } from '../src/lib/loader.js';

const root = process.argv[2];
const bytes = await readFile(new URL('../public/oxinfer.wasm', import.meta.url));
const files = [];
for (const entry of await readdir(join(root, 'model'), { recursive: true, withFileTypes: true })) {
  if (!entry.isFile()) continue;
  const path = join(entry.parentPath, entry.name);
  const webkitRelativePath = path.slice(root.length + 1).split(sep).join('/');
  files.push(Object.assign(new File([await readFile(path)], entry.name), { webkitRelativePath }));
}
const adapters = ['ink', 'wide'].map((id) => ({ id, path: id + '.safetensors' }));
async function create(gpu = null) {
  const g = await Oxinfer.create(bytes, { gpu, log() {} });
  await loadDiffusersFromFolder(g, files, () => {});
  for (const { path } of adapters) g.putHostFile(path, await readFile(join(root, path)));
  return g;
}

const params = { prompt: 'green pines', steps: 1, seed: 42, width: 64, height: 64 };
const extra = [{ id: 'ink', scale: -0.75 }, { id: 'wide', scale: 0.25 }];
const fixed = [{ path: adapters[0].path, scale: 0.25 }];
const input = { width: 64, height: 64, rgb: new Uint8Array(64 * 64 * 3).fill(123) };
const ref = await create();
ref.sdLoad('/model', [...fixed, ...extra.map(({ scale }, i) => ({ path: adapters[i].path, scale }))]);
await assert.rejects(ref.sdGenerate({ ...params, loras: extra }), /no registered LoRAs/);
for (const loraCache of [0, 1]) {
  const g = await create();
  g.sdLoad('/model', fixed, { adapters, loraCache });
  assert.deepEqual(g.sdDefaults(), ref.sdDefaults());
  for (const image of [null, input]) {
    g.sdSetInput(image, null, { strength: 1 });
    ref.sdSetInput(image, null, { strength: 1 });
    const base = await g.sdGenerate(params);
    const merged = await ref.sdGenerate(params);
    assert.notDeepEqual(base.rgb, merged.rgb);
    const run = (loras) => g.sdGenerate({ ...params, loras });
    assert.deepEqual(await run(extra), merged);
    assert.deepEqual(await run(extra), merged);
    assert.deepEqual(await run([{ id: 'ink', scale: 0 }]), base);
    assert.notDeepEqual(await run([{ id: 'wide' }]), merged);
    await assert.rejects(run([{ id: 'unknown' }]), /unregistered/);
    assert.deepEqual(await run(extra), merged);
    assert.deepEqual(await g.sdGenerate(params), base);
  }
}

// A fake GPU exercises JSPI, the real handle table and Rust's fallback math. Check
// that evictions destroy only the selected convolution, never shared base layers.
if (hasJspi) {
  const released = [];
  const gpu = Object.assign(Object.create(WebGpuHost.prototype), {
    maxBinding: Infinity, weights: [], freeWeightIds: [], bytesUploaded: 0, dummy: {},
    storage(data) {
      const bytes = data.slice();
      return { bytes, destroy: () => released.push(bytes) };
    },
    conv() { throw new Error('use CPU'); },
    matmul() { throw new Error('use CPU'); },
    attention() { throw new Error('use CPU'); },
  });
  const g = await create(gpu);
  for (const loraCache of [0, 1]) {
    g.sdLoad('/model', [], { adapters, loraCache });
    assert.equal(gpu.weights.filter(Boolean).length, 0);
    released.length = 0;
    const run = (scale) => g.sdGenerate({ ...params, width: 320, height: 320, loras: scale ? [{ id: 'wide', scale }] : [] });
    const base = await run();
    const original = gpu.weights.slice();
    const selected = await run(1);
    assert.notDeepEqual(selected, base);
    assert.equal(released.length, 1 - loraCache);
    const slots = gpu.weights.length;
    assert.deepEqual(await run(1), selected);
    assert.equal(released.length, 2 * (1 - loraCache));
    assert.notDeepEqual(await run(-1), selected);
    assert.equal(released.length, 3 - 2 * loraCache);
    assert.equal(gpu.weights.length, slots);
    assert.deepEqual(await run(), base);
    original.forEach((wt, i) => { if (wt) assert.equal(gpu.weights[i], wt); });
  }
}
console.log('wasm SD: fixed and selectable LoRAs match for generation and editing' + (hasJspi ? ', WebGPU eviction OK' : ''));
