// Invoked by cargo test --lib wasm_switchable_loras -- --ignored after npm run wasm.
// The native test generates the tiny diffusers model and adapters in a scratch folder.
import assert from 'node:assert/strict';
import { readFile, readdir } from 'node:fs/promises';
import { join, sep } from 'node:path';
import { Oxinfer, WebGpuHost, hasJspi } from '../src/lib/oxinfer.js';
import { loadDiffusersFromFolder } from '../src/lib/loader.js';

const root = process.argv[2];
const bytes = await readFile(new URL('../public/oxinfer.wasm', import.meta.url));
async function modelFiles(name) {
  const files = [];
  for (const entry of await readdir(join(root, name), { recursive: true, withFileTypes: true })) {
    if (!entry.isFile()) continue;
    const path = join(entry.parentPath, entry.name);
    const webkitRelativePath = path.slice(root.length + 1).split(sep).join('/');
    files.push(Object.assign(new File([await readFile(path)], entry.name), { webkitRelativePath }));
  }
  return files;
}
const files = await modelFiles('model');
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
assert.equal(ref.sdDefaults().xl, false);
assert.equal(ref.sdDefaults().clipSkipMax, 1);
assert.equal(ref.sdDefaults().hiresSupported, true);
assert.equal(ref.sdDefaults().sizeMultiple, 16);
await assert.rejects(ref.sdGenerate({ ...params, clipSkip: 2 }), /clip_skip/);
await assert.rejects(ref.sdGenerate({ ...params, originalSize: [256, 320] }), /Stable Diffusion XL/);
{
  const g = await Oxinfer.create(bytes, { log() {} });
  await loadDiffusersFromFolder(g, await modelFiles('xl'), () => {});
  g.sdLoad('/model');
  assert.equal(g.sdDefaults().xl, true);
  assert.equal(g.sdDefaults().clipSkipMax, 0);
  assert.equal(g.sdDefaults().hiresSupported, false);
  const run = (options) => g.sdGenerate({ ...params, steps: 2, guidance: 5, ...options });
  await assert.rejects(run({ hiresFix: true }), /hires_fix/);
  await assert.rejects(run({ targetSize: [0, 2] }), /target_size/);
  await assert.rejects(run({ negativeCropsCoordsTopLeft: [-1, 0] }), /negative_crops_coords_top_left/);
  for (const image of [null, input]) {
    g.sdSetInput(image, null, { strength: 1 });
    const base = await run({});
    const hints = { originalSize: [720, 960], cropsCoordsTopLeft: [0, 35], targetSize: [640, 800] };
    const framed = await run(hints);
    assert.deepEqual([framed.width, framed.height], [64, 64]);
    assert.notDeepEqual(framed.rgb, base.rgb);
    assert.notDeepEqual((await run({ ...hints, negativeTargetSize: [128, 128] })).rgb, framed.rgb);
    assert.deepEqual(await run({}), base);
  }
}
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

// Named settings must compose with a blend, remain local to one image and
// preserve the original Euler / ancestral boolean and progress callback.
{
  const g = await create();
  g.sdLoad('/model', fixed, { adapters });
  const options = { ...params, steps: 2, prompt: 'cat++ green pine trees', guidance: 2, negative: 'snow--', loras: extra };
  const run = (settings, progress) => g.sdGenerate({ ...options, ...settings }, progress);
  const euler = await run({ ancestral: false });
  const ancestral = await run({ ancestral: true });
  assert.notDeepEqual(euler, ancestral);
  assert.deepEqual(await run({ sampler: 'euler' }), euler);
  assert.deepEqual(await run({ ancestral: false, sampler: 'euler_a' }), ancestral);
  const steps = [];
  const trailing = await run({ sampler: 'euler_trailing' }, (i, n) => steps.push([i, n]));
  assert.deepEqual(steps, [[1, 2], [2, 2]]);
  assert.notDeepEqual(trailing, euler);
  assert.notDeepEqual(await run({ sampler: 'euler_a_trailing' }), trailing);
  const lcm = await run({ sampler: 'lcm', steps: 4, guidance: 1 });
  assert.deepEqual(await run({ sampler: 'lcm', steps: undefined, guidance: undefined }), lcm);
  assert.notDeepEqual(await run({ sampler: 'euler_a', steps: 4, guidance: 1 }), lcm);
  await assert.rejects(run({ sampler: 'lcm', steps: 51 }), /at most 50/);
  const weighted = await run({ promptSyntax: 'compel' });
  assert.notDeepEqual(weighted, ancestral);
  assert.notDeepEqual(await run({ promptSyntax: 'compel-truncate' }), weighted);
  await assert.rejects(run({ imageGuidance: 0 }), /InstructPix2Pix/);
  for (const sampler of ['dpmpp_2m', 'dpmpp_2m_karras', 'dpmpp_2m_sde_karras', 'unipc', 'ddim', 'kdpm2']) {
    const result = await run({ sampler, steps: 3, clipSkip: 1 });
    assert.equal(result.rgb.length, 64 * 64 * 3);
  }
  const hires = { sampler: 'dpmpp_2m_karras', steps: 3, clipSkip: 1, hiresSteps: 4, hiresScale: 1.5, hiresStrength: .5 };
  const progress = [];
  const larger = await run(hires, (i, n) => progress.push([i, n]));
  assert.deepEqual([larger.width, larger.height], [96, 96]);
  assert.deepEqual(progress, [[1, 5], [2, 5], [3, 5], [4, 5], [5, 5]]);
  assert.deepEqual(await run({ ...hires, hiresFix: true }), larger);
  await assert.rejects(run({ ...hires, hiresStrength: .01 }), /hires_strength/);
  g.sdSetInput(input, null, { strength: 1 });
  await assert.rejects(run(hires), /hires_fix/);
  assert.equal((await run({ sampler: 'ddim', clipSkip: 1 })).width, 64);
  g.sdSetInput(null);
  assert.deepEqual(await run({}), ancestral);

  // Reuse the pipeline files with an eight-channel UNet for instruction edits.
  g.putFile('/model/unet/config.json', await readFile(join(root, 'instruct/config.json')));
  const weights = 'diffusion_pytorch_model.safetensors';
  g.putHostFile('/model/unet/' + weights, await readFile(join(root, 'instruct', weights)));
  g.sdLoad('/model');
  assert.equal(g.sdDefaults().edit, 'instruct');
  assert.equal(g.sdDefaults().hiresSupported, false);
  const edit = (settings) => g.sdGenerate({ ...params, guidance: 2, ...settings });
  await assert.rejects(edit({ hiresFix: true }), /hires_fix/);
  await assert.rejects(edit({ imageGuidance: 2 }), /InstructPix2Pix/);
  g.sdSetInput(input, input);
  await assert.rejects(edit({ imageGuidance: 2 }), /no mask/);
  g.sdSetInput(input, null, { imageGuidance: 1.75 });
  const previous = await edit({});
  const off = await edit({ imageGuidance: 0 });
  assert.notDeepEqual(off, previous);
  assert.deepEqual(await edit({ imageGuidance: 0.75 }), off);
  assert.deepEqual(await edit({ guidance: 1 }), off);
  assert.notDeepEqual(await edit({ imageGuidance: 2 }), previous);
  assert.deepEqual(await edit({}), previous);
}

// A fake GPU exercises JSPI, the real handle table and Rust's fallback math. Check
// that evictions destroy only the selected convolution, never shared base layers.
if (hasJspi) {
  const released = [];
  const used = new Set();
  const gpu = Object.assign(Object.create(WebGpuHost.prototype), {
    maxBinding: Infinity, weights: [], freeWeightIds: [], bytesUploaded: 0, dummy: {},
    storage(data) {
      const bytes = data.slice();
      return { bytes, destroy: () => released.push(bytes) };
    },
    conv(x, d) { used.add(d.handle); throw new Error('use CPU'); },
    matmul(x, t, n, jobs) { jobs.forEach(({ handle }) => used.add(handle)); throw new Error('use CPU'); },
    attention() { throw new Error('use CPU'); },
  });
  const g = await create(gpu);
  // This per-op backend has no graph session. The tiny model executes only
  // a few convolutions on it, so no other weights should have been uploaded.
  g.sdLoad('/model');
  g.sdSetInput(input, null, { strength: 1 });
  await g.sdGenerate(params);
  assert(used.size > 0);
  assert.equal(gpu.weights.filter(Boolean).length, used.size);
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
