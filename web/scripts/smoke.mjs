// Headless check of the JS <-> wasm bridge, run in CI before the site is built: instantiates
// public/oxinfer.wasm with the real glue, round-trips strings and files through module memory,
// and confirms a load without model files fails with the module's own error message.
import { readFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
import { Oxinfer } from '../src/lib/oxinfer.js';

const fail = (msg) => {
  console.error(`smoke: FAIL: ${msg}`);
  process.exit(1);
};

const bytes = await readFile(new URL('../public/oxinfer.wasm', import.meta.url));
const lines = [];
const g = await Oxinfer.create(bytes, { gpu: null, log: (s) => lines.push(s) });

for (const name of ['web_alloc', 'web_free', 'web_put_file', 'web_put_host_file', 'web_load', 'web_chat_turn', 'web_next', 'web_text', 'web_reset']) {
  if (typeof g.ex[name] !== 'function') fail(`export ${name} missing`);
}

// A config.json without weights: the loader must get far enough to report the missing tensors.
g.putFile('/model/config.json', new TextEncoder().encode(JSON.stringify({ model_type: 'gemma4', text_config: { model_type: 'gemma4_text' } })));
let err = '';
try {
  g.load('/model', 'q8');
} catch (e) {
  err = String(e.message || e);
}
if (!err) fail('loading an incomplete model should fail');
if (!/tokenizer\.json|config|not provided/i.test(err)) fail(`unexpected error: ${err}`);

// Nothing loaded: generation calls must be harmless.
if ((await g.next()) !== -1) fail('web_next without a model should return -1');

// Check the old SD exports as well as the opt-in per-request adapter exports.
for (const name of ['web_sd_load', 'web_sd_generate', 'web_sd_load_with_loras', 'web_sd_generate_with_loras', 'web_sd_generate_request', 'web_sd_is_xl', 'web_gpu_take_released']) {
  assert.equal(typeof g.ex[name], 'function', name);
}
assert.throws(() => g.sdLoad('/model'), /diffusers/);
assert.throws(() => g.sdLoad('/model', [], { loraCache: 0.5 }), /loraCache/);
const ink = { id: 'ink', path: '/model/ink.safetensors' };
assert.throws(() => g.sdLoad('/model', [], { adapters: [ink, ink] }), /duplicate/);
assert.throws(() => g.sdLoad('/model', [], { adapters: [ink] }), /putHostFile/);
await assert.rejects(g.sdGenerate({ prompt: 'fox' }), /no image model/);
await assert.rejects(g.sdGenerate({ prompt: 'fox', sampler: 'unsupported' }), /unknown sampler/);
await assert.rejects(g.sdGenerate({ prompt: 'fox', promptSyntax: 'unsupported' }), /unknown prompt_syntax/);
await assert.rejects(g.sdGenerate({ prompt: 'fox', imageGuidance: -1 }), /guidance/);
await assert.rejects(g.sdGenerate({ prompt: 'fox', imageGuidance: NaN }), /guidance/);
for (const loras of [[{ id: '../ink' }], [{ id: 'ink', scale: 5 }], [{ id: 'ink' }, { id: 'ink' }]]) {
  await assert.rejects(g.sdGenerate({ prompt: 'fox', loras }), /LoRA/);
}

console.log(`smoke: ok (${bytes.length} bytes; load error as expected: ${err.slice(0, 90)})`);
