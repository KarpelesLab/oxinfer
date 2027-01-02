import assert from 'node:assert/strict';
import { Oxinfer } from '../src/lib/oxinfer.js';
import { WasmImage, wasmImageOptions } from '../src/lib/image.js';
import { legacySamplers, sdDefaults, sdEditSizes, sdPlan, sdSamplers, wasmSdInfo } from '../src/lib/stableDiffusion.js';

const sd = { family: 'sd1', hires_fix: true, size_multiple: 64, clip_skip_max: 12, samplers: sdSamplers };
const base = { width: 512, height: 768 };
const values = { ...sdDefaults(), sampler: 'dpmpp_2m_karras', clip_skip: 2, hires_fix: true };
assert.deepEqual(sdPlan(sdDefaults(), sd, base), { options: {} });
assert.deepEqual(sdPlan(values, sd, base), { options: values, target: { width: 768, height: 1152 }, denoise: 18 });
assert.deepEqual(sdPlan(values, sd, { editing: true }).options, { sampler: 'dpmpp_2m_karras', clip_skip: 2 });
assert.deepEqual(sdEditSizes({ ...sd, default_size: 512 }, { width: 576, height: 384 }), {
  auto: { width: 640, height: 448 }, match: { width: 576, height: 384 }, exact: true,
});
assert.deepEqual(sdEditSizes(sd, { width: 130, height: 500 }).match, { width: 128, height: 512 });
assert.ok(sdPlan(values, sd, { editing: true, width: 32, height: 128 }).error);
assert.ok(sdPlan(values, sd, { editing: true, steps: 2, strength: .4 }).error);
assert.ok(sdPlan(values, sd, { editing: true, steps: 2, strength: .5 }).options);
assert.deepEqual(sdPlan(values, sd, { width: 320, height: 192 }).target, { width: 512, height: 320 });
assert.deepEqual(sdPlan(values, { ...sd, size_multiple: 8 }, { width: 320, height: 192 }).target, { width: 480, height: 288 });
assert.equal(sdPlan({ ...values, hires_strength: .7, hires_steps: 30 }, sd, base).denoise, 21);
for (const invalid of [
  { sampler: 'bad' }, { clip_skip: 0 }, { clip_skip: 13 }, { clip_skip: 1.5 }, { hires_scale: 1 },
  { hires_scale: 1.02 }, { hires_scale: 4.01 }, { hires_steps: 201 }, { hires_steps: 1, hires_strength: .9 },
  { hires_strength: 0 }, { hires_strength: 1.1 }, { hires_strength: NaN },
]) assert.ok(sdPlan({ ...values, ...invalid }, sd, base).error);
assert.ok(sdPlan(values, sd, { width: 512, height: 385 }).error);
assert.equal(sdPlan({ ...values, hires_scale: 2.001 }, sd, { width: 2048, height: 512 }).target.width, 4096);
assert.ok(sdPlan({ ...values, hires_scale: 2.02 }, sd, { width: 2048, height: 512 }).error);
assert.ok(sdPlan(values, { ...sd, hires_fix: false }, base).error);
assert.ok(sdPlan(values, { ...sd, clip_skip_max: 0 }, base).error);
assert.deepEqual(wasmSdInfo({}).samplers, legacySamplers);
assert.ok(sdPlan(values, wasmSdInfo({}), base).error);

const link = q => wasmImageOptions(new URLSearchParams(q));
for (const sampler of sdSamplers) assert.equal(link('sampler=' + sampler).sampler, sampler);
assert.equal(link('sampler=DPMS').sampler, 'dpmpp_2m');
assert.equal(link('sampler=DPM%2B%2B+2M+Karras').sampler, 'dpmpp_2m_karras');
assert.equal(link('sampler=spots_dpmpp_2m_sde_karras').sampler, 'dpmpp_2m_sde_karras');
assert.equal(link('sampler=UniPCMultistepScheduler').sampler, 'unipc');
assert.equal(link('hires_scale=1.25').sd.hires_fix, true);
for (const query of ['hires_fix=auto', 'hires_fix=0&hires_scale=1.1', 'hires_fix=1&hires_strength=0', 'hires_fix=1&hires_steps=NaN',
  'hires_fix=1&image=local', 'clip_skip=13', 'clip_skip=', 'clip_skip=0.5']) assert.throws(() => link(query));
const chosen = link('hires_fix=1&sampler=unipc&clip_skip=2&hires_scale=2&hires_strength=.6&hires_steps=10');
assert.deepEqual(chosen.sd, { clip_skip: 2, hires_fix: true, hires_scale: 2, hires_strength: .6, hires_steps: 10 });

// Exercise the actual JS bridge against a small in-memory C ABI before
// running the WASM integration tests with a Rust-generated checkpoint.
const g = new Oxinfer();
g.memory = new WebAssembly.Memory({ initial: 1 });
g.ex = {
  web_alloc: () => 128, web_free() {}, web_sd_set_input: () => 0,
  web_sd_defaults(p) { new Float32Array(g.memory.buffer, p, 5).set([512, 25, 7.5, 0, 0]); return 0; },
  web_sd_image(w) { new Uint32Array(g.memory.buffer, w, 2).set([1, 1]); return 0; },
};
const request = { ...base, ...chosen, prompt: 'Clouds', seed: 42, steps: 12, guidance: 7, loras: [{ id: 'ink', scale: .25 }] };
const session = new WasmImage(g);
await assert.rejects(session.generate(request), /does not support CLIP skip/);
Object.assign(g.ex, { web_sd_clip_skip_max: () => 12, web_sd_hires_supported: () => 1, web_sd_size_multiple: () => 64 });
assert.deepEqual(wasmSdInfo(g.sdDefaults()), { ...sd, default_size: 512 });
let sent;
g.sdGenerateRequestRaw = (p, n) => { sent = JSON.parse(g.str(p, n)); return 0; };
const result = await session.generate(request);
assert.deepEqual(sent, { ...base, ...chosen.sd, prompt: request.prompt, negative: '', seed: 42, steps: 12, guidance: 7,
  prompt_syntax: 'plain', sampler: 'unipc', loras: request.loras });
assert.deepEqual(result.hires, { baseWidth: 512, baseHeight: 768, scale: 2, strength: .6, steps: 10, denoise: 6 });
assert.equal(result.clipSkip, 2);
await assert.rejects(session.generate({ ...request, image: {} }), /text-to-image/);
await assert.rejects(g.sdGenerate({ prompt: 'Clouds', hiresFix: false, hiresSteps: 40 }), /hiresFix/);
await assert.rejects(g.sdGenerate({ prompt: 'Clouds', hiresScale: NaN }), /hiresScale/);
await g.sdGenerate({ prompt: 'Clouds', hiresSteps: 40 });
assert.equal(sent.hires_fix, true);
assert.equal(sent.hires_steps, 40);
console.log('Stable Diffusion sampler availability, CLIP skip, hires dimensions and WASM requests passed.');
