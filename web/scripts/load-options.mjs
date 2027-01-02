import assert from 'node:assert/strict';
import { buildLoadOptions } from '../src/lib/loadOptions.js';

function request(settings, extra = '', quant) {
  const result = buildLoadOptions(quant, settings, extra);
  assert.equal(result.error, '');
  return { ...result.options };
}
assert.deepEqual(request({ device: undefined, stream: undefined, kv_cache: '', parallel: '' }), {});
assert.deepEqual(request({ stream: 'off', cache_budget_gb: '22', expert_cache_mb: '123' }), { stream: 'off' });
assert.deepEqual(request({ prompt_share: '0', prompt_rows: '0', decode_share: '0' }, 'system=x=y, think=0', 'q8'), {
  quant: 'q8', prompt_share: '0', prompt_rows: '0', decode_share: '0', system: 'x=y', think: '0',
});
assert.deepEqual(request({ stream: 'on', cache_budget_gb: '2.5', expert_cache_mb: '1024' }), {
  stream: 'on', cache_budget_gb: '2.5', expert_cache_mb: '1024',
});
for (const fields of [{ parallel: '0' }, { max_batch: '-1' }, { max_context: '2.4' }, { prefill_chunk: '3e8' },
  { prompt_rows: '3x' }, { decode_share: '96' }, { prompt_share: 'NaN' }, { stream: 'on', cache_budget_gb: '-1' }]) {
  assert.ok(buildLoadOptions('', fields, '').error);
}
assert.ok(buildLoadOptions('', { kv_cache: 'f16' }, 'kv_cache=q8').error);
assert.ok(buildLoadOptions('', {}, 'debug').error);
// Switching modes must not send hidden settings to load or placement.
const draft = { speculation: 'file', draft_source: 'org/model:Q8', mtp_source: '/srv/base', draft_tokens: '4',
  draft_device: 'cpu', draft_p_min: '.7', draft_conf_min: '0', draft_fixed: 'on', fast_verify: 'off',
  lookup: 'off', lookup_tokens: '8', lookup_min_match: '3', lookup_memory: 'off' };
assert.deepEqual(request(draft), { draft: 'org/model:Q8', draft_tokens: '4', draft_device: 'cpu', draft_p_min: '.7',
  draft_conf_min: '0', draft_fixed: 'on', fast_verify: 'off', lookup: 'off' });
assert.equal(request({ ...draft, speculation: 'auto' }).draft, 'auto');
assert.deepEqual(request({ ...draft, speculation: 'plain' }), { draft: 'none', lookup: 'off' });
assert.deepEqual(request({ ...draft, speculation: 'lookup' }), { draft: 'none', lookup: 'on', lookup_tokens: '8',
  lookup_min_match: '3', lookup_memory: 'off', fast_verify: 'off' });
assert.deepEqual(request({ ...draft, speculation: 'mtp' }), { mtp: 'on', mtp_from: '/srv/base', draft_tokens: '4',
  draft_fixed: 'on', fast_verify: 'off', lookup: 'off' });
assert.deepEqual(request({ prompt_storage: 'dir', prompt_directory: '/host/private', prompt_cache_gb: '0.5', prompt_cache_min_tokens: '64' }),
  { prompt_cache: '/host/private', prompt_cache_gb: '0.5', prompt_cache_min_tokens: '64' });
assert.deepEqual(request({ prompt_storage: 'none', prompt_directory: '/host/private', prompt_cache_gb: '-1',
  prompt_cache_min_tokens: '0', prompt_checkpoints: '0', prompt_reuse: 'any' }),
  { prompt_cache: 'none', prompt_checkpoints: '0', prompt_reuse: 'any' });
assert.deepEqual(request({ mmap: 'off', preload: 'on', prefetch_mb: '100', resident_mb: '20', expert_predict: 'on' }), { mmap: 'off' });
for (const fields of [{ speculation: 'file' }, { speculation: 'mtp', draft_tokens: '15' },
  { ...draft, draft_conf_min: '1.1' }, { ...draft, draft_p_min: '-1' }, { lookup: 'on', lookup_tokens: '15' },
  { lookup: 'on', lookup_min_match: '1' }, { prompt_storage: 'dir', prompt_directory: 'none' },
  { prompt_cache_gb: '0' }, { prompt_cache_min_tokens: '0' }, { projector: 'file', projector_path: 'none' }]) {
  assert.ok(buildLoadOptions('', fields, '').error);
}
for (const extra of ['mtp=1', 'draft=other', 'mtp_from=x', 'mtp_fixed=1']) assert.ok(buildLoadOptions('', draft, extra).error);
assert.deepEqual(request({ projector: 'file', projector_path: 'example/vision/mmproj.gguf' }), { mmproj: 'example/vision/mmproj.gguf' });
assert.deepEqual(request({ projector: 'none', projector_path: 'hidden' }), { mmproj: 'none' });
assert.ok(buildLoadOptions('', {}, 'threads=4').error);
console.log('Load defaults, streaming, vision, speculative decoding, prompt reuse and validation passed.');

const { newAdapters, supportsAdapters } = await import('../src/lib/adapters.js');
const paths = [
  { path: '/models/line,ink.safetensors', scale: -0.5 },
  { path: 'C:\\models\\paper.safetensors', scale: 1 },
];
const sd = { ...newAdapters('image'), fixed: paths, cache: '2', clip: '0', megabytes: '256',
  named: [{ id: 'a', key: 1, path: '/a' }, { id: 'b', key: 2, path: '/b' }],
  warm: [{ layers: [{ adapter: 2, scale: 0.25 }, { adapter: 1, scale: -1 }] }] };
function parsed(config, extra = '') {
  const { options, error } = buildLoadOptions('', {}, extra, config);
  assert.equal(error, '');
  return options;
}
assert.deepEqual(parsed(sd, 'device=cpu'), [
  'lora=/models/line,ink.safetensors:-0.5', 'lora.a=/a', 'lora.b=/b', 'lora_cache=2', 'clip_cache=0',
  'lora_cache_mb=256', 'lora_warm=b:0.25+a:-1', 'device=cpu', 'lora=C:\\models\\paper.safetensors:1',
]);
assert.deepEqual(parsed({ ...sd, target: 'chat', merge: true }), [
  'lora=/models/line,ink.safetensors:-0.5', 'lora_merge=on', 'lora=C:\\models\\paper.safetensors:1',
]);
assert.deepEqual(parsed(null, 'lora=a,lora=b:0.8,lora=c'), ['lora=a', 'lora=b:0.8', 'lora=c']);
assert.deepEqual({ ...parsed({ ...newAdapters('image'), explicitKind: true }) }, { kind: 'image' });
assert.ok(buildLoadOptions('', {}, 'lora.a=x,lora.a=y').error);
assert.ok(buildLoadOptions('', {}, 'lora.a=x', sd).error);
for (const update of [
  { cache: '0' }, { cache: '17' }, { megabytes: '0' }, { clip: '17' }, { clip: '0.1' }, { megabytes: '17592186044416' },
  { named: [sd.named[0], sd.named[0]] }, { named: [{ key: 1, path: 'x', id: '.bad' }] },
  { named: [{ key: 1, path: '', id: 'ok' }] }, { fixed: [{ path: 'x', scale: Infinity }] },
  { warm: [...sd.warm, ...sd.warm] }, { warm: [{ layers: [{ adapter: 3, scale: 1 }] }] },
  { warm: [{ layers: [{ adapter: 1, scale: 1 }, { adapter: 1, scale: 0.5 }] }] },
  ...[-4.1, 0, 1e-50, 4.1, NaN].map(scale => ({ warm: [{ layers: [{ adapter: 1, scale }] }] })),
]) assert.ok(buildLoadOptions('', {}, '', { ...sd, ...update }).error);
assert.ok(supportsAdapters({ kind: 'image', capabilities: ['size-conditioning'] }));
assert.ok(!supportsAdapters({ kind: 'image', capabilities: ['image-edit', 'inpainting'] }));
assert.ok(!supportsAdapters({ kind: 'image', capabilities: ['inpainting', 'control'] }));
assert.ok(!supportsAdapters({ kind: 'image', model: 'tencent/HunyuanWorld-1.0', capabilities: ['inpainting'] }));
console.log('Ordered language and SD adapters, warm mix constraints, aliases and cache limits passed.');
