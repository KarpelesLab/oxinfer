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
console.log('Load defaults, streaming options, cache values and validation passed.');
