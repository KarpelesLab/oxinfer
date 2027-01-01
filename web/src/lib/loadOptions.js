// Keep untouched controls absent. The selected server and model decide the
// defaults, including a cluster member with different hardware.
const numeric = {
  max_context: 'Context limit', prefill_chunk: 'Prefill chunk', parallel: 'Concurrent sessions',
  max_batch: 'Decode batch limit', prompt_rows: 'Prompt batch limit', decode_share: 'Decode time share',
  prompt_share: 'Shared prompts', cache_budget_gb: 'Streaming budget', expert_cache_mb: 'Expert cache',
};
export function buildLoadOptions(base, fields, extra) {
  const options = Object.create(null);
  const fail = error => ({ options, error });
  if (base) options.quant = base;
  const controls = new Set();
  for (const [key, field] of Object.entries(fields)) {
    const value = String(field ?? '').trim();
    if (!value || ((key === 'expert_cache_mb' || key === 'cache_budget_gb') && fields.stream !== 'on')) continue;
    if (numeric[key]) {
      const label = numeric[key];
      if (['prompt_share', 'cache_budget_gb', 'expert_cache_mb'].includes(key)) {
        if (!/^(?:\d+\.?\d*|\.\d+)$/.test(value) || !Number.isFinite(Number(value))) return fail(label + ' needs a nonnegative number.');
      } else {
        const min = ['prompt_rows', 'decode_share'].includes(key) ? 0 : 1;
        if (!/^\d+$/.test(value) || !Number.isSafeInteger(Number(value)) || Number(value) < min) return fail(label + ' needs a whole number of at least ' + min + '.');
        if (key === 'decode_share' && Number(value) > 95) return fail('Decode time share must be between 0 and 95%.');
      }
    }
    options[key] = value;
    controls.add(key);
  }
  for (const item of extra.split(',').map(s => s.trim()).filter(Boolean)) {
    const [name, ...rest] = item.split('=');
    const key = name.trim();
    if (!key || !rest.length) return fail('Enter each model option as KEY=VALUE.');
    if (controls.has(key)) return fail('Set ' + key + ' in one place. Clear the matching performance field or remove the extra option.');
    options[key] = rest.join('=').trim();
  }
  return { options, error: '' };
}
