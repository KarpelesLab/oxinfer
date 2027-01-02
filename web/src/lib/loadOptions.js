import { adapterOptions } from './adapters.js';

// Keep untouched controls absent. The selected server and model decide the
// defaults, including a cluster member with different hardware.
const whole = {
  max_context: 'Context limit', prefill_chunk: 'Prefill chunk', parallel: 'Concurrent sessions',
  max_batch: 'Decode batch limit', prompt_rows: 'Prompt batch limit', decode_share: 'Decode time share',
  draft_tokens: 'Draft length', lookup_tokens: 'Lookup length', lookup_min_match: 'Minimum match',
  prompt_checkpoints: 'Prompt checkpoints', prompt_cache_min_tokens: 'Minimum cached prompt',
};
const fractional = {
  memory_limit_gb: 'Planning memory', resident_mb: 'Resident weights', prefetch_mb: 'Read-ahead',
  prompt_share: 'Shared prompts', cache_budget_gb: 'Streaming budget', expert_cache_mb: 'Expert cache',
  draft_p_min: 'Draft probability', draft_conf_min: 'Draft confidence', prompt_cache_gb: 'Disk cache limit',
};
const minima = { prompt_rows: 0, decode_share: 0, prompt_checkpoints: 0, lookup_min_match: 2 };
const maxima = { decode_share: 95, lookup_tokens: 14 };
const normalize = key => key === 'mtp_fixed' ? 'draft_fixed' : key === 'f32_weights' ? 'precision' : key;

// Keep edits while toggling controls, but don't send a hidden value or
// let it change a cluster placement.
export function chatControls(fields) {
  const { speculation, draft_source, mtp_source, prompt_storage, prompt_directory, projector, projector_path, ...options } = fields;
  if (fields.stream !== 'on') {
    for (const key of ['expert_cache_mb', 'cache_budget_gb', 'expert_predict', 'resident_mb', 'prefetch_mb']) delete options[key];
  }
  if (fields.mmap !== 'on') delete options.preload;
  if (projector) options.mmproj = projector === 'file' ? projector_path : projector;
  if (speculation === 'plain' || speculation === 'lookup') {
    options.draft = 'none';
    options.lookup = speculation === 'lookup' ? 'on' : 'off';
  } else if (speculation === 'mtp') {
    options.mtp = 'on';
    options.mtp_from = mtp_source;
  } else if (speculation === 'auto' || speculation === 'file') {
    options.draft = speculation === 'auto' ? 'auto' : draft_source;
  }
  if (!['auto', 'file'].includes(speculation)) {
    delete options.draft_p_min;
    delete options.draft_conf_min;
    delete options.draft_device;
  }
  if (!['auto', 'file', 'mtp'].includes(speculation)) {
    delete options.draft_tokens;
    delete options.draft_fixed;
  }
  if (speculation === 'plain') delete options.fast_verify;
  if (options.lookup !== 'on') {
    delete options.lookup_tokens;
    delete options.lookup_min_match;
    delete options.lookup_memory;
  }
  if (prompt_storage) options.prompt_cache = prompt_storage === 'dir' ? prompt_directory : prompt_storage;
  if (options.prompt_cache === 'none') {
    delete options.prompt_cache_gb;
    delete options.prompt_cache_min_tokens;
  }
  return options;
}

export function buildLoadOptions(base, fields, extra, adapters) {
  const options = Object.create(null);
  const fail = error => ({ options, error });
  if (base) options.quant = base;
  const controls = new Set();
  const repeated = [];
  function add(key, value) {
    // /api/web/models/load and both cluster operations accept an
    // ordered list. An object would silently lose all but the last LoRA.
    if (Object.hasOwn(options, key) && ['lora', 'lora_warm'].includes(key)) repeated.push([key, value]);
    else options[key] = value;
  }
  try {
    for (const [key, value] of adapterOptions(adapters)) {
      controls.add(key);
      add(key, value);
    }
  } catch (e) {
    return fail(e.message);
  }
  if (fields.speculation === 'file' && (!fields.draft_source?.trim() || ['auto', 'none'].includes(fields.draft_source.trim()))) {
    return fail('Enter a draft checkpoint path or repository.');
  }
  if (fields.projector === 'file' && (!fields.projector_path?.trim() || ['auto', 'none', 'off', '0'].includes(fields.projector_path.trim()))) {
    return fail('Enter a path or repository file for the vision projector.');
  }
  if (fields.prompt_storage === 'dir' && (!fields.prompt_directory?.trim() || ['auto', 'none', 'off', 'on', '0', '1'].includes(fields.prompt_directory.trim()))) {
    return fail('Enter a private directory on the server for prompt snapshots.');
  }
  for (const [key, field] of Object.entries(chatControls(fields))) {
    const value = String(field ?? '').trim();
    if (!value) continue;
    const n = Number(value);
    if (fractional[key]) {
      const label = fractional[key];
      if (!/^(?:\d+\.?\d*|\.\d+)$/.test(value) || !Number.isFinite(n)) return fail(label + ' needs a nonnegative number.');
      if (key === 'prompt_cache_gb' && n <= 0) return fail('Disk cache limit must be positive. Choose Off to disable the cache.');
      if (['draft_conf_min', 'draft_p_min'].includes(key) && n > 1) return fail(label + ' must be between 0 and 1.');
    } else if (whole[key]) {
      const min = minima[key] ?? 1;
      if (!/^\d+$/.test(value) || !Number.isSafeInteger(n) || n < min) return fail(whole[key] + ' needs a whole number of at least ' + min + '.');
      if (n > maxima[key]) return fail(whole[key] + ' must be between ' + min + ' and ' + maxima[key] + (key === 'decode_share' ? '%' : '') + '.');
      if (key === 'draft_tokens' && fields.speculation === 'mtp' && n > 14) return fail('MTP supports up to 14 draft tokens.');
    }
    options[key] = value;
    controls.add(normalize(key));
  }
  if (fields.speculation) for (const key of ['draft', 'mtp', 'mtp_from']) controls.add(key);
  for (const item of extra.split(',').map(s => s.trim()).filter(Boolean)) {
    const [name, ...rest] = item.split('=');
    const key = name.trim();
    if (!key || !rest.length) return fail('Enter each model option as KEY=VALUE.');
    if (['threads', 'efficiency_threads', 'qos'].includes(key)) return fail('Set ' + key + ' when starting the server. It applies to every model.');
    if (controls.has(normalize(key))) return fail('Set ' + key + ' in one place. Clear the matching setup field or remove the extra option.');
    if (key.startsWith('lora.') && Object.hasOwn(options, key)) return fail('Duplicate adapter ID ' + key.slice(5) + '.');
    add(key, rest.join('=').trim());
  }
  if (repeated.length) return { options: [...Object.entries(options), ...repeated].map(([key, value]) => key + '=' + value), error: '' };
  return { options, error: '' };
}
