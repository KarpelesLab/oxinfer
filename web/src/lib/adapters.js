// Stable Diffusion keys match sd::named. Keep the order of fixed LoRAs
// and of each warm mix. The server compares cached weights by f32 scale.
export function newAdapters(target) {
  return { target, fixed: [], named: [], warm: [], merge: false, cache: '', megabytes: '', clip: '' };
}
export function supportsAdapters(model) {
  if (!model) return true;
  if (model.kind === 'chat') return model.runtime !== 'fermion' && !model.systemone;
  if (model.kind !== 'image') return false;
  const caps = model.capabilities || [];
  return caps.includes('size-conditioning') ||
    (caps.includes('inpainting') && !caps.includes('control') && !caps.includes('image-edit') && !/hunyuan.*world/i.test(model.model)) ||
    ['stabilityai/sd-turbo', 'timbrooks/instruct-pix2pix', 'vinesmsuic/magicbrush-jul7'].includes(model.model);
}
function scaleOf(row, named) {
  const n = row.scale;
  if (!Number.isFinite(n) || !Number.isFinite(Math.fround(n))) throw new Error('Enter a finite scale for each adapter.');
  if (named && (Math.abs(n) > 4 || Math.fround(n) === 0)) throw new Error('Prepared mixes need nonzero scales between −4 and 4.');
  return n;
}
function count(v, label, max) {
  if (!/^\d+$/.test(v) || Number(v) > max) throw new Error(label + ' needs a whole number from 0 to ' + max + '.');
  return Number(v);
}
export function adapterOptions(settings) {
  const options = [];
  if (!settings?.target) return options;
  if (settings.explicitKind) options.push(['kind', settings.target]);
  const { fixed, merge, named, warm, cache, megabytes, clip } = settings;
  for (const row of fixed) {
    if (!row.path.trim()) throw new Error('Enter a path for each fixed adapter.');
    options.push(['lora', row.path.trim() + ':' + scaleOf(row, false)]);
  }
  if (settings.target === 'chat') {
    if (fixed.length && merge) options.push(['lora_merge', 'on']);
    return options;
  }

  const files = new Map();
  const ids = new Set();
  for (const row of named) {
    const id = row.id.trim();
    if (!/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/.test(id)) {
      throw new Error('Use 1 to 64 ASCII letters, digits, dots, underscores or hyphens for an adapter ID. Start with a letter or digit.');
    }
    if (ids.has(id)) throw new Error('Duplicate adapter ID ' + id + '.');
    const path = row.path.trim();
    if (!path) throw new Error('Enter the server path for ' + id + '.');
    ids.add(id);
    files.set(row.key, { id, path });
    options.push(['lora.' + id, path]);
  }
  const capacity = cache === '' ? 1 : count(cache, 'Mix cache', 16);
  if (cache !== '') options.push(['lora_cache', String(capacity)]);
  if (clip !== '') options.push(['clip_cache', String(count(clip, 'CLIP cache', 16))]);
  if (megabytes !== '') options.push(['lora_cache_mb', String(count(megabytes, 'Mix cache size', 2 ** 44 - 1))]);
  if (warm.length && megabytes !== '' && !Number(megabytes)) throw new Error('Prepared mixes need a positive cache size.');
  if (warm.length > capacity) throw new Error('Increase the mix cache to hold all ' + warm.length + ' prepared mixes.');

  const unique = new Set();
  const mixes = warm.map(({ layers }) => {
    if (layers.length < 1 || layers.length > 8) throw new Error('Use one to eight adapters per prepared mix.');
    const used = new Set();
    const key = [];
    const blend = layers.map(layer => {
      const named = files.get(layer.adapter);
      if (!named) throw new Error('Choose a registered adapter for each part of the mix.');
      if (used.has(named.id)) throw new Error('Use ' + named.id + ' only once in a mix.');
      used.add(named.id);
      const scale = scaleOf(layer, true);
      key.push([named.path, Math.fround(scale)]);
      return named.id + ':' + scale;
    });
    const signature = JSON.stringify(key);
    if (unique.has(signature)) throw new Error('Two prepared mixes use the same files and scales.');
    unique.add(signature);
    return blend.join('+');
  });
  if (mixes.length) options.push(['lora_warm', mixes.join('|')]);
  return options;
}
