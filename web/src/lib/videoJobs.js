import { validSeed } from './seed.js';

export function videoSeed(job) {
  const value = job?.seed_str ?? (Number.isSafeInteger(job?.seed) ? String(job.seed) : null);
  return typeof value === 'string' && validSeed(value) ? value : null;
}

// Only keep requests made in this tab. Preserve duplicate fields, media
// order and the requested step count. A job's final dimensions, frame
// count and progress steps can differ from the input parameters.
export function saveReplay(previous, job, request, budget = 32 * 1024 * 1024) {
  const result = new Map(previous);
  result.delete(job.id);
  const seed = videoSeed(job);
  if (seed === null) return result;
  const form = new FormData();
  let bytes = 0;
  for (const [key, value] of request) {
    // A notification belongs only to the submission that requested it.
    if (key === 'callback_url' || key === 'callback_secret') continue;
    bytes += typeof value === 'string' ? value.length * 2 : value.size;
    if (bytes > budget) return result;
    form.append(key, value);
  }
  form.set('seed', seed);
  result.set(job.id, { form, bytes });
  let total = 0;
  for (const item of result.values()) total += item.bytes;
  while (result.size > 8 || total > budget) {
    const oldest = result.keys().next().value;
    total -= result.get(oldest).bytes;
    result.delete(oldest);
  }
  return result;
}
