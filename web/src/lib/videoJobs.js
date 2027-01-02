import { validSeed } from './seed.js';

// The server resolves the host and enforces its destination policy.
// Never probe the URL from the browser or include it in an error.
export function callbackIssue(value) {
  const url = value.trim();
  if (!url) return '';
  if (url.length > 2048 || /[^\x20-\x7e]/.test(url)) return 'Use up to 2,048 ASCII characters in the URL.';
  try {
    const parsed = new URL(url);
    if (!/^https:\/\/[^/]/i.test(url) || /[\s\\]/.test(url) || parsed.protocol !== 'https:') return 'Enter a full HTTPS URL.';
    if (parsed.username || parsed.password || url.includes('#')) return 'Remove the username, password or fragment from the URL.';
    return '';
  } catch {
    return 'Enter a full HTTPS URL.';
  }
}

export function videoSeed(job) {
  const value = job?.seed_str ?? (Number.isSafeInteger(job?.seed) ? String(job.seed) : null);
  return typeof value === 'string' && validSeed(value) ? value : null;
}

export function running(job) {
  return job?.status === 'queued' || job?.status === 'in_progress';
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

// Events and list responses race. Never regress a terminal status or
// send the progress meter backwards when an earlier poll arrives late.
export function currentJob(live, next) {
  if (live && running(next) && (!running(live) || live.progress > next.progress ||
    (live.status === 'in_progress' && next.status === 'queued'))) return live;
  if (next.callback_url !== undefined || next.callback_secret !== undefined) {
    const { callback_url, callback_secret, ...job } = next;
    return job;
  }
  return next;
}
