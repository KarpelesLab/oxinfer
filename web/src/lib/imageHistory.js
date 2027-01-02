import { expired, linkExpired } from './files.js';

// Snapshot the submitted options, including ordered adapters, before the
// user can edit them. Keep only the media representation used by HttpImage.
// An immutable Blob can be shared. A temporary file needs no signed URL.
export function imageReplay(input) {
  let bytes = 0;
  let expires = 0;
  function copy(value) {
    if (value == null) return value;
    if (typeof value === 'string') {
      bytes += value.length * 2;
      return value;
    }
    if (typeof value !== 'object') return value;
    if (value.file_id) {
      if (value.expires_at) expires = Math.min(expires || Infinity, Number(value.expires_at));
      return { file_id: copy(value.file_id), name: copy(value.name), expires_at: value.expires_at };
    }
    if (value instanceof Blob) {
      bytes += value.size;
      return value;
    }
    if (value.original instanceof Blob) return copy(value.original);
    if (Array.isArray(value)) return value.map(copy);
    return Object.fromEntries(Object.entries(value).map(([key, child]) => [key, copy(child)]));
  }
  const request = copy(input);
  return { request, bytes, expires };
}

// Entries are kept only in the active tab. The current output is always
// visible, even when a single inline batch exceeds the history budget.
export function addImageResult(previous, entry, limit = 32 * 1024 * 1024) {
  const recent = [];
  let total = 0;
  for (const item of [entry, ...previous]) {
    const urls = item.layers || item.batch?.map(v => v.url) || [item.url];
    // Count each encoded PNG once, including non-selected batch variants.
    total += urls.reduce((sum, url) => sum + url.length, 0);
    total += item.description.length * 2;
    if (recent.length && (recent.length >= 12 || total > limit)) break;
    if (item.replay && total + item.replay.bytes > limit) {
      // Retain the visible output even if its source media is too large.
      recent.push({ ...item, replay: null });
    } else {
      total += item.replay?.bytes || 0;
      recent.push(item);
    }
  }
  return recent;
}

export function initialLayout(layers) {
  return layers.map((_, id) => ({ id, opacity: 100, show: true }));
}

// Keep the ID associated with the output even after the Files view has
// refreshed its download link. Never fall back to sending a signed URL.
export function resultFile(entry, url) {
  return entry.files?.find(f => f.download_url === url);
}

export async function refreshImageLinks(entry, files, signal) {
  for (const file of entry.files || []) {
    if (expired(file)) throw new Error('This image has expired. Its prompt and seed are still available.');
    if (!linkExpired(file)) continue;
    const renewed = await files.lookup(file.file_id, signal);
    signal?.throwIfAborted();
    if (renewed.file_id !== file.file_id) throw new Error('The file ID changed while refreshing the image.');
    const old = file.download_url;
    const next = renewed.download_url;
    if (entry.url === old) entry.url = next;
    for (const item of entry.batch || []) if (item.url === old) item.url = next;
    if (entry.layers) entry.layers = entry.layers.map(url => url === old ? next : url);
    Object.assign(file, renewed);
  }
}
