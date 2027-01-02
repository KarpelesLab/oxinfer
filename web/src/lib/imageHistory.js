import { expired, linkExpired } from './files.js';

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
    recent.push(item);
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
