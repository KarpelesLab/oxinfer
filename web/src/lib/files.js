import { encodeBase64 } from './binary.js';

// Native-only temporary files. Keep capabilities (signed URLs) in memory, scoped to
// this API client. A request body contains the immutable ID, never a signed URL.
export const LARGE_MEDIA = 1024 * 1024;

function validId(value) {
  if (typeof value !== 'string' || !/^file-[A-Za-z0-9_.:-]+$/.test(value)) throw new Error('Enter a file ID starting with file-.');
  return value;
}

export function signedUrl(value, base) {
  if (typeof value !== 'string' || !value) throw new Error('Missing signed file URL.');
  const url = new URL(value, base);
  if (url.origin !== base.origin || !['https:', 'http:'].includes(url.protocol) || url.username || url.password) {
    throw new Error('The file URL must belong to this server.');
  }
  return url.href;
}

export function expired(file) {
  return !!file.expires_at && Number(file.expires_at) * 1000 <= Date.now();
}

export function linkExpired(file, now = Date.now()) {
  return !!file.url_expires_at && Number(file.url_expires_at) * 1000 <= now;
}

// Some browsers omit a MIME type for Markdown and subtitles. Treat a
// known text extension as plain text only for files chosen on this device.
const textExtensions = ['.txt', '.md', '.markdown', '.csv', '.tsv', '.srt', '.vtt'];
export function acceptFiles(types) {
  return types.flatMap(type => {
    if (type === 'text') return ['text/plain', 'text/markdown', 'text/csv', ...textExtensions];
    return type.includes('/') || type.startsWith('.') ? type : type + '/*';
  }).join(',');
}
export function textFile(file) {
  if (file.type && !['application/octet-stream', 'application/x-subrip'].includes(file.type)) return file;
  if (!textExtensions.some(ext => file.name.toLowerCase().endsWith(ext))) return file;
  return new File([file], file.name, { type: 'text/plain', lastModified: file.lastModified });
}

export function appendMedia(form, key, file, filename) {
  if (file.file_id) form.append(key, validId(file.file_id));
  else if (filename && filename !== file.name) form.append(key, file, filename);
  else form.append(key, file);
}

export function mediaUrl(file) {
  return file.download_url || URL.createObjectURL(file);
}

export function releaseUrl(url) {
  if (url?.startsWith('blob:')) URL.revokeObjectURL(url);
}

export class TemporaryFiles {
  constructor(api) {
    this.api = api;
    this.reset();
  }

  reset() {
    this.mode = 'auto';
    this.items = [];
    this.uploads = new WeakMap();
  }

  get enabled() {
    return !!this.api.info?.features?.files;
  }

  get maxBytes() {
    return this.api.info?.features?.file_max_bytes;
  }

  // Old servers and ordinary small requests keep their original transport.
  wants(file) {
    return this.enabled && (this.mode === 'reference' || (this.mode === 'auto' && file.size >= LARGE_MEDIA));
  }

  reference(large = false) {
    return this.enabled && (this.mode === 'reference' || (large && this.mode === 'auto'));
  }

  remember(data, fallback = {}) {
    const id = validId(data.file_id || data.id);
    const download_url = signedUrl(data.download_url, this.api.base);
    const item = {
      file_id: id, download_url, expires_at: data.expires_at, url_expires_at: data.url_expires_at,
      name: fallback.name || data.filename || id,
      type: data.content_type || fallback.type || 'application/octet-stream',
      size: data.bytes ?? fallback.size,
    };
    if (expired(item)) throw new Error('This file has expired. Upload it again.');
    this.items = [item, ...this.items.filter((f) => f.file_id !== id && !expired(f))];
    return item;
  }

  async bytes(file, signal) {
    const item = linkExpired(file) ? await this.lookup(file.file_id, signal) : file;
    const response = await fetch(signedUrl(item.download_url, this.api.base), {
      signal, credentials: 'omit', redirect: 'error', referrerPolicy: 'no-referrer',
    });
    if (!response.ok) throw new Error(`Could not download ${item.name}.`);
    return response.arrayBuffer();
  }

  async lookup(id, signal) {
    const key = this.api.key;
    const data = await this.api.get('v1/files/' + encodeURIComponent(validId(id.trim())), { signal });
    if (key !== this.api.key) throw new Error('API key changed.');
    if (data.status && data.status !== 'ready') throw new Error('This file is not ready yet.');
    return this.remember(data);
  }

  async remove(id) {
    await this.api.raw('v1/files/' + encodeURIComponent(validId(id)), { method: 'DELETE' });
    this.items = this.items.filter((f) => f.file_id !== id);
  }

  cached(file) {
    const id = file.file_id || this.uploads.get(file);
    return id && this.items.find(v => v.file_id === id && !expired(v));
  }

  async reuse(file, signal) {
    const item = this.cached(file);
    if (!item) {
      if (!file.file_id) return file;
      throw new Error('This file has expired or was removed.');
    }
    return linkExpired(item) ? this.lookup(item.file_id, signal) : item;
  }

  async upload(file, signal, filename = file.name || 'upload') {
    const item = this.cached(file);
    if (item) return item;
    if (!file.size) throw new Error(`${filename} is empty.`);
    if (this.maxBytes && file.size > this.maxBytes) throw new Error(`${filename} exceeds this server’s upload limit.`);
    const key = this.api.key;
    const content_type = file.type || 'application/octet-stream';
    const pending = await this.api.post('v1/files', { filename, content_type, bytes: file.size }, { signal });
    const id = validId(pending.file_id || pending.id);
    try {
      // The signature is the authorization. Send the Blob as-is and never
      // forward the browser's API key or cookies to the signed endpoint.
      const r = await fetch(signedUrl(pending.upload_url, this.api.base), {
        method: 'PUT', body: file, signal, headers: { 'Content-Type': content_type },
        credentials: 'omit', redirect: 'error', referrerPolicy: 'no-referrer',
      });
      if (!r.ok) throw new Error((await r.json().catch(() => null))?.error?.message || `Upload failed (HTTP ${r.status}).`);
      const done = await r.json();
      if (key !== this.api.key) throw new Error('API key changed.');
      if ((done.file_id || done.id) !== id || done.status !== 'ready') throw new Error('Upload did not return a ready file.');
      const result = this.remember({ ...pending, ...done }, { name: filename, type: content_type, size: file.size });
      this.uploads.set(file, id);
      return result;
    } catch (e) {
      if (this.api.key === key) this.remove(id).catch(() => {});
      throw e;
    }
  }

  async input(file, signal, name) {
    if (file.file_id) {
      if (expired(file)) throw new Error(`${file.name} has expired. Upload it again.`);
      return validId(file.file_id);
    }
    return this.wants(file) ? (await this.upload(file, signal, name)).file_id : null;
  }

  async dataUrl(file, signal, name) {
    const id = await this.input(file, signal, name);
    if (id) return id;
    const bytes = new Uint8Array(await file.arrayBuffer());
    signal?.throwIfAborted();
    return `data:${file.type || 'application/octet-stream'};base64,${encodeBase64(bytes)}`;
  }

  png(value, name) {
    return typeof value === 'string' ? 'data:image/png;base64,' + value : this.remember(value, { name, type: 'image/png' }).download_url;
  }

  // Preserve repeated parts, including ordered image/video references.
  async form(body, signal) {
    if (!this.enabled || this.mode === 'inline') return body;
    const form = new FormData();
    for (const [k, v] of body) form.append(k, typeof v === 'string' ? v : (await this.input(v, signal)) || v);
    return form;
  }

  // Accept the legacy binary reply as well. This keeps mixed versions
  // of a cluster usable during an upgrade.
  async media(response, fallback) {
    if (response.headers.get('content-type')?.includes('application/json')) return this.remember(await response.json(), fallback);
    return response.blob();
  }
}
