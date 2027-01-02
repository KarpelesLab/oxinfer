import { appendMedia } from './files.js';
import { wavResult } from './audio.js';

export function stemLabel(name) {
  if (name.startsWith('no_')) return 'Without ' + name.slice(3);
  return name.charAt(0).toUpperCase() + name.slice(1);
}
export function stemName(item, index) {
  const name = item?.stem;
  return typeof name === 'string' && /^[a-zA-Z0-9_-]{1,80}$/.test(name) ? name : 'stem-' + (index + 1);
}

export function separationForm(api, model, file, options) {
  const body = new FormData();
  body.append('model', model);
  appendMedia(body, 'file', file);
  // Four stereo float32 tracks add up to about 81 MiB per minute.
  // In automatic mode stream the selected track on demand.
  if (api.files.reference(true)) body.append('file_mode', 'reference');
  for (const [key, value] of Object.entries(options)) {
    if (value !== '' && value != null) body.append(key, Array.isArray(value) ? value.join(',') : value);
  }
  return body;
}

export function separationResult(api, data, filename) {
  if (!Array.isArray(data?.data) || !data.data.length) throw new Error('The server returned no stems.');
  const base = filename?.replace(/\.[^.]+$/, '') || 'recording';
  const tracks = data.data.map((item, i) => {
    const stem = stemName(item, i);
    const name = base + '-' + stem + '.wav';
    const file = wavResult(api.files, item?.file_id ? item : item?.b64_json, name);
    return { label: stemLabel(stem), file, name };
  });
  return { tracks, rate: data.sample_rate, channels: data.channels, seconds: data.seconds, duration: data.duration };
}
