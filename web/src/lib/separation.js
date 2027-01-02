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

// Follow the model's segment stride and evenly spaced shifts. Count the
// passes of a fine-tuned bag even when requesting a subset of stems.
export function estimateSeparation(duration, tracks, options, model) {
  if (!duration || !tracks) return null;
  const rate = model?.sample_rate || 44100;
  const samples = Math.ceil(duration * rate);
  const bytes = ((options.pcm16 ? 44 : 58) + samples * 2 * (options.pcm16 ? 2 : 4)) * tracks;
  const segment = Math.floor((options.segment || model?.segment || 7.8) * rate);
  const stride = Math.max(1, Math.floor((1 - options.overlap) * segment));
  const shifts = options.shifts;
  const half = Math.floor(rate / 2);
  let passes = 0;
  let tooLong = false;
  if (Number.isInteger(shifts) && shifts >= 0 && shifts <= 10) {
    for (let i = 0; i < Math.max(1, shifts); ++i) {
      const length = samples + (shifts ? half - Math.floor((2 * i + 1) * half / (2 * shifts)) : 0);
      passes += options.split ? Math.ceil(length / stride) : 1;
      if (!options.split && length > segment) tooLong = true;
    }
  }
  if (/htdemucs[_-]ft/i.test(model?.source || model?.id)) passes *= 4;
  return { bytes, passes, tooLong };
}
