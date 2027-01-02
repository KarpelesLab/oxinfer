import { wavResult } from './audio.js';
import { appendMedia } from './files.js';

export const regionsPath = 'v1/audio/segments';
export const pageLimit = 4096;
export const regionDefaults = {
  mode: 'speech', threshold: .5, neg_threshold: '', min_speech_duration: .1, min_silence_duration: .1,
  merge_gap: .7, pad: .2, max_duration: 30, probabilities: false, clips: false, clip_limit: 32,
};
export function regionSettings(fields) {
  const options = { ...fields };
  const inRange = (n, lo, hi) => Number.isFinite(n) && n >= lo && n <= hi;
  if (!inRange(fields.threshold, 0, 1)) return { error: 'The speech threshold must be between 0 and 1.' };
  if (fields.neg_threshold === '') delete options.neg_threshold;
  else if (!inRange(fields.neg_threshold, 0, fields.threshold)) return { error: 'The end threshold must be between zero and the speech threshold.' };
  if (![fields.min_speech_duration, fields.min_silence_duration].every(n => inRange(n, 0, 60))) {
    return { error: 'Minimum speech and silence must be between 0 and 60 seconds.' };
  }
  if (fields.mode === 'chunks') {
    if (![fields.merge_gap, fields.pad].every(n => inRange(n, 0, 10))) return { error: 'Merge gap and padding must be between 0 and 10 seconds.' };
    if (!inRange(fields.max_duration, 1, 300)) return { error: 'Choose a chunk length between 1 and 300 seconds.' };
    const min = Math.max(2 * fields.pad, fields.merge_gap) + .5;
    if (fields.max_duration < min) return { error: 'Increase chunk length to at least ' + Number(min.toFixed(3)) + ' seconds for this padding and merge gap.' };
  } else {
    delete options.merge_gap;
    delete options.pad;
    delete options.max_duration;
  }
  if (!fields.clips) delete options.clip_limit;
  else if (!Number.isInteger(fields.clip_limit) || !inRange(fields.clip_limit, 1, 32)) return { error: 'Request between 1 and 32 clips at a time.' };
  return { options };
}

export function regionForm(api, model, file, options) {
  const body = new FormData();
  body.append('model', model);
  appendMedia(body, 'file', file);
  if (api.files.reference(options.clips || options.probabilities)) body.append('file_mode', 'reference');
  for (const [key, value] of Object.entries(options)) if (value != null) body.append(key, value);
  return body;
}

export const regionName = index => 'speech-' + String(index + 1).padStart(4, '0') + '.wav';

export function readProbabilities(values) {
  if (!Array.isArray(values) || !values.every(v => Number.isFinite(v) && v >= 0 && v <= 1)) {
    throw new Error('Invalid frame probabilities.');
  }
  return values;
}

// Preserve only timing metadata for export. Files may have expired
// independently. A bad link must not hide the other clips or timings.
export function readRegions(data, files) {
  if (!Array.isArray(data?.segments) || !Number.isFinite(data.duration) || data.duration < 0) throw new Error('The server returned no speech timings.');
  const offset = data.offset ?? 0;
  if (!Number.isSafeInteger(offset) || offset < 0) throw new Error('Invalid speech region offset.');
  const rows = data.segments.map((segment, i) => {
    const row = { index: offset + i, start: segment.start, end: segment.end };
    if (!Number.isFinite(row.start) || !Number.isFinite(row.end) || row.start < 0 || row.end <= row.start) throw new Error('Invalid speech interval.');
    if (segment.file_id || segment.b64_json) {
      try {
        if (segment.status === 'unavailable') throw new Error('Clip unavailable or expired.');
        row.file = wavResult(files, segment.file_id ? segment : segment.b64_json, regionName(row.index));
      } catch (e) {
        row.error = e.message;
      }
    }
    return row;
  });
  let seriesFile, seriesError, series;
  try {
    if (data.probabilities != null) series = readProbabilities(data.probabilities);
    else if (data.probabilities_file?.file_id) {
      if (data.probabilities_file.status === 'unavailable') throw new Error('Probabilities unavailable or expired.');
      seriesFile = files.remember(data.probabilities_file, { name: 'speech-probabilities.json', type: 'application/json' });
    }
  } catch (e) {
    seriesError = e.message;
  }
  return {
    rows, offset, total: data.total ?? rows.length, duration: data.duration, seconds: data.seconds,
    next: data.next_offset, nextClip: data.next_clip_offset, clipOffset: data.clip_offset,
    step: data.step_seconds, series, seriesFile, seriesError,
  };
}

export function regionExport(result, format, series) {
  const segments = result.rows.map(({ start, end }) => ({ start, end }));
  if (format === 'csv') {
    const rows = segments.map(({ start, end }, i) => [result.offset + i + 1, start, end].join(','));
    return new Blob([['region,start_seconds,end_seconds', ...rows].join('\r\n') + '\r\n'], { type: 'text/csv' });
  }
  return new Blob([JSON.stringify({
    duration: result.duration, offset: result.offset, total: result.total, segments,
    step_seconds: result.step, probabilities: series || undefined,
  })], { type: 'application/json' });
}

// Display a bounded number of SVG columns even for hour-long inputs.
// Keep the peak in a column so short bursts remain visible when zoomed out.
export function probabilityPath(series, duration, step) {
  if (!series?.length || !duration) return '';
  const bins = new Float32Array(Math.min(960, series.length));
  const scale = step > 0 ? step / duration : 1 / series.length;
  for (let i = 0; i < series.length; ++i) {
    const k = Math.min(bins.length - 1, Math.floor(i * scale * bins.length));
    bins[k] = Math.max(bins[k], Math.min(series[i], 1));
  }
  let path = 'M0 60';
  for (let i = 0; i < bins.length; i++) path += 'V' + Math.round(60 * (1 - bins[i])) + 'H' + Math.round((i + 1) * 960 / bins.length);
  return path + 'V60Z';
}

export function intervalsPath(rows, duration, hasProbabilities = false) {
  if (!rows.length || !duration) return '';
  const top = hasProbabilities ? 64 : 10;
  const bottom = hasProbabilities ? 76 : 70;
  return rows.map(({ start, end }) => 'M' + Math.floor(start / duration * 960) + ' ' + top + 'H' +
    Math.ceil(end / duration * 960) + 'V' + bottom + 'H' + Math.floor(start / duration * 960) + 'Z').join('');
}
