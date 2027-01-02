import { validSeed } from './seed.js';
import { appendMedia } from './files.js';

// Language detection, recognition and translation all accept the same
// ordered multipart array, including a mix of file IDs and local clips.
export async function appendRecordings(form, api, recordings, signal) {
  for (const { blob, name } of recordings) {
    const id = await api.files.input(blob, signal, name);
    signal.throwIfAborted();
    if (id) form.append('file', id);
    else appendMedia(form, 'file', blob, name);
  }
}

export const fallbackSettings = {
  temperatures: '0, 0.2, 0.4, 0.6, 0.8, 1',
  compression_ratio_threshold: 2.4, logprob_threshold: -1, no_speech_threshold: .6,
};

export function decodingDefaults() {
  return {
    temperature: 0, beam_size: '', patience: '', best_of: '', length_penalty: '',
    temperatures: '', compression_ratio_threshold: '', logprob_threshold: '', no_speech_threshold: '',
    condition_on_prev_tokens: false, prefix: '', suppress: 'default', suppress_tokens: '', suppress_blank: true,
    max_new_tokens: '', batch_size: '', seed: '', max_tokens: '', top_k: '', top_p: '',
  };
}

const csv = raw => raw.split(',').map(s => s.trim());
const decimal = s => /^(?:\d+\.?\d*|\.\d+)$/.test(s);
const between = (v, a, b) => Number.isFinite(v) && v >= a && v <= b;
const whole = (v, a, b) => between(v, a, b) && Number.isSafeInteger(v);

export function usesBeam(d, whisper) {
  return whisper && d.temperatures.trim() ? csv(d.temperatures).some(s => decimal(s) && Number(s) === 0) : !d.temperature;
}

// The server has a shared multipart endpoint but separate decoders. Never
// carry hidden options from a different checkpoint, task or batch mode.
export function decodingOptions(d, { search, whisper, small, multiple, seedable, cohere, nemotron }) {
  const options = {};
  const fail = error => ({ error });
  if (whisper && d.temperatures.trim()) {
    const values = csv(d.temperatures);
    if (values.length > 10 || !values.every(v => decimal(v) && between(Number(v), 0, 2))) {
      return fail('Enter one to ten temperatures from 0 to 2, separated by commas.');
    }
    options.temperatures = values.map(Number).join(',');
  } else if (d.temperature !== '' && d.temperature !== 0) {
    if (!between(d.temperature, 0, 2)) return fail('Choose a temperature between 0 and 2.');
    options.temperature = d.temperature;
  }
  if (search) {
    if (usesBeam(d, whisper) && d.beam_size !== '') {
      if (!whole(d.beam_size, 1, 32)) return fail('Choose a beam size from 1 to 32.');
      options.beam_size = d.beam_size;
      if (d.patience !== '') {
        if (!Number.isFinite(d.patience) || d.beam_size * d.patience <= .5) return fail('Increase beam patience so at least one hypothesis remains.');
        options.patience = d.patience;
      }
    }
    if (d.best_of !== '') {
      if (!whole(d.best_of, 1, 32)) return fail('Best of must be a whole number from 1 to 32.');
      options.best_of = d.best_of;
    }
    if (d.length_penalty !== '') {
      if (!between(d.length_penalty, 0, 1)) return fail('Choose a length penalty between 0 and 1.');
      options.length_penalty = d.length_penalty;
    }
  }
  if (seedable && d.seed !== '') {
    if (!validSeed(d.seed)) return fail('Choose a whole seed from 0 to 18446744073709551615.');
    options.seed = d.seed;
  }
  if (whisper) {
    if (d.prefix.trim()) options.prefix = d.prefix.trim();
    if (d.condition_on_prev_tokens) options.condition_on_prev_tokens = true;
    if (!d.suppress_blank) options.suppress_blank = false;
  }
  if (whisper || cohere) {
    if (d.suppress === 'custom') {
      const ids = csv(d.suppress_tokens);
      if (!ids.every(v => /^\d+$/.test(v) && whole(Number(v), 0, 4294967295))) {
        return fail('Enter nonnegative token IDs separated by commas.');
      }
      options.suppress_tokens = ids.map(Number).join(',');
    } else if (d.suppress === 'none') options.suppress_tokens = '[]';
  }
  if ((whisper || cohere || nemotron) && d.max_new_tokens !== '') {
    const limit = whisper ? 448 : 4096;
    if (!whole(d.max_new_tokens, 1, limit)) return fail('Choose 1 to ' + limit + ' new tokens.');
    options.max_new_tokens = d.max_new_tokens;
  }
  if (whisper) {
    if (multiple && d.batch_size !== '') {
      if (!whole(d.batch_size, 1, 32)) return fail('Choose 1 to 32 recordings to decode together.');
      options.batch_size = d.batch_size;
    }
    if (d.compression_ratio_threshold !== '') {
      if (!Number.isFinite(d.compression_ratio_threshold) || d.compression_ratio_threshold <= 0) return fail('The compression ratio must be positive.');
      options.compression_ratio_threshold = d.compression_ratio_threshold;
    }
    if (d.logprob_threshold !== '') {
      if (!Number.isFinite(d.logprob_threshold) || d.logprob_threshold > 0) return fail('The log probability threshold must be zero or negative.');
      options.logprob_threshold = d.logprob_threshold;
    }
    if (d.no_speech_threshold !== '') {
      if (!between(d.no_speech_threshold, 0, 1)) return fail('Choose a silence threshold between 0 and 1.');
      if (d.logprob_threshold === '') return fail('Set a log probability threshold to skip silence.');
      options.no_speech_threshold = d.no_speech_threshold;
    }
  }
  if (small) {
    if (d.max_tokens !== '') {
      if (!whole(d.max_tokens, 1, 16383)) return fail('Choose 1 to 16383 output tokens.');
      options.max_tokens = d.max_tokens;
    }
    if (d.top_p !== '') {
      if (!between(d.top_p, 0, 1)) return fail('Top P must be between 0 and 1.');
      options.top_p = d.top_p;
    }
    if (d.top_k !== '') {
      if (!whole(d.top_k, 0, Number.MAX_SAFE_INTEGER)) return fail('Top K must be a nonnegative whole number.');
      options.top_k = d.top_k;
    }
  }
  return { options };
}
