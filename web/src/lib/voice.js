// /v1/chat/completions with audio output accepts only these sampling
// settings. Haru stops on silence. LFM3-Omni counts speech and text slots.
const common = [
  { key: 'temperature', label: 'Temperature', min: 0, max: 2, step: .05 },
  { key: 'top_k', label: 'Top-k', min: 0 },
  { key: 'seed', label: 'Seed', min: 0, placeholder: 'random' },
];
const haru = [
  { key: 'max_reply_seconds', label: 'Longest answer (s)', min: .1, step: .1, placeholder: '12' },
  { key: 'end_silence_seconds', label: 'End after silence (s)', min: .1, step: .1, placeholder: '2' },
  { key: 'top_p', label: 'Top-p', min: 0, max: 1, step: .05 },
  ...common,
];
const omni = [
  { key: 'max_tokens', label: 'Max reply slots', min: 1 },
  ...common,
];
export function voiceFields(family) {
  return family === 'haru' ? haru : family === 'lfm3_omni' ? omni : common;
}

export function voiceOptions(fields, values) {
  const options = {};
  for (const { key, label, min, max, step } of fields) {
    const n = values[key];
    if (n == null || n === '') continue;
    if (!step && !Number.isSafeInteger(n)) return { error: label + ' must be a whole number up to 9007199254740991.' };
    if (!Number.isFinite(n) || n < min || (max != null && n > max)) {
      return { error: label + (max == null ? ' must be at least ' + min : ' must be between ' + min + ' and ' + max) + '.' };
    }
    options[key] = n;
  }
  return { options };
}
