import assert from 'node:assert/strict';
import { decodingDefaults, decodingOptions, fallbackSettings } from '../src/lib/transcription.js';

const whisper = { whisper: true, search: true, seedable: true, multiple: true };
const small = { small: true, seedable: true };
const parsed = (settings, family = whisper) => decodingOptions({ ...decodingDefaults(), ...settings }, family);
for (const family of [whisper, small, { seedable: true }, { search: true }, {}]) {
  assert.deepEqual(parsed({}, family), { options: {} });
}
const invalid = [
  { beam_size: 33 }, { beam_size: .5 }, { beam_size: 3, patience: .1 }, { best_of: 0 }, { length_penalty: -.01 },
  { temperatures: '0, x' }, { temperatures: '0, 0.1,' }, { temperatures: '0,0,0,0,0,0,0,0,0,0,0' },
  { temperatures: '.5,2.001' }, { compression_ratio_threshold: 0 }, { logprob_threshold: .01 },
  { no_speech_threshold: 0 }, { logprob_threshold: -1, no_speech_threshold: 1.1 },
  { seed: '18446744073709551616' }, { seed: '1.5' }, { max_new_tokens: 449 }, { batch_size: 33 },
  ...['', '0,', '-1', '1.5', '4294967296'].map(suppress_tokens => ({ suppress: 'custom', suppress_tokens })),
];
for (const settings of invalid) assert.ok(parsed(settings).error, JSON.stringify(settings));
for (const settings of [{ top_p: 1.1 }, { top_k: 1.1 }, { max_tokens: 0 }, { max_tokens: 16384 }]) {
  assert.ok(parsed(settings, small).error, JSON.stringify(settings));
}
const advanced = {
  ...fallbackSettings,
  temperature: 1, beam_size: 2, patience: 1, best_of: 2, length_penalty: 0,
  seed: '18446744073709551615', suppress: 'none', suppress_tokens: '0,1', suppress_blank: false,
  prefix: 'Start', condition_on_prev_tokens: true, batch_size: 4, max_new_tokens: 448,
  top_p: 0, top_k: 0, max_tokens: 16383,
};
assert.deepEqual(parsed(advanced).options, {
  temperatures: '0,0.2,0.4,0.6,0.8,1', compression_ratio_threshold: 2.4, logprob_threshold: -1, no_speech_threshold: .6,
  beam_size: 2, patience: 1, best_of: 2, length_penalty: 0,
  seed: advanced.seed, suppress_tokens: '[]', suppress_blank: false,
  prefix: 'Start', condition_on_prev_tokens: true, batch_size: 4, max_new_tokens: 448,
});
assert.deepEqual(parsed(advanced, small).options, { temperature: 1, seed: advanced.seed, top_p: 0, top_k: 0, max_tokens: 16383 });
assert.deepEqual(parsed(advanced, { seedable: true }).options, { temperature: 1, seed: advanced.seed });
assert.deepEqual(parsed(advanced, { seedable: true, nemotron: true }).options, { temperature: 1, seed: advanced.seed, max_new_tokens: 448 });
assert.deepEqual(parsed({ ...advanced, max_new_tokens: 4096 }, { seedable: true, cohere: true }).options,
  { temperature: 1, seed: advanced.seed, max_new_tokens: 4096, suppress_tokens: '[]' });
assert.ok(parsed({ max_new_tokens: 4097 }, { cohere: true }).error);
assert.deepEqual(parsed(advanced, { search: true }).options, { temperature: 1, best_of: 2, length_penalty: 0 });
assert.deepEqual(parsed({ batch_size: 9, beam_size: 2, temperatures: '.4,.6' }, { ...whisper, multiple: false }).options, { temperatures: '0.4,0.6' });
console.log('Whisper search, fallback, token suppression, batch limits and ZONOS3 sampling passed.');
