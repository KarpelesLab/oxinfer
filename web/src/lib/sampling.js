// Optional controls common to raw completions and stored responses.
// Omit blank fields, preserving explicit zeroes for model overrides.
export const samplingFields = [
  ['top_p', 'Top-p', 0, 1, 0.05], ['top_k', 'Top-k', 0], ['min_p', 'Min-p', 0, 1, 0.05],
  ['repetition_penalty', 'Repetition penalty', 0, null, 'any'],
  ['no_repeat_ngram_size', 'No repeat n-gram', 0, 1000000],
];

export function samplingIssue(settings, stops) {
  for (const [key, label, min, max, step] of samplingFields) {
    const value = settings[key];
    if (value == null || value === '') continue;
    if (key === 'repetition_penalty' && value <= 0) return 'Repetition penalty must be positive.';
    if (!step && !Number.isSafeInteger(value)) return label + ' must be a whole number.';
    if (value < min || !Number.isFinite(value)) return label + ' must be at least ' + min + '.';
    if (max != null && value > max) return label + ' must be at most ' + max + '.';
  }
  return stops.length > 16 ? 'Use up to 16 stop sequences.' : '';
}
