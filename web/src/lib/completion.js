import { readSse } from './api.js';
import { fmtStage, repaint } from './chat.js';

// Raw completions stream a single choice. A delayed score (for example
// after a stop prefix) may arrive in a frame with no visible text.
export async function readCompletion(response, signal, onText, onStage) {
  let text = '', usage, finish, failure, logprobs;
  const paint = repaint(() => onText(text));
  try {
    await readSse(response, (event, data) => {
      if (event === 'comment') return;
      if (data === '[DONE]') return false;
      try {
        signal.throwIfAborted();
        const chunk = JSON.parse(data);
        if (chunk.error) throw new Error(chunk.error.message || 'Completion failed.');
        if (event === 'progress') {
          onStage(fmtStage(chunk));
          return;
        }
        if (chunk.usage) usage = chunk.usage;
        const item = chunk.choices?.[0];
        if (!item) return;
        if (item.finish_reason) finish = item.finish_reason;
        if (item.text) {
          text += item.text;
          paint.request();
        }
        if (item.logprobs?.tokens?.length) {
          logprobs ??= { tokens: [], token_logprobs: [], top_logprobs: [], text_offset: [] };
          for (const key of Object.keys(logprobs)) {
            for (const value of item.logprobs[key]) logprobs[key].push(value);
          }
        }
      } catch (e) {
        failure = e;
        return false;
      }
    });
    signal.throwIfAborted();
    if (failure) throw failure;
    if (!finish) throw new Error('The stream ended before the completion finished.');
    return { usage, choices: [{ index: 0, text, logprobs, finish_reason: finish }] };
  } finally {
    paint.flush();
  }
}
