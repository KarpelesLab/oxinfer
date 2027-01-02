// The browser can settle a microphone request after its page has gone
// away. Each attempt owns its permission request, timer and WAV conversion.
import { onBeforeUnmount, onDeactivated, ref, shallowRef } from 'vue';
import { startRecording } from './audio.js';

export function useRecorder(error, accept) {
  const recording = shallowRef(null);
  const preparing = ref('');
  const recSecs = ref(0);
  let current, timer;

  function cancel() {
    current?.abort();
    current = null;
    clearInterval(timer);
    recording.value?.cancel();
    recording.value = null;
    preparing.value = '';
  }
  onDeactivated(cancel);
  onBeforeUnmount(cancel);

  async function record() {
    if (current) return;
    current = new AbortController();
    const { signal } = current;
    error.value = '';
    preparing.value = 'Waiting for microphone access…';
    try {
      const mic = await startRecording(signal);
      if (signal.aborted) return mic.cancel();
      recording.value = mic;
      preparing.value = '';
      recSecs.value = 0;
      const start = performance.now();
      timer = setInterval(() => (recSecs.value = (performance.now() - start) / 1000), 200);
    } catch (e) {
      if (signal.aborted) return;
      cancel();
      error.value = e.message || String(e);
    }
  }

  async function stopRecording() {
    const mic = recording.value;
    if (!mic) return;
    const { signal } = current;
    clearInterval(timer);
    recording.value = null;
    preparing.value = 'Preparing recording…';
    try {
      const blob = await mic.stop();
      if (!signal.aborted) accept(blob);
    } catch (e) {
      if (!signal.aborted) error.value = `The recording could not be read (${e.message || e}).`;
    } finally {
      if (!signal.aborted) cancel();
    }
  }

  return { recording, preparing, recSecs, record, stopRecording, cancel };
}
