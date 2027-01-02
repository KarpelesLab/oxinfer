import { ref } from 'vue';
import { readSse } from './api.js';
import { pcmWav } from './audio.js';
import { decodeBase64 } from './binary.js';

export function readSpeech(response, signal, onPcm) {
  return readPcm(response, signal, onPcm, false);
}

export function readVoice(response, signal, onPcm, onText) {
  return readPcm(response, signal, onPcm, true, onText);
}

// Both SSE formats carry mono PCM16. A dropped connection or model
// error must not leave a partial clip in the completed results.
async function readPcm(response, signal, onPcm, chat, onText) {
  const chunks = [];
  let rate, done, failure, finish, samples = 0, text = '';
  await readSse(response, (event, data) => {
    if (event === 'comment') return;
    try {
      signal.throwIfAborted();
      if (chat && data === '[DONE]') return false;
      const frame = JSON.parse(data);
      if (frame.error) throw new Error(frame.error.message || 'Speech generation failed.');
      const choice = chat && frame.choices?.[0];
      if (chat && !choice) return;
      if (!chat && frame.type !== 'speech.audio.delta' && frame.type !== 'speech.audio.done') return;
      const part = chat ? choice.delta?.audio : frame;
      if (rate && part?.sample_rate != null && rate !== part.sample_rate) throw new Error('Audio sample rate changed during speech.');
      if (chat && part?.transcript) {
        text += part.transcript;
        onText?.(text);
      }
      if (chat ? choice.finish_reason : frame.type === 'speech.audio.done') {
        done = frame;
        if (chat) finish = choice.finish_reason;
      }
      const audio = chat ? part?.data : part.audio;
      if (!audio) return done ? false : undefined;
      rate = part.sample_rate ?? rate;
      if (!Number.isInteger(rate) || rate < 8000 || rate > 96000) {
        throw new Error('The server did not report a usable sample rate. Turn off live playback and try again.');
      }
      const pcm = decodeBase64(audio);
      if (pcm.byteLength % 2) throw new Error('Incomplete audio sample in speech stream.');
      if (!pcm.length) return;
      chunks.push(pcm);
      samples += pcm.length / 2;
      onPcm(pcm, rate, samples / rate);
      if (done) return false;
    } catch (e) {
      failure = e;
      return false;
    }
  });
  signal.throwIfAborted();
  if (failure) throw failure;
  if (!done) throw new Error('The speech stream ended before the clip was complete.');
  if (!samples) throw new Error('The speech stream returned no samples.');
  const tokens = chat ? done.usage?.completion_tokens : done.usage?.output_tokens;
  return { wav: pcmWav(chunks, rate), rate, duration: samples / rate, tokens, text, finish };
}

export function useSpeechPreview() {
  const playing = ref(false);
  const received = ref(0);
  let preview;
  function stopPreview() {
    preview?.close();
    preview = null;
    playing.value = false;
  }
  function startPreview(stream) {
    stopPreview();
    received.value = 0;
    if (!stream) return;
    // Request the audio device during the click, before any network await.
    try {
      preview = new SpeechPreview(() => { playing.value = false; });
      playing.value = true;
    } catch {
      // An unavailable speaker must not prevent generation or download.
    }
  }
  function addPcm(pcm, rate, duration) {
    preview?.push(pcm, rate);
    received.value = duration;
  }
  return { playing, received, startPreview, stopPreview, addPcm, finishPreview: () => preview?.finish() };
}

// Schedule about a second ahead. A server can send a whole utterance in
// one event. Only convert the next half second to a float buffer at a time.
class SpeechPreview {
  constructor(onClose) {
    this.onClose = onClose;
    this.context = new AudioContext();
    this.queue = [];
    this.sources = new Set();
    this.next = 0;
    this.context.resume().catch(() => this.close());
  }

  push(bytes, rate) {
    if (!this.context) return;
    this.queue.push({ bytes, rate, offset: 0 });
    this.pump();
  }

  finish() {
    this.done = true;
    this.pump();
  }

  pump() {
    const ctx = this.context;
    if (!ctx) return;
    try {
      while (this.queue.length && this.next < ctx.currentTime + .75) {
        const block = this.queue[0];
        const { bytes, rate, offset } = block;
        const size = Math.min((bytes.length - offset) / 2, Math.ceil(rate / 2));
        const view = new DataView(bytes.buffer, bytes.byteOffset + offset, size * 2);
        const buffer = ctx.createBuffer(1, size, rate);
        const samples = buffer.getChannelData(0);
        for (let i = 0; i < size; i++) samples[i] = view.getInt16(i * 2, true) / 32768;
        block.offset += size * 2;
        if (block.offset === bytes.length) this.queue.shift();
        const node = ctx.createBufferSource();
        node.buffer = buffer;
        node.connect(ctx.destination);
        this.sources.add(node);
        node.onended = () => {
          node.disconnect();
          this.sources.delete(node);
          this.pump();
        };
        if (this.next <= ctx.currentTime) this.next = ctx.currentTime + .04;
        node.start(this.next);
        this.next += buffer.duration;
      }
      if (this.done && (!this.sources.size || ctx.state !== 'running')) this.close();
    } catch {
      // A missing audio device should not interrupt the server or WAV.
      this.close();
    }
  }

  close() {
    const ctx = this.context;
    if (!ctx) return;
    this.context = null;
    for (const node of this.sources) {
      node.onended = null;
      node.disconnect();
    }
    this.sources.clear();
    this.queue.length = 0;
    ctx.close().catch(() => {});
    this.onClose();
  }
}
