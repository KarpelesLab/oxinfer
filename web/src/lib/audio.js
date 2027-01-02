// Microphone recording as a 16 kHz mono WAV file, which every speech-to-text model of the server
// reads (the browser's own recording formats vary: WebM / Opus, MP4 / AAC, Ogg).

import { appendMedia } from './files.js';
import { decodeBase64 } from './binary.js';

/// Starts recording; resolves to { stop(): Promise<Blob WAV>, cancel() }.
export async function startRecording(signal) {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error(window.isSecureContext ? 'This browser cannot record audio.' : 'Recording needs a secure page: open the GUI at http://localhost or over HTTPS.');
  }
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
  const end = () => stream.getTracks().forEach((t) => t.stop());
  let rec;
  const chunks = [];
  try {
    signal?.throwIfAborted();
    rec = new MediaRecorder(stream);
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    rec.start(250);
  } catch (e) {
    end();
    throw e;
  }
  function finish() {
    try {
      if (rec.state !== 'inactive') rec.stop();
    } finally {
      end();
    }
  }
  return {
    stop: () =>
      new Promise((resolve, reject) => {
        rec.onstop = () => resolve(toWav(new Blob(chunks, { type: rec.mimeType })));
        rec.onerror = (e) => reject(e.error || new Error('Recording failed.'));
        if (rec.state === 'inactive') {
          end();
          reject(new Error('The microphone stopped recording.'));
        } else finish();
      }),
    cancel: finish,
  };
}

/// Any audio the browser decodes, as a 16 kHz mono 16-bit WAV.
export async function toWav(blob, rate = 16000) {
  const ctx = new AudioContext();
  let buf;
  try {
    buf = await ctx.decodeAudioData(await blob.arrayBuffer());
  } finally {
    ctx.close();
  }
  const frames = Math.max(1, Math.ceil(buf.duration * rate));
  const off = new OfflineAudioContext(1, frames, rate);
  const src = off.createBufferSource();
  src.buffer = buf;
  src.connect(off.destination);
  src.start();
  const mono = (await off.startRendering()).getChannelData(0);
  return encodeWav(mono, rate);
}

function wavHeader(out, rate, bytes) {
  const str = (o, s) => [...s].forEach((c, i) => out.setUint8(o + i, c.charCodeAt(0)));
  str(0, 'RIFF');
  out.setUint32(4, 36 + bytes, true);
  str(8, 'WAVE');
  str(12, 'fmt ');
  out.setUint32(16, 16, true);
  out.setUint16(20, 1, true);
  out.setUint16(22, 1, true);
  out.setUint32(24, rate, true);
  out.setUint32(28, rate * 2, true);
  out.setUint16(32, 2, true);
  out.setUint16(34, 16, true);
  str(36, 'data');
  out.setUint32(40, bytes, true);
}

// Keep the original PCM16 bytes, including the values between the steps
// of a floating point conversion. Only the header needs a new allocation.
export function pcmWav(chunks, rate) {
  const bytes = chunks.reduce((n, chunk) => n + chunk.byteLength, 0);
  if (bytes > 0xffffffff - 36) throw new Error('The audio is too large for a WAV file.');
  const header = new DataView(new ArrayBuffer(44));
  wavHeader(header, rate, bytes);
  return new Blob([header, ...chunks], { type: 'audio/wav' });
}

export function encodeWav(samples, rate) {
  const out = new DataView(new ArrayBuffer(44 + samples.length * 2));
  wavHeader(out, rate, samples.length * 2);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    out.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([out], { type: 'audio/wav' });
}

// Inline audio may be a base64 string or an audio object. Batch results
// keep their index and timing alongside the temporary file descriptor.
export function wavResult(files, audio, name) {
  if (audio?.file_id) return files.remember(audio, { name, type: 'audio/wav' });
  const data = audio?.data ?? audio;
  if (typeof data !== 'string' || !data) throw new Error('The server returned no audio.');
  return new Blob([decodeBase64(data)], { type: 'audio/wav' });
}

// The JSON response carries both tracks. A single track can use a
// smaller binary response or raw float32 for an audio editor.
export function isolationBytes(duration, rate, format) {
  if (!(duration > 0 && rate > 0)) return undefined;
  const samples = Math.ceil(duration * rate);
  return format === 'pcm' ? samples * 4 : format === 'wav16' ? 44 + samples * 2 :
    (format === 'json' ? 2 : 1) * (58 + samples * 4);
}

export function isolationForm(api, model, file, options, large = false) {
  const body = new FormData();
  body.append('model', model);
  appendMedia(body, 'file', file);
  if (!options.response_format) body.append('response_format', 'json');
  if (api.files?.reference(large)) body.append('file_mode', 'reference');
  for (const [key, value] of Object.entries(options)) {
    if (value !== '') body.append(key, value);
  }
  return body;
}

export function isolationResult(api, data, options = {}) {
  if (options.response_format && options.response_format !== 'json') {
    const track = options.output;
    const raw = options.response_format === 'pcm';
    const name = track + (raw ? '.f32' : '.wav');
    if (data?.status === 'unavailable') throw new Error('This track expired or was removed.');
    const item = data instanceof Blob ? data : api.files.remember(data, { name, type: raw ? 'application/octet-stream' : 'audio/wav' });
    return { [track]: item, rate: options.output_sample_rate, format: options.response_format };
  }
  return {
    duration: data.duration, rate: data.sample_rate, seconds: data.seconds,
    voice: wavResult(api.files, data.voice, 'voice.wav'), background: wavResult(api.files, data.background, 'background.wav'),
  };
}

export async function isolate(api, model, file, options, signal, large = false) {
  const body = isolationForm(api, model, file, options, large);
  const response = await api.raw('v1/audio/isolations', { method: 'POST', body, signal });
  const json = body.get('response_format') === 'json' || response.headers.get('content-type')?.includes('application/json');
  return isolationResult(api, json ? await response.json() : await response.blob(), options);
}
