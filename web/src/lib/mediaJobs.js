import { stemName } from './separation.js';

export const textJobs = {
  '/v1/ocr': 'Text recognition',
  '/v1/audio/transcriptions': 'Transcription or emotion',
  '/v1/audio/translations': 'Speech translation',
  '/v1/audio/languages': 'Spoken language identification',
  '/v1/audio/answers': 'Audio questions',
};
export const labels = {
  ...textJobs,
  '/v1/images/world': '3D panorama', '/v1/images/segment': 'Segmentation',
  '/v1/images/depth': 'Image depth', '/v1/videos/depth': 'Video depth',
  '/v1/images/edits': 'Image edit', '/v1/images/generations': 'Image generation',
  '/v1/audio/speech': 'Speech', '/v1/audio/isolations': 'Voice isolation',
  '/v1/audio/separations': 'Source separation', '/v1/audio/segments': 'Speech regions',
};
export function jobLabel(job) {
  return [labels[job.endpoint] || 'Media', job.model].filter(Boolean).join(' · ');
}

// Copy only known result fields. Never expose a signed URL from the raw
// JSON until the same-origin check in TemporaryFiles.remember succeeds.
export function mediaOutputs(job, files) {
  const outputs = [];
  const data = job.result;
  if (!data) return outputs;
  function add(value, name, note) {
    if (!value?.file_id) return;
    const row = { name, note };
    try {
      if (value.status === 'unavailable') throw new Error('This file expired or was removed.');
      row.file = files.remember(value, { name });
    } catch (e) {
      row.error = e.message;
    }
    outputs.push(row);
  }

  const type = data.content_type;
  if (job.endpoint === '/v1/images/world') {
    const ext = { 'model/gltf-binary': 'glb', 'application/ply': 'ply', 'application/vnd.oxinfer.viewer': 'html',
      'application/vnd.oxinfer.radial-f32': 'f32', 'text/html': 'html' }[type];
    add(data, 'world.' + (ext || 'bin'));
  } else if (job.endpoint === '/v1/videos/depth') add(data, type === 'video/mp4' ? 'depth.mp4' : 'depth.f32');
  else if (job.endpoint === '/v1/images/depth') add(data, type === 'image/png' ? 'depth.png' : 'depth.f32');
  else if (job.endpoint === '/v1/images/segment') add(data, 'mask.png');
  else if (job.endpoint === '/v1/audio/isolations') add(data, type === 'application/octet-stream' ? 'isolated.f32' : 'isolated.wav');
  else if (job.endpoint === '/v1/audio/speech') add(data, type === 'audio/pcm' ? 'speech.pcm' : 'speech.wav');
  add(data.png, 'depth.png');
  add(data.png16, 'inverse-depth.png');
  add(data.depth, 'depth.f32');
  add(data.voice, 'voice.wav');
  add(data.background, 'background.wav');
  if (Array.isArray(data.instances)) data.instances.forEach((item, i) => {
    const note = Number.isFinite(item.score) ? Math.round(100 * item.score) + '% confidence' : '';
    add(item.mask, `mask-${i + 1}.png`, note);
  });
  if (!Array.isArray(data.data)) return outputs;
  const items = job.endpoint === '/v1/audio/speech' ? [...data.data].sort((a, b) => a.index - b.index) : data.data;
  items.forEach((item, i) => {
    if (job.endpoint === '/v1/audio/speech') add(item, `speech-${(item.index ?? i) + 1}.${item.content_type === 'audio/pcm' ? 'pcm' : 'wav'}`);
    else if (job.endpoint === '/v1/audio/separations') add(item, stemName(item, i) + '.wav');
    else {
      const name = item.layer_index == null ? `image-${(item.image_index ?? i) + 1}.png` : `layer-${item.layer_index}.png`;
      add(item, name, item.seed_str ? 'Seed ' + item.seed_str : '');
    }
  });
  return outputs;
}
