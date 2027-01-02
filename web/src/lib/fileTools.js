// Match each concrete input to its picker. One model can offer several
// destinations for the same file (e.g. chat, editing and a control image).
import { modelTools, serves, voiceFamily } from './native.js';
import { imageFeatures } from './image.js';

export function fileTools(models, type, features = {}) {
  const media = type.split('/')[0];
  if (!['image', 'video', 'audio', 'text'].includes(media)) return [];
  const image = media === 'image', audio = media === 'audio', video = media === 'video';
  const choices = [];
  for (const model of models) {
    const caps = model.capabilities || [];
    const has = (key) => caps.includes(key);
    for (const { kind, label } of modelTools(model)) {
      const add = (target = kind, name = label) => {
        choices.push({ key: target + ':' + model.id, model, kind, target, label: name });
      };
      if (media === 'text') {
        if (kind === 'responses' || (kind === 'chat' && serves(model, 'language'))) add();
        continue;
      }
      switch (kind) {
        case 'responses':
          if (has(media + '-input')) add();
          break;
        case 'chat':
          if (model.kind === 'speech' ? audio : model.kind === 'image' ? image : has(media + '-input')) add();
          break;
        case 'decision':
          if (!has('choice') && (image || (video && !has('text') && has('video-input')))) add();
          break;
        case 'image':
          if (image && imageFeatures(model).edit) add();
          if (image && model.control_type) add('control', 'Control image');
          break;
        case 'segmentation':
        case 'ocr':
          if (image) add();
          break;
        case 'depth':
          if (image || (video && features.media)) add();
          if (image && features.world) add('panorama', '3D panorama');
          break;
        case 'computer-use':
          if (type === 'image/png' || type === 'image/jpeg') add();
          break;
        case 'speech':
          if (audio && has('voice-cloning')) add(kind, 'Voice reference');
          break;
        case 'voice':
          if (audio) add();
          if (image && voiceFamily(model) === 'lfm3_omni' && (!caps.length || has('image-input'))) add('voice-image', 'Voice chat with an image');
          break;
        case 'separation':
        case 'isolation':
        case 'audio_embedding':
          if (audio) add();
          break;
        case 'vad':
          if (audio || (video && features.media)) add();
          break;
        case 'transcription':
          if (audio || video) add();
          break;
        case 'video': {
          const pipeline = model.video_pipeline || 'h3';
          const avatar = pipeline === 'joi' || pipeline === 'longcat-avatar';
          const refs = pipeline === 'h3' && has('video-input');
          if (avatar) {
            if (image) add('portrait', 'Animate portrait');
            if (audio) add('speech-track', 'Avatar speech');
          } else {
            if (image && (has('image-input') || has('image-to-video')) && (!refs || has('text-to-video'))) add('first', 'First frame');
            if (refs) add('references', 'Video reference');
            if (pipeline === 'ltx' && audio && has('audio-input')) add('soundtrack', 'Soundtrack');
            if (pipeline === 'ltx' && video && has('video-input')) add('retake', 'Retake a section');
          }
          break;
        }
      }
    }
  }
  return choices.sort((a, b) => a.label.localeCompare(b.label) || a.model.id.localeCompare(b.model.id));
}
