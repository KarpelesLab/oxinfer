import { appendMedia } from './files.js';
import { decodeBase64 } from './binary.js';

// Image and video tools on the native server. Each request sends the original
// file, preserving EXIF, resolution and the video container's filename.
export function visionForm(model, file, options) {
  const body = new FormData();
  body.append('model', model);
  appendMedia(body, 'file', file);
  for (const [k, v] of Object.entries(options)) {
    if (v !== '' && v != null) body.append(k, v);
  }
  return body;
}

export async function inspect(api, kind, model, file, options, signal) {
  const path = { ocr: 'v1/ocr', depth: 'v1/images/depth', video: 'v1/videos/depth' }[kind];
  const body = visionForm(model, file, options);
  const binary = ['mp4', 'f32'].includes(options.response_format);
  if ((kind === 'depth' || binary) && api.files?.reference(binary)) body.append('file_mode', 'reference');
  const r = await api.raw(path, { method: 'POST', body, signal });
  if (binary) return api.files ? api.files.media(r, { name: 'depth.' + options.response_format }) : r.blob();
  return visionResult(api, kind, await r.json(), options.response_format);
}

export function visionResult(api, kind, body, format) {
  const data = { ...body };
  if (kind === 'video' && data.file_id) return api.files.remember(data, { name: 'depth.' + format });
  if (kind === 'depth' && api.files) {
    if (data.png) data.png = api.files.png(data.png, 'depth.png');
    if (data.png16) data.png16 = api.files.png(data.png16, 'inverse-depth.png');
    if (data.depth?.file_id) {
      // Signed maps can be large. Only download one when the user measures a pixel.
      data.depthFile = api.files.remember(data.depth, { name: 'depth.f32' });
      delete data.depth;
    }
  }
  if (kind === 'depth' && data.depth) {
    // Replace the base64 with a single buffer shared by export and the
    // pixel readout. Samples are little-endian even on a big-endian host.
    const raw = decodeBase64(data.depth);
    if (raw.length !== data.width * data.height * 4) throw new Error('Incomplete depth map.');
    data.depth = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  }
  return data;
}

export async function fetchDepth(files, map, signal) {
  const raw = await files.bytes(map.depthFile, signal);
  if (raw.byteLength !== map.width * map.height * 4) throw new Error('Incomplete depth map.');
  return new DataView(raw);
}

export function depthAt(map, x, y) {
  return map.depth.getFloat32(4 * (y * map.width + x), true);
}
