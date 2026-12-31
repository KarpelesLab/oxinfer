// Image and video tools on the native server. Each request sends the original
// file, preserving EXIF, resolution and the video container's filename.
export async function inspect(api, kind, model, file, options, signal) {
  const path = { ocr: 'v1/ocr', depth: 'v1/images/depth', video: 'v1/videos/depth' }[kind];
  const body = new FormData();
  body.append('model', model);
  body.append('file', file);
  for (const [k, v] of Object.entries(options)) {
    if (v !== '' && v != null) body.append(k, v);
  }
  const r = await api.raw(path, { method: 'POST', body, signal });
  if (['mp4', 'f32'].includes(options.response_format)) return r.blob();
  const data = await r.json();
  if (kind === 'depth' && data.depth) {
    // Replace the base64 with a single buffer shared by export and the
    // pixel readout. Samples are little-endian even on a big-endian host.
    const raw = Uint8Array.fromBase64 ? Uint8Array.fromBase64(data.depth) : Uint8Array.from(atob(data.depth), (c) => c.charCodeAt(0));
    if (raw.length !== data.width * data.height * 4) throw new Error('Incomplete depth map.');
    data.depth = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  }
  return data;
}

export function depthAt(map, x, y) {
  return map.depth.getFloat32(4 * (y * map.width + x), true);
}
