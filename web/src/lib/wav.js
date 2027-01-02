// Slice linear WAVs on frame boundaries. Keep the fmt chunk, discard
// unrelated metadata, and leave the selected samples in their original
// Blob. No audio decoder, full-file arrayBuffer or sample conversion.
export async function wavInfo(file) {
  if (!(file instanceof Blob) || file.size < 44) return null;
  const prefix = await file.slice(0, 128 * 1024).arrayBuffer();
  const view = new DataView(prefix);
  const u16 = i => view.getUint16(i, true);
  const u32 = i => view.getUint32(i, true);
  const tag = i => String.fromCharCode(...new Uint8Array(prefix, i, 4));
  if (tag(0) !== 'RIFF' || tag(8) !== 'WAVE') return null;
  let fmt;
  for (let i = 12; i + 8 <= view.byteLength;) {
    const id = tag(i);
    const bytes = u32(i + 4);
    const start = i + 8;
    if (id === 'fmt ') {
      if (bytes < 16 || bytes > 64 || start + bytes > view.byteLength) return null;
      const format = u16(start);
      const encoding = format === 0xfffe && bytes >= 40 ? u16(start + 24) : format;
      const channels = u16(start + 2);
      const rate = u32(start + 4);
      const stride = u16(start + 12);
      const bits = u16(start + 14);
      const supported = (encoding === 1 && [8, 16, 24, 32].includes(bits)) || (encoding === 3 && [32, 64].includes(bits));
      if (!supported || !channels || !rate || channels * bits !== stride * 8) return null;
      fmt = { channels, rate, stride, bits, float: encoding === 3, chunk: prefix.slice(i, start + bytes + (bytes & 1)) };
    } else if (id === 'data') {
      if (!fmt || !bytes || bytes % fmt.stride || start + bytes > file.size) return null;
      const frames = bytes / fmt.stride;
      return { ...fmt, offset: start, frames, duration: frames / fmt.rate };
    }
    i = start + bytes + (bytes & 1);
  }
  return null;
}

export function wavSection(file, info, start, end) {
  const first = Math.round(Number(start) * info.rate);
  const last = end === '' ? info.frames : Math.round(Number(end) * info.rate);
  if (!(first >= 0 && last > first && last <= info.frames)) {
    throw new Error('Choose a start before the end, both within this recording.');
  }
  const size = (last - first) * info.stride;
  const header = new DataView(new ArrayBuffer(12 + info.chunk.byteLength + 8));
  const ascii = (offset, s) => [...s].forEach((letter, i) => header.setUint8(offset + i, letter.charCodeAt(0)));
  ascii(0, 'RIFF');
  header.setUint32(4, header.byteLength + size + (size & 1) - 8, true);
  ascii(8, 'WAVE');
  new Uint8Array(header.buffer, 12).set(new Uint8Array(info.chunk));
  ascii(header.byteLength - 8, 'data');
  header.setUint32(header.byteLength - 4, size, true);
  const offset = info.offset + first * info.stride;
  const pieces = [header, file.slice(offset, offset + size)];
  if (size & 1) pieces.push(new Uint8Array(1));
  const base = file.name?.replace(/\.[^.]+$/, '') || 'recording';
  const name = base + '-' + (first / info.rate).toFixed(3) + '-' + (last / info.rate).toFixed(3) + '.wav';
  return { file: new File(pieces, name, { type: 'audio/wav' }), duration: (last - first) / info.rate, rate: info.rate };
}
