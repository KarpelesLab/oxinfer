// Round the whole timestamp before splitting so 59.9999 becomes 1:00.
function clock(ms, separator, short = false) {
  const pad = n => String(n).padStart(2, '0');
  const hours = Math.floor(ms / 3600000);
  const minutes = Math.floor(ms / 60000) % 60;
  const seconds = Math.floor(ms / 1000) % 60;
  const prefix = short && !hours ? '' : pad(hours) + ':';
  return prefix + pad(minutes) + ':' + pad(seconds) + separator + String(ms % 1000).padStart(3, '0');
}

export function timeLabel(seconds) {
  return clock(Math.max(0, Math.round(seconds * 1000)), '.', true);
}

export function subtitles(segments, vtt) {
  const cues = [];
  const separator = vtt ? '.' : ',';
  for (const { text, start, end } of segments) {
    if (!text.trim() || !Number.isFinite(start) || !Number.isFinite(end)) continue;
    const from = Math.max(0, Math.round(start * 1000));
    const to = Math.max(from + 1, Math.round(end * 1000));
    // Keep the transcript literal, including text resembling cue markup.
    const clean = text.trim().replace(/[\r\n]+/g, ' ').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
    const number = vtt ? '' : (cues.length + 1) + '\n';
    cues.push(number + clock(from, separator) + ' --> ' + clock(to, separator) + '\n' + clean);
  }
  return (vtt ? 'WEBVTT\n\n' : '') + cues.join('\n\n') + '\n';
}
