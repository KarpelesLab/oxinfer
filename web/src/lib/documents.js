function readBlock(raw) {
  const at = raw.indexOf('<FORK>');
  if (at === -1) return { text: raw.trim() };
  const header = raw.slice(0, at).trim();
  const text = raw.slice(at + 6).trim();
  const start = header.lastIndexOf('[');
  if (start === -1 || !header.endsWith(']')) return { text };
  const label = header.slice(0, start).trim().replace(/<LEVEL(\d+)>$/, ' $1').replaceAll('_', ' ');
  const coords = header.slice(start + 1, -1).split(',').map(s => s.trim());
  if (coords.length !== 4 || !coords.every(s => /^\d{1,4}$/.test(s))) return { label, text };
  const box = coords.map(Number);
  const [x, y, right, bottom] = box;
  if (right > 1000 || bottom > 1000 || right <= x || bottom <= y) return { label, text };
  return { label, text, box };
}

// Keep the raw model reply available. Parts of a truncated reply may
// lack a page marker, box or separator. Table markup stays plain text.
export function readPages(raw) {
  const pages = raw.split('<PAGE>');
  if (pages.length > 1 && !pages[0].includes('<BLOCK>')) pages.shift();
  return pages.map(part => {
    const [prefix, ...rest] = part.split('<BLOCK>');
    const blocks = rest.map(readBlock);
    const text = [prefix.trim(), ...blocks.map(b => b.text)].filter(Boolean).join('\n');
    return { text, blocks };
  });
}

export function boxStyle([x, y, right, bottom]) {
  return { left: x / 10 + '%', top: y / 10 + '%', width: (right - x) / 10 + '%', height: (bottom - y) / 10 + '%' };
}

// A generated drawing is untrusted text. Accept a small static SVG
// vocabulary for drawing previews and downloads. Never inline it in the
// document, create an active frame or load external assets.
const svgNs = 'http://www.w3.org/2000/svg';
const elements = new Set('svg title desc g path circle ellipse rect line polyline polygon text tspan'.split(' '));
const attributes = new Set(('id viewBox preserveAspectRatio width height x y x1 y1 x2 y2 dx dy cx cy r rx ry d points transform ' +
  'fill-rule opacity stroke-width stroke-linecap stroke-linejoin stroke-dasharray stroke-dashoffset stroke-miterlimit ' +
  'font-family font-size font-weight font-style text-anchor dominant-baseline letter-spacing textLength lengthAdjust').split(' '));
const color = /^(?:[a-z]+|#[0-9a-f]{3,8}|rgba?\([\s0-9,.%]+\))$/i;

export function staticDrawing(raw) {
  const start = raw.search(/<svg(?:\s|>)/);
  const end = raw.indexOf('</svg>', start);
  if (start === -1 || end === -1) return { error: 'The drawing is incomplete. Increase the token limit and try again.' };
  const drawing = raw.slice(start, end + 6);
  const fallback = { error: 'This drawing uses markup outside the static preview. You can save the reply as text.' };
  if (drawing.length > 2_000_000 || /<\?|<!/i.test(drawing)) return fallback;
  const root = new DOMParser().parseFromString(drawing, 'image/svg+xml').documentElement;
  if (root.localName !== 'svg' || root.namespaceURI !== svgNs) return fallback;
  const all = root.getElementsByTagName('*');
  if (all.length > 10000) return fallback;
  for (const node of [root, ...all]) {
    if (node.namespaceURI !== svgNs || !elements.has(node.tagName) || (node !== root && node.localName === 'svg')) return fallback;
    for (const { name, value } of node.attributes) {
      if (node === root && name === 'xmlns' && value === svgNs) continue;
      if (['fill', 'stroke'].includes(name)) {
        if (!color.test(value.trim())) return fallback;
      } else if (!attributes.has(name) || /[\\;{}]|url\s*\(/i.test(value)) return fallback;
    }
  }
  return { svg: new XMLSerializer().serializeToString(root) };
}
