// Parse only completed replies. Convert a small set of Markdown tokens into
// Vue nodes, with no model-supplied tags, attributes, URLs or HTML sinks.
import { h } from 'vue';
import { marked } from 'marked';
import CopyText from './CopyText.vue';

function render(t) {
  switch (t.type) {
    case 'space': return null;
    case 'paragraph': return h('p', t.tokens.map(render));
    case 'heading': return h('h' + Math.min(6, t.depth + 3), t.tokens.map(render));
    case 'hr': return h('hr');
    case 'br': return h('br');
    case 'strong':
    case 'em':
    case 'del':
    case 'blockquote': return h(t.type, t.tokens.map(render));
    case 'codespan': return h('code', t.text);
    case 'code': return h('div', { class: 'snippet' }, [
      h('div', { class: 'code-header' }, [
        h('span', t.lang || 'Code'), h(CopyText, { label: 'Copy code', text: t.text }),
      ]),
      h('pre', { tabindex: 0 }, [h('code', t.text)]),
    ]);
    case 'list': return h(t.ordered ? 'ol' : 'ul', t.ordered ? { start: t.start } : {}, t.items.map(render));
    case 'list_item': return h('li', t.tokens.map(render));
    case 'checkbox': return t.checked ? '☑ ' : '☐ ';
    case 'table': {
      const row = (cells, tag) => h('tr', cells.map(cell => h(tag, cell.tokens.map(render))));
      return h('div', { class: 'table-wrap', tabindex: 0 }, [
        h('table', [h('thead', [row(t.header, 'th')]), h('tbody', t.rows.map(cells => row(cells, 'td')))]),
      ]);
    }
    case 'text': return t.tokens ? t.tokens.map(render) : t.text;
    case 'escape': return t.text;
    // Preserve links, image references and raw HTML as copyable source text.
    default: return t.raw;
  }
}

export default function FormattedReply({ text }) {
  try {
    return h('div', { class: 'formatted' }, marked.lexer(text).map(render));
  } catch {
    // Malformed or deeply nested responses should still be readable.
    return h('div', { class: 'plain' }, text);
  }
}
