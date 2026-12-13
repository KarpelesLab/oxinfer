// Headless model loader and tool cancellation checks. Only browser I/O and the engines are fakes.
import assert from 'node:assert/strict';
import { gzipSync } from 'node:zlib';
import { HttpChat, WasmChat } from '../src/lib/chat.js';
import { loadFromFolder, loadModel } from '../src/lib/loader.js';

const files = new Map();
const g = {
  putFileStream(path, size) {
    const buf = new Uint8Array(size);
    let off = 0;
    return {
      write(chunk) { buf.set(chunk, off); off += chunk.byteLength; },
      done() { files.set(path, new TextDecoder().decode(buf)); },
    };
  },
  putHostFile(path, bytes) { files.set(path, new TextDecoder().decode(bytes)); },
};
const noop = () => {};
const file = (path, text) => Object.assign(new File([text], path.split('/').pop()), { webkitRelativePath: path });
const config = JSON.stringify({ model_type: 'qwen3', layer_types: Array(32).fill('attention') });
const weights = 'main weights'.repeat(100);
const root = [file('root/config.json', config), file('root/model.safetensors', weights)];
const draft = [file('root/draft/config.json', '{}'), file('root/draft/model.safetensors', 'draft')];
for (const folder of [[...root, ...draft], [...draft, ...root]]) {
  files.clear();
  assert.equal(await loadFromFolder(g, folder, noop), config.length + weights.length);
  assert.equal(files.get('/model/config.json'), config);
  assert.equal(files.get('/model/model.safetensors'), weights);
}
await assert.rejects(loadFromFolder(g, draft, noop), /no config/);
await assert.rejects(loadFromFolder(g, [...root, root[0]], noop), /Ambiguous/);
await assert.rejects(loadFromFolder(g, [...root, file('other/tokenizer.json', '{}')], noop), /Ambiguous/);

// Fetch exposes decoded bytes, even when headers carry the wire length.
const originalFetch = globalThis.fetch;
try {
  for (const compressed of [true, false]) {
    globalThis.fetch = async (url) => {
      const data = { 'config.json': config, 'tokenizer.json': '{}', 'model.safetensors': weights }[url.split('/').pop()];
      if (!data) return new Response('', { status: 404 });
      const headers = compressed
        ? { 'content-encoding': 'gzip', 'content-length': gzipSync(data).length }
        : { 'content-length': data.length };
      return new Response(data, { headers });
    };
    files.clear();
    assert.equal(await loadModel(g, './models/test', noop), config.length + 2 + weights.length);
    assert.equal(files.get('/model/config.json'), config);
    assert.equal(files.get('/model/tokenizer.json'), '{}');
    assert.equal(files.get('/model/model.safetensors'), weights);
  }
} finally {
  globalThis.fetch = originalFetch;
}

for (const stop of [true, false]) {
  let rounds = 0;
  const calls = Array(2).fill({ name: 'test', arguments: '{}' });
  const http = new HttpChat({
    async chatStream() { return { toolCalls: ++rounds === 1 ? calls : [] }; },
  }, 'm');
  const wasm = new WasmChat({
    setTools: noop, setSampling: noop, setNoRepeatNgram: noop,
    chatTurn() { rounds++; return 10; },
    next: () => -1, text: () => '',
    toolCalls: () => rounds === 1 ? calls : [],
    toolResults() { rounds++; },
  });
  for (const chat of [http, wasm]) {
    let tools = 0;
    let next = 0;
    rounds = 0;
    const stats = await chat.send('hello', { tools: true }, {
      onText: noop,
      async onTool() {
        tools++;
        if (stop) chat.stop();
        return 'ok';
      },
      onNextReply() { next++; },
    });
    assert.equal(stats.stopped, stop);
    assert.equal(rounds, stop ? 1 : 2);
    assert.equal(tools, stop ? 1 : 2);
    assert.equal(next, stop ? 0 : 1);
  }
  assert.deepEqual(http.messages[1].tool_calls.map((c) => c.id), http.messages.filter((m) => m.role === 'tool').map((m) => m.tool_call_id));
}
console.log('browser loader and chat checks passed');
