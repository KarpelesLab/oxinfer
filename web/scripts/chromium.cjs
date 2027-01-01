// Optional end-to-end browser smoke. Run after npm run wasm (see docs/wasm.md).
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const { gzipSync } = require('node:zlib');
const { chromium } = require('playwright');

// Small deterministic BF16 Qwen3 with byte-level BPE. A long prompt exercises prefill on WebGPU.
function tinyModel() {
  const specials = ['<|endoftext|>', '<|im_start|>', '<|im_end|>', '<think>', '</think>', '<tool_call>', '</tool_call>'];
  const vocab = {};
  for (let i = 0, extra = 256; i < 256; i++) {
    const visible = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174;
    vocab[String.fromCharCode(visible ? i : extra++)] = i;
  }
  const added_tokens = specials.map((content, i) => ({
    id: vocab[content] = 256 + i, content, single_word: false, lstrip: false, rstrip: false, normalized: false, special: true,
  }));
  const byteLevel = { type: 'ByteLevel', add_prefix_space: false, trim_offsets: false, use_regex: false };
  const tokenizer = {
    version: '1.0', added_tokens, pre_tokenizer: byteLevel, decoder: byteLevel,
    model: { type: 'BPE', vocab, merges: [] },
  };
  const config = {
    architectures: ['Qwen3ForCausalLM'], model_type: 'qwen3', hidden_size: 64, intermediate_size: 128,
    num_hidden_layers: 1, num_attention_heads: 4, num_key_value_heads: 2, head_dim: 16, vocab_size: 263,
    rms_norm_eps: 1e-6, rope_theta: 10000, hidden_act: 'silu', max_position_embeddings: 4096,
    tie_word_embeddings: true, eos_token_id: 258,
  };
  const header = {};
  const data = [];
  let off = 0;
  let seed = 42;
  function weight(name, ...shape) {
    const buf = Buffer.alloc(2 * shape.reduce((n, m) => n * m));
    for (let i = 0; i < buf.length; i += 2) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      buf.writeUInt16LE(shape.length === 1 ? 0x3f80 : (seed & 0x8000) | (0x3b00 + (seed >>> 22)), i);
    }
    header[`model.${name}.weight`] = { dtype: 'BF16', shape, data_offsets: [off, off + buf.length] };
    off += buf.length;
    data.push(buf);
  }
  weight('embed_tokens', 263, 64);
  weight('norm', 64);
  for (const proj of ['q', 'k', 'v', 'o']) weight(`layers.0.self_attn.${proj}_proj`, 'kv'.includes(proj) ? 32 : 64, 64);
  for (const proj of ['gate', 'up']) weight(`layers.0.mlp.${proj}_proj`, 128, 64);
  weight('layers.0.mlp.down_proj', 64, 128);
  for (const norm of ['q', 'k']) weight(`layers.0.self_attn.${norm}_norm`, 16);
  weight('layers.0.input_layernorm', 64);
  weight('layers.0.post_attention_layernorm', 64);
  const json = JSON.stringify(header);
  const bytes = Buffer.from(json.padEnd(Math.ceil(json.length / 8) * 8));
  const prefix = Buffer.alloc(8);
  prefix.writeBigUInt64LE(BigInt(bytes.length));
  return new Map([
    ['/tiny/config.json', Buffer.from(JSON.stringify(config))],
    ['/tiny/tokenizer.json', Buffer.from(JSON.stringify(tokenizer))],
    ['/tiny/model.safetensors', Buffer.concat([prefix, bytes, ...data])],
  ]);
}

const files = tinyModel();
const wasm = fs.readFileSync(path.join(__dirname, '../public/oxinfer.wasm'));
let downloads = 0;
const server = http.createServer((req, res) => {
  const { url } = req;
  res.setHeader('Cache-Control', 'no-store'); // require the loader's explicit Cache Storage
  if (url === '/') {
    res.setHeader('Content-Type', 'text/html');
    return res.end('<input type="file" webkitdirectory multiple>');
  }
  if (url === '/oxinfer.wasm') {
    res.setHeader('Content-Type', 'application/wasm');
    return res.end(wasm);
  }
  if (['/src/lib/loader.js', '/src/lib/oxinfer.js', '/scripts/test_gemm.mjs'].includes(url)) {
    res.setHeader('Content-Type', 'text/javascript');
    return res.end(fs.readFileSync(path.join(__dirname, '..', url)));
  }
  if (files.has(url)) {
    const zipped = gzipSync(files.get(url));
    res.writeHead(200, { 'Content-Length': zipped.length, 'Content-Encoding': 'gzip' });
    if (url.endsWith('.safetensors') && ++downloads === 1) {
      res.write(zipped.subarray(0, zipped.length >>> 1));
      return setTimeout(() => res.destroy(), 75);
    }
    return res.end(zipped);
  }
  res.writeHead(404).end();
});

async function run() {
  const useGpu = process.argv.includes('--gpu');
  const mlx = process.env.OXINFER_MLX;
  const args = process.argv.slice(2).filter((arg) => arg !== '--gpu');
  const browser = await chromium.launch({ args, executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
  try {
    const page = await browser.newPage();
    page.on('console', (event) => { if (event.type() === 'log') console.log(event.text()); });
    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    if (mlx) await page.setInputFiles('input', path.resolve(mlx));
    const result = await page.evaluate(async ({ useGpu, folder }) => {
      const { Oxinfer, WebGpuHost, hasJspi } = await import('/src/lib/oxinfer.js');
      const { loadModel, loadFromFolder } = await import('/src/lib/loader.js');
      const gpu = useGpu ? await WebGpuHost.create(console.log) : null;
      if (useGpu && (!gpu || !hasJspi)) throw new Error('WebGPU and JSPI required for --gpu');
      if (gpu) await import('/scripts/test_gemm.mjs');
      const runModel = async (device, local) => {
        const logs = [];
        const g = await Oxinfer.create('/oxinfer.wasm', { gpu: device, log: (s) => logs.push(s) });
        const size = local
          ? await loadFromFolder(g, document.querySelector('input').files, () => {})
          : await loadModel(g, './tiny', () => {});
        const shards = g.hostFiles.map((f) => f.byteLength);
        const before = device?.bytesUploaded;
        g.load('/model', local ? 'q4' : 'bf16');
        g.setSampling({ temperature: 0 });
        const { tokens, promptTokens, text } = await g.generate(local ? 'Hello!' : 'abc'.repeat(30), { maxTokens: 3 });
        if (device && (device.bytesUploaded <= before || logs.some((s) => s.includes('falling back')))) {
          throw new Error('Expected GPU prefill. ' + logs.join('\n'));
        }
        return { size, shards, tokens, promptTokens, text };
      };
      const cold = await runModel(null, false);
      const cached = await runModel(gpu, false);
      return { cold, cached, large: folder ? await runModel(gpu, true) : null };
    }, { useGpu, folder: !!mlx });
    assert.equal(downloads, 2, 'one interrupted transfer, one retry and no request for the cached model');
    assert.equal(result.cold.tokens, 3);
    assert.deepEqual(result.cached, result.cold);
    if (mlx) {
      assert.ok(result.large.shards.length > 0);
      assert.ok(result.large.shards.every((size) => size <= 2 ** 30));
      assert.ok(result.large.tokens > 0);
    }
    console.log(`Chromium ${browser.version()} passed`, result);
  } finally {
    await browser.close();
  }
}

server.listen(0, '127.0.0.1', () => {
  run().catch((error) => {
    console.error(error);
    process.exitCode = 1;
  }).finally(() => server.close());
});
