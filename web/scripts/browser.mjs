import { readCompletion } from '../src/lib/completion.js';
import { readSpeech, readVoice } from '../src/lib/speechStream.js';
// Headless model loader and tool cancellation checks. Only browser I/O and the engines are fakes.
import assert from 'node:assert/strict';
import { gzipSync } from 'node:zlib';
import { isolate } from '../src/lib/audio.js';
import { cosine, denseVectors, documentLimit, documentVectors, embedAudio, readDocuments, validCount } from '../src/lib/embeddings.js';
import { depthAt, inspect } from '../src/lib/vision.js';
import { callbackIssue, callbackLabel, currentJob } from '../src/lib/jobs.js';
import { saveReplay, videoSeed } from '../src/lib/videoJobs.js';
import { validSeed } from '../src/lib/seed.js';
import { HttpImage, WasmImage, imageFeatures, imageFromJob, wasmImageOptions } from '../src/lib/image.js';
import { HttpChat, WasmChat } from '../src/lib/chat.js';
import { loadDiffusersFromUrl, loadFromFolder, loadLoras, loadModel, splitLoras } from '../src/lib/loader.js';
import { serves, selectModelView, store, cachedCheckpoints, catalogFamilies, catalogFit, catalogVersion } from '../src/lib/native.js';

// A model selected from Models must be usable in the view it opens.
for (const [kind, page] of Object.entries({
  chat: 'chat', image: 'image', transcription: 'transcribe', speech: 'speak',
  video: 'video', embedding: 'embed', rerank: 'rerank', segmentation: 'segment',
  isolation: 'isolate', separation: 'separate', vad: 'vad', depth: 'depth', ocr: 'ocr', 'computer-use': 'computer-use',
})) {
  assert.equal(selectModelView({ id: 'alias', kind }), page);
  assert.equal(store.chosen[kind], 'alias');
}
assert.equal(selectModelView({ kind: 'chat', component: { role: 'audio codec' } }), null);
assert.equal(selectModelView({ kind: 'chat', capabilities: ['decisions'] }), 'decide');
assert.equal(selectModelView({ kind: 'chat', capabilities: ['decisions', 'text'] }), 'chat');
assert.equal(selectModelView({ kind: 'speech', audio_out: 'haru' }), 'voice');
const ssl = { id: 'ssl', kind: 'transcription', capabilities: ['embeddings', 'audio-input'] };
assert.equal(selectModelView(ssl), 'embed');
assert.ok(store.embedAudio && store.chosen.audio_embedding === 'ssl');
assert.equal(serves(ssl, 'transcription'), false);
assert.equal(serves({ ...ssl, capabilities: ['emotion-recognition', 'embeddings'] }, 'transcription'), true);
assert.equal(selectModelView({ id: 'vectors', kind: 'embedding' }), 'embed');
assert.equal(store.embedAudio, false);

const baseModel = { model: 'sand-ai/MAGI-2', family: 'magi-2', family_name: 'MAGI-2', family_pick: true };
const packed = { ...baseModel, model: 'AtomicChat/MAGI-2-W3A8', packaging: 'W3A8', family_pick: false, servable: false, variants: [{ runs_on: 'catalog-only' }] };
const [family] = catalogFamilies([baseModel, packed]);
assert.equal(catalogVersion(family, ' atomicchat/MAGI-2-w3a8 '), packed);
assert.equal(catalogVersion(family, 'magi-2 W3A8'), packed);
assert.equal(catalogVersion(family, 'AtomicChat'), packed);
assert.equal(catalogVersion(family, 'MAGI-2'), null);
assert.equal(catalogVersion(family, ''), null);
assert.equal(family.pick, baseModel);
assert.equal(catalogFit(packed, 1024).text, 'Catalog only');

const sky = { model: 'Accio-Lab/SkyCUA-27B', kind: 'computer-use', capabilities: ['image-input', 'computer-use'], variants: [{ runs_on: 'catalog-only' }] };
assert.deepEqual(catalogFamilies([sky], 'computer-use')[0].members, [sky]);
assert.equal(catalogFit(sky, 1024).text, 'Local service');
assert.equal(serves(sky, 'chat'), false);

const vision = { model: 'meta-models/Muse-Glimmer-1.5-30B', family: 'glimmer', kind: 'chat', capabilities: ['text', 'image-input'], family_pick: true };
const ora = { ...vision, model: 'oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR', capabilities: ['text'], family_pick: false };
assert.equal(catalogVersion(catalogFamilies([vision, ora])[0], ora.model), ora);
assert.deepEqual(catalogFamilies([vision, ora], 'chat')[0].members, [vision, ora]);
const nonChat = [
  sky,
  { ...vision, capabilities: ['decisions', 'image-input'] },
  { ...vision, capabilities: ['rerank'] },
  { ...vision, kind: 'image', capabilities: ['image-input', 'text-to-image'] },
];
const videoChat = { ...vision, capabilities: ['text', 'video-input'] };
const janus = { ...vision, kind: 'image', capabilities: ['text', 'image-input', 'text-to-image'] };
for (const group of ['vision', 'chat']) {
  assert.deepEqual(catalogFamilies(nonChat, group), []);
  assert.deepEqual(catalogFamilies([videoChat, janus], group)[0].members, [videoChat, janus]);
}
assert.deepEqual(catalogFamilies([vision, ora], 'vision')[0].members, [vision]);
assert.equal(catalogFit({ variants: [{ runs_on: 'over-budget' }] }, 8).text, 'Over budget');

const enpitsu = 'yasono-enpitsu/Muse-Glimmer-1.5-30B-Enpitsu-JA-Uncensored';
const ja = ['IQ3_S', 'IQ2_M', 'Q4_K_M'].map((q) => ({ ...vision, model: enpitsu + ':' + q, family_pick: false, derivative: 'Enpitsu JA (日本語, Uncensored)' }));
const [glimmer] = catalogFamilies([vision, ora, ...ja]);
assert.equal(catalogVersion(glimmer, enpitsu), ja[0]);
assert.equal(catalogVersion(glimmer, '日本語'), ja[0]);
assert.equal(catalogVersion(glimmer, 'Enpitsu Q4_K_M'), ja[2]);
assert.equal(catalogVersion(glimmer, 'Muse-Glimmer'), null);

// A complete image pipeline can contain GGUF components. Use the
// loadable spec even when the repo itself ends in "-GGUF".
const qwenImage = { model: 'Qwen/Qwen-Image-2.1', kind: 'image', family: 'qwen-image-2.1', family_pick: true };
const heretic = 'pottokao/Qwen-Image-2.1-Text-Encoder-Heretic-GGUF';
const pipeline = { ...qwenImage, model: heretic, family_pick: false, derivative: 'Heretic' };
const [images] = catalogFamilies([qwenImage, pipeline], 'image');
assert.equal(catalogVersion(images, heretic), pipeline);
assert.equal(catalogVersion(images, 'heretic'), pipeline);
const cached = [
  { kind: 'image', usable: true, specs: [heretic], ggufs: ['encoder.gguf', 'mmproj.gguf'], bytes: 47 },
  { kind: 'image', usable: false, specs: [qwenImage.model], bytes: 2 },
  { kind: 'chat', usable: true, specs: ja.map((m) => m.model), bytes: 100,
    checkpoints: ja.map((m, i) => ({ model: m.model, bytes: i + 10 })).reverse() },
];
assert.deepEqual(cachedCheckpoints(cached, 'image', new Set()), [{ spec: heretic, bytes: 47 }]);
assert.deepEqual(cachedCheckpoints(cached, 'image', new Set([heretic])), []);
assert.deepEqual(cachedCheckpoints(cached, 'chat', new Set([ja[0].model])), [
  { spec: ja[1].model, bytes: 11 }, { spec: ja[2].model, bytes: 12 },
]);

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
  putFile(path, bytes) { files.set(path, new TextDecoder().decode(bytes)); },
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
const skyConfig = JSON.stringify({ model_type: 'skycua', format_version: 1 });
await assert.rejects(loadFromFolder(g, [file('sky/config.json', skyConfig)], noop), /--skycua-port/);
await assert.rejects(loadFromFolder(g, [...root, root[0]], noop), /Ambiguous/);
await assert.rejects(loadFromFolder(g, [...root, file('other/tokenizer.json', '{}')], noop), /Ambiguous/);

// Fetch exposes decoded bytes, even when headers carry the wire length.
const originalFetch = globalThis.fetch;
const imageOptions = (query) => wasmImageOptions(new URLSearchParams(query));
assert.equal(imageOptions('sampler=lcm').sampler, 'lcm');
assert.equal(wasmImageOptions(new URLSearchParams(), true, 'lcm').sampler, 'lcm');
assert.equal(wasmImageOptions(new URLSearchParams('sampler=euler'), true, 'lcm').sampler, 'euler');
assert.deepEqual(imageOptions(''), { sampler: 'euler_a', promptSyntax: 'plain', imageGuidance: undefined });
assert.deepEqual(imageOptions('sampler=euler_ancestral_trailing&prompt_syntax=compel_truncate&image_guidance=0'), {
  sampler: 'euler_a_trailing', promptSyntax: 'compel-truncate', imageGuidance: 0,
});
for (const query of [
  'sampler=bad', 'prompt_syntax=bad', 'image_guidance=-1', 'image_guidance=Infinity', 'image_guidance=',
  'original_size=512x640', 'target_size=20,0', 'crops_coords_top_left=,2', 'negative_crops_coords_top_left=-1,0', 'negative_target_size=1,2,3',
]) {
  assert.throws(() => imageOptions(query));
}
const image = new WasmImage({
  sdSetInput: noop,
  sdGenerateRequestRaw: noop,
  sdGenerate: ({ sampler, promptSyntax, imageGuidance }) => ({ sampler, promptSyntax, imageGuidance }),
});
const chosen = imageOptions('sampler=euler_trailing&prompt_syntax=compel&image_guidance=0');
assert.deepEqual(await image.generate(chosen), chosen);
const framing = imageOptions('original_size=768,1024&crops_coords_top_left=0,27&negative_target_size=512,512');
assert.deepEqual(framing.options, { original_size: [768, 1024], crops_coords_top_left: [0, 27], negative_target_size: [512, 512] });
const xl = new WasmImage({
  sdSetInput: noop,
  sdDefaults: () => ({ xl: true }),
  sdGenerate: ({ originalSize, cropsCoordsTopLeft, negativeTargetSize }) => {
    assert.deepEqual([originalSize, cropsCoordsTopLeft, negativeTargetSize], [[768, 1024], [0, 27], [512, 512]]);
    return { width: 704, height: 576 };
  },
});
const hints = (await xl.generate({ ...framing, guidance: 2 })).sizes;
assert.deepEqual(hints, { ...framing.options, target_size: [576, 704], negative_original_size: [768, 1024], negative_crops_coords_top_left: [0, 27] });
assert.equal((await xl.generate({ ...framing, guidance: 1 })).sizes.negative_target_size, undefined);
try {
  for (const xl of [false, true]) {
    files.clear();
    const model = xl ? { _class_name: 'StableDiffusionXLPipeline', text_encoder: ['transformers', 'clip'], text_encoder_2: ['transformers', 'clip2'] } : { _class_name: 'StableDiffusionPipeline' };
    globalThis.fetch = async (url) => new Response(url.endsWith('model_index.json') ? JSON.stringify(model) : url);
    await loadDiffusersFromUrl(g, './sd', noop);
    assert.equal(files.has('/model/text_encoder_2/model.fp16.safetensors'), xl);
    assert.equal(files.has('/model/tokenizer_2/vocab.json'), xl);
    assert.ok(files.has('/model/text_encoder/model.fp16.safetensors'));
  }
  globalThis.fetch = async () => new Response(JSON.stringify({ _class_name: 'StableDiffusionXLPipeline', text_encoder: [null, null], text_encoder_2: ['transformers', 'clip'] }));
  await assert.rejects(loadDiffusersFromUrl(g, './refiner', noop), /both text encoders/);
  globalThis.fetch = async (url) => url.endsWith('.safetensors') ? new Response('huge', { headers: { 'Content-Length': 2 ** 32 } }) : new Response('{}');
  await assert.rejects(loadDiffusersFromUrl(g, './huge', noop), /wasm32 file limit/);
  // A fixed preset plus selectable URLs and local files. Repeated filenames,
  // Unicode and long names must still produce unique IDs usable by the engine.
  globalThis.fetch = async (url) => new Response(url);
  const local = new File(['bytes'], '画 ' + 'i'.repeat(80) + '.safetensors');
  const specs = ['org/lcm/preset.safetensors', './ink.safetensors:-0.5', ...Array(8).fill(local)];
  const loaded = await loadLoras(g, specs, noop);
  const { fixed, adapters, selected } = splitLoras(loaded, 1);
  assert.deepEqual(fixed, [loaded[0]]);
  assert.equal(files.get(fixed[0].path), 'https://huggingface.co/org/lcm/resolve/main/preset.safetensors');
  assert.equal(files.get(adapters[1].path), 'bytes');
  assert.equal(new Set(adapters.map(({ id }) => id)).size, 9);
  assert.ok(adapters.every(({ id }) => /^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$/.test(id)));
  assert.equal(selected.length, 8);
  assert.deepEqual(selected[0], { id: '1-ink', scale: -0.5 });
  assert.deepEqual(splitLoras(loaded, loaded.length), { fixed: loaded, adapters: [], selected: [] });
  const wasm = new WasmImage({ sdSetInput: noop, sdGenerate(p) { assert.deepEqual(p.loras, selected); return {}; } });
  const generated = await wasm.generate({ loras: selected });
  selected[0].scale = 2;
  assert.equal(generated.loras[0].scale, -0.5);
  await assert.rejects(loadLoras(g, [new File(['bytes'], 'unsupported.bin')], noop), /safetensors/);

  globalThis.fetch = async () => new Response(skyConfig);
  await assert.rejects(loadModel(g, './models/sky', noop), /--skycua-port/);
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
    async chatStream() {
      if (++rounds === 1) return {
        toolCalls: calls, finish: 'tool_calls',
        usage: { prompt_tokens: 200, prompt_tokens_details: { cached_tokens: 180 }, completion_tokens: 9 },
      };
      return {
        toolCalls: [], finish: 'length',
        usage: { prompt_tokens: 245, prompt_tokens_details: { cached_tokens: 205 }, host_fallback: 'KV cache', completion_tokens: 12 },
      };
    },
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
    if (chat === http) {
      assert.equal(stats.promptTokens, 200);
      assert.equal(stats.cachedTokens, 180);
      assert.equal(stats.tokens, stop ? 9 : 21);
      assert.equal(stats.hostFallback, stop ? '' : 'KV cache');
      assert.equal(stats.finish, stop ? 'tool_calls' : 'length');
    }
    assert.equal(rounds, stop ? 1 : 2);
    assert.equal(tools, stop ? 1 : 2);
    assert.equal(next, stop ? 0 : 1);
  }
  assert.deepEqual(http.messages[1].tool_calls.map((c) => c.id), http.messages.filter((m) => m.role === 'tool').map((m) => m.tool_call_id));
  const restore = http.captureHistory();
  const history = structuredClone(http.messages);
  await http.send('replace the tool call', { from: 0 }, {});
  assert.equal(http.checkpoint(), 2);
  restore();
  assert.deepEqual(http.messages, history);
}
// Coalesce display updates only. Keep all content and timing, including
// the tail after the last frame on a cancelled request.
for (const stopped of [false, true]) {
  const frames = new Map();
  const updates = [];
  let index = 0;
  globalThis.requestAnimationFrame = callback => {
    const id = index++;
    frames.set(id, callback);
    return id;
  };
  globalThis.cancelAnimationFrame = id => frames.delete(id);
  try {
    const chat = new HttpChat({
      async chatStream(_, hooks, signal) {
        const emit = (content, reasoning = '') => hooks.delta({ content, reasoning });
        emit('', 'Thinking');
        for (let i = 0; i < 2000; i++) emit('x');
        assert.deepEqual(updates, [['', 'Thinking']]);
        assert.equal(frames.size, 1);
        frames.get(0)();
        frames.delete(0);
        emit(' end');
        if (stopped) {
          chat.stop();
          signal.throwIfAborted();
        }
        return { toolCalls: [], finish: 'stop' };
      },
    }, 'model');
    const result = await chat.send('hello', {}, { onText: (...args) => updates.push(args) });
    assert.equal(result.stopped, stopped);
    assert.equal(result.tokens, 2002);
    assert.equal(frames.size, 0);
    assert.equal(updates.length, 3);
    assert.deepEqual(updates[1], ['x'.repeat(2000), 'Thinking']);
    assert.deepEqual(updates[2], ['x'.repeat(2000) + ' end', 'Thinking']);
    assert.equal(chat.messages.at(-1).content, updates[2][0]);
  } finally {
    delete globalThis.requestAnimationFrame;
    delete globalThis.cancelAnimationFrame;
  }
}
// A non-streaming request has no partial message to retain on cancel.
{
  const chat = new HttpChat({
    async post(_, body, { signal }) {
      assert.equal(body.return_token_ids, true);
      assert.equal(body.stream, false);
      chat.stop();
      signal.throwIfAborted();
    },
  }, 'm');
  chat.messages = [{ role: 'user', content: 'first' }, { role: 'assistant', content: 'done' }];
  const st = await chat.send('retry', { from: 0, options: { return_token_ids: true } }, {});
  assert.equal(st.stopped, true);
  assert.equal(st.committed, false);
  assert.equal(chat.messages[1].content, 'done');
  assert.equal(st.firstTokenMs, null);
  assert.equal(st.decode, 0);
}
for (const cached of [null, 0, 9, 10, 11, -1, '4']) {
  const chat = new HttpChat({
    async chatStream(_, hooks) {
      hooks.delta({ content: 'OK', reasoning: '' });
      return { toolCalls: [], usage: { prompt_tokens: 10, prompt_tokens_details: { cached_tokens: cached }, completion_tokens: 1 } };
    },
  }, 'm');
  const stats = await chat.send('hi', {}, { onText: noop });
  assert.equal(stats.cachedTokens, [0, 9, 10].includes(cached) ? cached : null);
  assert.equal(stats.prefill, (10 - (stats.cachedTokens ?? 0)) / Math.max(1e-3, stats.firstTokenMs / 1e3));
  assert.equal(stats.decode, 0);
}
// The panorama adapter is part of the registered model, never a request
// field. Only text and perspective photo inputs set the output dimensions.
{
  const sent = [];
  const session = new HttpImage({
    async raw(path, init) {
      sent.push([path, init.json || Object.fromEntries(init.body)]);
      throw new Error('request captured');
    },
  }, 'pano');
  const image = { url: 'data:image/png;base64,iVBORw0KGgo=' };
  const options = { prompt: 'lake', width: 1024, height: 512, trueCfg: 2 };
  await assert.rejects(session.generate(options), /request captured/);
  await assert.rejects(session.generate({ ...options, image, strength: 1 }), /request captured/);
  await assert.rejects(session.generate({ prompt: '', image, mask: image, strength: 1 }), /request captured/);
  const [[generate, text], [edit, photo], [, masked]] = sent;
  assert.equal(generate, 'v1/images/generations');
  assert.equal(edit, 'v1/images/edits');
  assert.equal(text.size, '1024x512');
  assert.equal(photo.size, text.size);
  assert.equal(text.true_cfg_scale, 2);
  assert.equal(photo.true_cfg_scale, '2');
  assert.equal(photo.strength, '1');
  assert.equal(masked.prompt, '');
  assert.ok(masked.mask.size > 0);
  assert.equal(masked.size, undefined);
  for (const [, body] of sent) {
    assert.equal(body.model, 'pano');
    assert.equal(body.world_mode, undefined);
  }
}
// Capability rows come from the selected local model or a cluster member.
// Older servers do not include them.
{
  assert.equal(imageFeatures({}).edit, true);
  assert.equal(imageFeatures({ capabilities: ['text-to-image'] }).xl, false);
  assert.equal(imageFeatures({ cluster: { capabilities: ['size-conditioning'] } }).xl, true);
  assert.deepEqual(imageFeatures({}).loraIds, []);
  const cluster = { lora_ids: ['ink', 'light'] };
  assert.deepEqual(imageFeatures({ cluster }).loraIds, ['ink', 'light']);
  assert.deepEqual(imageFeatures({ cluster, lora_ids: ['light', 'oil'] }).loraIds, ['light', 'oil', 'ink']);
  assert.equal(imageFeatures({ capabilities: ['text-to-image'] }).edit, false);
  const v21 = imageFeatures({ capabilities: ['text-to-image', 'image-edit'] });
  assert.ok(v21.edit && !v21.mask && !v21.strength && !v21.requiresImage);
  assert.equal(imageFeatures({ capabilities: ['inpainting'] }).requiresMask, true);
  assert.equal(imageFeatures({ world_mode: 'image' }).requiresMask, false);
  assert.equal(imageFeatures({ world_mode: 'sky' }).requiresMask, true);
  const layered = imageFeatures({ capabilities: ['layer-decomposition'] });
  assert.ok(layered.layered && layered.requiresImage && !layered.mask);
  const exact = '18446744073709551615';
  assert.ok(validSeed(exact) && validSeed('0'));
  for (const bad of ['18446744073709551616', '-1', '1.5', '1e3', '']) assert.equal(validSeed(bad), false);

  const image = { url: 'data:image/png;base64,iVBORw0KGgo=' };
  let events;
  let request;
  const session = new HttpImage({
    async raw(path, init) {
      request = { path, body: init.json || Object.fromEntries(init.body) };
      return new Response(events.map((e) => 'data: ' + JSON.stringify(e) + '\n\n').join(''));
    },
  }, 'alias');
  const original = globalThis.Image;
  globalThis.Image = class {
    set src(_) { this.naturalWidth = 64; this.naturalHeight = 32; this.onload(); }
  };
  try {
    const complete = {
      type: 'image_edit.completed', seed: Number(exact), seed_str: exact, node: 'worker', node_id: 'w1', b64_json: 'YQ==',
      sampler: 'euler_trailing', prompt_syntax: 'compel', guidance: 7.5, image_guidance: 1.75,
      steps: 8, requested_steps: 10, step_unit: 'denoising', elapsed_seconds: 1.8, generation_seconds: 1.1,
    };
    events = [complete];
    const params = { sampler: 'euler_trailing', prompt_syntax: 'compel', image_guidance: 1.75 };
    const edited = await session.generate({ image, prompt: 'update', seed: exact, options: params });
    assert.deepEqual([request.body.sampler, request.body.prompt_syntax, request.body.image_guidance], ['euler_trailing', 'compel', '1.75']);
    assert.deepEqual([edited.sampler, edited.promptSyntax, edited.imageGuidance, edited.guidance], ['euler_trailing', 'compel', 1.75, 7.5]);
    assert.equal(request.body.seed, exact);
    assert.equal(edited.url, 'data:image/png;base64,YQ==');
    assert.deepEqual([edited.seed, edited.node, edited.steps, edited.requestedSteps, edited.elapsed, edited.generation], [exact, 'worker', 8, 10, 1.8, 1.1]);
    const framing = { original_size: '768, 1024', crops_coords_top_left: '0, 27', negative_target_size: [512, 512], target_size: '' };
    events = [{ ...complete, ...hints }];
    const composed = await session.generate({ options: framing });
    assert.deepEqual(composed.sizes, hints);
    assert.deepEqual(request.body.original_size, [768, 1024]);
    assert.deepEqual(request.body.crops_coords_top_left, [0, 27]);
    assert.equal(request.body.target_size, undefined);
    await session.generate({ image, options: framing });
    assert.equal(request.body.negative_target_size, '512,512');
    assert.equal(request.body.crops_coords_top_left, '0,27');
    await assert.rejects(session.generate({ options: { target_size: '0,64' } }), /target_size/);
    const options = { image, layers: 2, mask: image, strength: 1, width: 512, height: 512 };
    const layer = { ...complete, layers: 2, layer_index: 0, layer_order: 'back_to_front', caption: 'test' };
    events = [{ ...layer, layer_index: 1, b64_json: 'Yg==' }, layer];
    const output = await session.generate(options);
    assert.equal(request.path, 'v1/images/edits');
    assert.equal(request.body.prompt, '');
    assert.equal(request.body.layers, '2');
    assert.equal(request.body.resolution, '640');
    for (const key of ['mask', 'strength', 'size', 'n']) assert.equal(request.body[key], undefined);
    assert.deepEqual(output.layers, ['data:image/png;base64,YQ==', 'data:image/png;base64,Yg==']);
    assert.equal(output.caption, 'test');
    const files = { remember: v => v };
    const signal = new AbortController().signal;
    const data = [1, 0].map(i => ({ ...layer, layer_index: i, file_id: 'file-' + i, download_url: '/download/' + i }));
    const job = await imageFromJob({ data }, files, signal);
    assert.deepEqual(job.layers, ['/download/0', '/download/1']);
    assert.equal(job.seed, exact);
    const sized = await imageFromJob({ data: [{ ...data[1], layers: 1, size: '768x576' }] }, files, signal);
    assert.deepEqual([sized.width, sized.height], [768, 576]);
    const invalid = await imageFromJob({ data: [{ ...data[1], layers: 1, size: '0x4096' }] }, files, signal);
    assert.deepEqual([invalid.width, invalid.height], [64, 32]);
    await assert.rejects(imageFromJob({ data: [data[0], data[0]] }, files, signal), /sequence/);
    await assert.rejects(imageFromJob({ data: [data[0]] }, files, signal), /sequence/);
    await assert.rejects(imageFromJob({ data: [complete] }, files, signal), /sequence/);
    await assert.rejects(imageFromJob({ data: [] }, files, signal), /no image result/);
    events = [layer];
    await assert.rejects(session.generate(options), /1 of 2 layers/);
    events = [layer, layer];
    await assert.rejects(session.generate(options), /sequence/);
    events = [{ ...layer, layer_order: 'front_to_back' }];
    await assert.rejects(session.generate(options), /sequence/);
    events = [{ ...layer, layer_index: 2 }];
    await assert.rejects(session.generate(options), /sequence/);
    events = [layer, { type: 'error', error: { message: 'stopped' } }];
    await assert.rejects(session.generate(options), /stopped/);
    for (const layers of [0, 1.5, 9]) await assert.rejects(session.generate({ ...options, layers }), /1 to 8/);
    events = [{ ...complete, seed: null, seed_str: null, step_unit: 'tiles' }];
    const upscaled = await session.generate({ image, scale: 2, steps: 15, seed: exact, strength: 1, prompt: 'ignored' });
    assert.equal(request.body.scale, '2');
    assert.equal(request.body.prompt, '');
    for (const key of ['steps', 'seed', 'strength']) assert.equal(request.body[key], undefined);
    assert.equal(upscaled.seed, null);
    // The user can cancel even while the browser is decoding a completed PNG.
    const pending = session.generate({ prompt: 'test' });
    session.stop();
    await assert.rejects(pending, { name: 'AbortError' });
  } finally {
    if (original === undefined) delete globalThis.Image;
    else globalThis.Image = original;
  }
}
// Keep input bytes and filenames intact. Depth statistics and previews
// use distinct video response formats, while OCR always returns a page.
{
  const calls = [];
  const { signal } = new AbortController();
  const source = new File(['data'], 'frame.png');
  const pixels = Buffer.alloc(8);
  pixels.writeFloatLE(2.25);
  pixels.writeFloatLE(Infinity, 4);
  let reply;
  const api = {
    async raw(path, init) {
      assert.equal(init.method, 'POST');
      assert.equal(init.signal, signal);
      calls.push([path, Object.fromEntries(init.body)]);
      return reply;
    },
  };
  reply = Response.json({ width: 2, height: 1, depth: pixels.toString('base64') });
  const data = await inspect(api, 'depth', 'depth', source, { focal_px: '', exif: false, include_depth: true }, signal);
  assert.equal(depthAt(data, 0, 0), 2.25);
  assert.equal(depthAt(data, 1, 0), Infinity);
  assert.deepEqual(calls.pop(), ['v1/images/depth', { model: 'depth', file: source, exif: 'false', include_depth: 'true' }]);
  reply = Response.json({ width: 3, height: 1, depth: pixels.toString('base64') });
  await assert.rejects(inspect(api, 'depth', 'depth', source, {}, signal), /Incomplete depth/);
  reply = Response.json({ text: '日本語' });
  assert.equal((await inspect(api, 'ocr', 'reader', source, { det_thresh: 0, plain: true }, signal)).text, '日本語');
  assert.deepEqual(calls.pop(), ['v1/ocr', { model: 'reader', file: source, det_thresh: '0', plain: 'true' }]);
  const clip = new File(['video'], 'test.mkv');
  for (const response_format of ['mp4', 'f32', 'json']) {
    reply = response_format === 'json' ? Response.json({ frames: 4 }) : new Response('blob');
    const video = await inspect(api, 'video', 'depth', clip, { response_format, overlap: 0 }, signal);
    assert.deepEqual(calls.pop(), ['v1/videos/depth', { model: 'depth', file: clip, response_format, overlap: '0' }]);
    if (response_format === 'json') assert.equal(video.frames, 4);
    else assert.equal(await video.text(), 'blob');
  }
}
assert.deepEqual(readDocuments('[0, 4294967295]', 'json', false), [[0, 4294967295]]);
assert.throws(() => readDocuments('[[4294967296]]', 'json', false), /token IDs/);
assert.throws(() => readDocuments('[[1, 2]]', 'json', true), /text/);
assert.throws(() => readDocuments('"first"\n{}', 'jsonl', true), /Document 2/);
assert.throws(() => denseVectors({ data: [{ index: 0, embedding: 'AA==' }] }, 1), /Incomplete/);
assert.throws(() => denseVectors({ data: [{ index: 0, embedding: [1] }, { index: 0, embedding: [2] }] }, 2), /index/);
{
  const response = { data: [{ index: 1, embedding: [1, 0] }, { index: 0, embedding: [0, 1] }] };
  const vectors = denseVectors(response, 2);
  assert.equal(documentVectors(response, vectors, 15), null);
  const cached = documentVectors(response, vectors, 16);
  assert.deepEqual(cached.vectors, [[1, 0]]);
  assert.equal(cached.items[0], response.data[0]);
  response.data[0].colbert = [[1, 0]];
  assert.equal(documentVectors(response, vectors), null);
}
assert.equal(documentLimit(true), 128);
assert.equal(documentLimit(false), 2047);
for (const n of ['', 1, 8192]) assert.equal(validCount(n), true);
for (const n of [0, -1, 1.1, Infinity, NaN]) assert.equal(validCount(n), false);

{
  const inputs = [new File(['a'], 'first.WAV'), new File(['b'], 'second.flac')];
  const { signal } = new AbortController();
  const api = {
    async post(path, body, init) {
      assert.equal(path, 'v1/embeddings');
      assert.equal(init.signal, signal);
      assert.equal(body.model, 'giga');
      assert.equal(body.encoding_format, 'base64');
      assert.deepEqual(body.input, [
        { type: 'input_audio', input_audio: { data: 'YQ==', format: 'wav' } },
        { type: 'input_audio', input_audio: { data: 'Yg==', format: 'flac' } },
      ]);
      const bytes = Buffer.alloc(body.pooling === 'mean' ? 8 : 16);
      bytes.writeFloatLE(3.125);
      if (body.pooling === 'none') bytes.writeFloatLE(-2.5, 12);
      return { data: [1, 0].map((index) => ({ index, embedding: bytes.toString('base64'), frames: 2, frame_secs: 0.04 })) };
    },
  };
  const [one, two] = await embedAudio(api, 'giga', inputs, 'mean', signal);
  assert.equal(one.rows, 1);
  assert.equal(one.name, 'first.WAV');
  assert.deepEqual(one.vector(0), [3.125, 0]);
  assert.equal(cosine(one.vector(0), two.vector(0)), 1);
  const [frames] = await embedAudio(api, 'giga', inputs, 'none', signal);
  assert.equal(frames.rows, 2);
  assert.deepEqual(frames.vector(1), [0, -2.5]);
  await assert.rejects(embedAudio(api, 'giga', inputs, 'none', AbortSignal.abort()), /abort/i);
}
const transcription = [
  { kind: 'transcription', specs: ['alias'], usable: true },
  { kind: 'transcription', specs: ['giga'], usable: true, capabilities: ['speech-to-text', 'embeddings'] },
  { kind: 'transcription', specs: ['asr'], usable: true, capabilities: ['speech-to-text'] },
];
assert.deepEqual(cachedCheckpoints(transcription, 'audio_embedding', new Set()).map((m) => m.spec), ['alias', 'giga']);
assert.equal(cachedCheckpoints(transcription, 'transcription', new Set()).length, 3);
assert.equal(catalogFamilies([{ kind: 'audio', model: 'inworld/voice-isolator' }], 'audio').length, 1);
{
  const { signal } = new AbortController();
  const file = new File(['clip'], 'clip.wav');
  const api = {
    async raw(path, init) {
      assert.equal(path, 'v1/audio/isolations');
      assert.equal(init.method, 'POST');
      assert.equal(init.signal, signal);
      assert.deepEqual(Object.fromEntries(init.body), {
        model: 'speaker', file, response_format: 'json', output_sample_rate: '0', lookahead_frames: '0',
      });
      return Response.json({ sample_rate: 44100, duration: 1, seconds: 0.5, voice: 'YQ==', background: 'Yg==' });
    },
  };
  const tracks = await isolate(api, 'speaker', file, { output_sample_rate: 0, lookahead_frames: 0, cache_frames: '' }, signal);
  assert.equal(tracks.rate, 44100);
  assert.equal(tracks.voice.type, 'audio/wav');
  assert.equal(await tracks.voice.text(), 'a');
  assert.equal(await tracks.background.text(), 'b');
}

// Retain original inputs and options, independent of later edits. The
// progress meter is not the original sampling schedule.
{
  const max = '18446744073709551615';
  const job = { id: 'v1', seed_str: max, seed: Number(max), requested_steps: 8, steps: 7 };
  const f = new FormData();
  f.append('steps', '8');
  f.append('references[]', 'file-one');
  f.append('references[]', 'file-two');
  assert.equal(videoSeed(job), max);
  assert.equal(videoSeed({ seed: 0 }), '0');
  assert.equal(videoSeed({ seed: Number(max) }), null);
  for (const url of ['', '  ', 'https://example.com/hook?name=job', ' HTTPS://example.com:8443/ ']) assert.equal(callbackIssue(url), '');
  for (const url of ['x', 'http://example.com', 'https:v', 'https:///example.com', 'https://x y', 'https://user:pw@example.com', 'https://example.com/#hook']) {
    assert.ok(callbackIssue(url));
  }
  const url = 'https://example.com/video';
  assert.equal(callbackIssue(url.padEnd(2048, 'a')), '');
  assert.ok(callbackIssue(url.padEnd(2049, 'a')));
  assert.ok(callbackIssue(url + '/送信'));
  f.set('callback_url', url);
  f.set('callback_secret', 'test');
  assert.deepEqual(currentJob(null, { ...job, callback_url: url, callback_secret: 'test' }), job);
  assert.equal(saveReplay(new Map(), job, f, 10).size, 0);
  assert.equal(saveReplay(new Map(), { seed: null }, f).size, 0);
  let recent = saveReplay(new Map(), job, f);
  f.set('steps', '42');
  const saved = recent.get('v1').form;
  assert.equal(saved.get('seed'), max);
  assert.equal(saved.get('steps'), '8');
  assert.equal(saved.has('callback_url'), false);
  assert.equal(saved.has('callback_secret'), false);
  assert.deepEqual(saved.getAll('references[]'), ['file-one', 'file-two']);
  for (let i = 2; i < 10; i++) recent = saveReplay(recent, { ...job, id: 'v' + i }, f);
  assert.equal(recent.size, 8);
  assert(!recent.has('v1'));
  const done = { status: 'completed', progress: 100 };
  const live = { status: 'in_progress', progress: 80 };
  assert.equal(currentJob(done, live), done);
  assert.equal(currentJob(live, { ...live, progress: 10 }), live);
  assert.equal(currentJob(live, { status: 'queued', progress: 0 }), live);
  assert.equal(currentJob(live, done), done);
  const notified = { ...done, callback_status: 'delivered' };
  assert.deepEqual(currentJob(notified, { ...done, callback_status: 'pending' }), notified);
  assert.deepEqual(currentJob(notified, done), notified);
  assert.equal(callbackLabel(notified), 'Notification delivered');
  assert.equal(callbackLabel({ callback_status: url }), '');
}

// Raw text, delayed scores, cached tokens and failure handling in SSE.
{
  const { signal } = new AbortController();
  const frame = value => 'data: ' + JSON.stringify(value) + '\n\n';
  const choice = data => frame({ choices: [{ index: 0, ...data }] });
  const piece = (token, offset) => ({ tokens: [token], token_logprobs: [-1], text_offset: [offset], top_logprobs: [{ [token]: -1 }] });
  const start = 'event: progress\n' + frame({ stage: 'loading' }) + choice({ text: '朝' });
  const end = choice({ text: '日', logprobs: piece('朝', 0) }) + choice({ text: '', logprobs: piece('日', 1) }) +
    choice({ finish_reason: 'stop' }) + frame({ usage: { prompt_tokens: 4, completion_tokens: 2 } }) + 'data: [DONE]\n\n';
  const stages = [], texts = [];
  const load = body => readCompletion(new Response(body), signal, t => texts.push(t), t => stages.push(t));
  const result = await load(start + end);
  assert.deepEqual(stages, ['Loading the model…']);
  assert.deepEqual(texts, ['朝', '朝日']);
  assert.equal(result.usage.prompt_tokens, 4);
  assert.deepEqual(result.choices[0].logprobs.tokens, ['朝', '日']);
  assert.deepEqual(result.choices[0].logprobs.text_offset, [0, 1]);
  await assert.rejects(load(start), /stream ended/);
  await assert.rejects(load(start + frame({ error: { message: 'Model error' } })), /Model error/);
}

// Preserve sample values across SSE boundaries without decoding to float
// and re-quantizing. Interrupted streams do not produce a completed WAV.
{
  const play = (...events) => readSpeech(new Response(events.map(e => 'data: ' + JSON.stringify(e) + '\n\n').join('')),
    new AbortController().signal, () => {});
  const delta = { type: 'speech.audio.delta', sample_rate: 44100, audio: 'AID/fw==' };
  const done = { type: 'speech.audio.done', sample_rate: 44100 };
  const { wav } = await play(delta, delta, done);
  assert.deepEqual([...new Uint8Array(await wav.arrayBuffer()).slice(44)], [0, 128, 255, 127, 0, 128, 255, 127]);
  await assert.rejects(play(delta), /ended before/);
  await assert.rejects(play(done), /no samples/);
  await assert.rejects(play({ ...delta, audio: 'AA==' }, done), /Incomplete audio/);
  await assert.rejects(play({ ...delta, sample_rate: undefined }, done), /sample rate/);
  await assert.rejects(play(delta, { ...done, sample_rate: 24000 }), /sample rate changed/);
  await assert.rejects(play(delta, { error: { message: 'No speech' } }), /No speech/);
}
// A voice chat has a text delta, audio chunks, and its own finish marker.
{
  const transcript = [];
  const voice = (...events) => readVoice(new Response(events.map(e =>
    'data: ' + (e === '[DONE]' ? e : JSON.stringify(e)) + '\n\n').join('')), new AbortController().signal,
    () => {}, text => transcript.push(text));
  const frame = (audio, finish_reason = null) => ({ choices: [{ delta: { audio }, finish_reason }] });
  const delta = frame({ data: 'AID/fw==', sample_rate: 22050 });
  const last = { ...frame({ sample_rate: 22050 }, 'length'), usage: { completion_tokens: 9 } };
  const out = await voice(frame({ transcript: 'First' }), delta, frame({ transcript: ' word' }), delta, last, '[DONE]');
  assert.equal(out.text, 'First word');
  assert.deepEqual(transcript, ['First', 'First word']);
  assert.equal(out.finish, 'length');
  assert.equal(out.tokens, 9);
  const bytes = new Uint8Array(await out.wav.arrayBuffer());
  assert.equal(new DataView(bytes.buffer).getUint32(24, true), 22050);
  assert.deepEqual([...bytes.slice(44)], [0, 128, 255, 127, 0, 128, 255, 127]);
  await assert.rejects(voice(delta, '[DONE]'), /ended before/);
  await assert.rejects(voice(delta, frame({ sample_rate: 24000 }, 'stop')), /sample rate changed/);
  await assert.rejects(voice({ error: { message: 'No recording' } }), /No recording/);
}
console.log('Browser loader, chat, vision, embedding, voice isolation and speech streaming checks passed');
