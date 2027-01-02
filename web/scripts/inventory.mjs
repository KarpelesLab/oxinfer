// No browser or network needed. The API snapshots can arrive out of order.
import assert from 'node:assert/strict';
import { ApiError } from '../src/lib/api.js';
import { allModels, catalogGroups, clusterModel, modelTools, modelsOf, refresh, setup, startPolling, store } from '../src/lib/native.js';
import { readPages } from '../src/lib/documents.js';

const docModel = { kind: 'chat', model: 'baidu/Unlimited-OCR-2', capabilities: ['text', 'image-input'] };
assert.deepEqual(catalogGroups(docModel), ['chat', 'ocr', 'vision']);
assert.equal(modelTools(docModel)[0].label, 'Document OCR');
assert.equal(modelTools({ ...docModel, model: 'baidu/Unlimited-SVG' })[0].label, 'Redraw as SVG');
assert.equal(modelTools({ ...docModel, model: 'org/other' })[0].kind, 'chat');
assert.deepEqual(readPages('Text without tags'), [{ text: 'Text without tags', blocks: [] }]);
const [truncated] = readPages('Prefix<PAGE><BLOCK>title[1,0,2,9999]<FORK>Heading<BLOCK>partial');
assert.equal(truncated.text, 'Heading\npartial');
assert.equal(truncated.blocks[0].box, undefined);

const local = { id: 'voice', kind: 'speech', capabilities: ['text-to-speech'], loaded: false };
const other = { id: 'vision', source: 'org/vision', usable: true, kind: 'image', context_length: 4096,
  capabilities: ['text', 'image-input', 'text-to-image'], members: [], loaded: [{ name: 'worker' }], loading: [] };
const status = { role: 'admin', models: [local], cluster: 1, downloads: [] };
const cluster = { models: [other, { ...other, id: 'voice' }, { ...other, id: 'offline', usable: false }], downloads: [] };
let fetches = 0;
let release;
const pending = new Promise(resolve => { release = resolve; });
setup({
  key: 'first',
  async status() { ++fetches; return status; },
  async clusterModels() { return pending; },
}, {});
const saved = { setInterval: globalThis.setInterval, document: globalThis.document };
try {
  let poll;
  globalThis.setInterval = f => { poll = f; };
  globalThis.document = { addEventListener() {}, hidden: true };
  startPolling();
  poll();
  assert.equal(fetches, 0);
  document.hidden = false;
  poll(); poll(); poll();
  await new Promise(setImmediate);
  assert.equal(fetches, 1);
  // An explicit refresh after changing keys wins even if the old server replies late.
  store.api.key = 'second';
  store.api.status = async () => ({ role: 'user', models: [], cluster: 0, downloads: [] });
  await refresh();
  release(cluster);
  await new Promise(setImmediate);
  assert.equal(store.cluster, null);
  assert.deepEqual(allModels(), []);
  store.status = status;
  store.cluster = cluster;
  assert.deepEqual(allModels().map(m => m.id), ['voice', 'vision']);
  assert.deepEqual(modelsOf('chat').map(m => m.id), ['vision']);
  assert.equal(clusterModel('voice'), allModels()[0].cluster);
  assert.equal(allModels()[1].context_length, 4096);
  store.status.models = [{ ...other, loaded: false, control_type: 'flux', capabilities_source: 'catalog' }, local];
  store.cluster.models[0].capabilities = [];
  assert.equal(allModels()[0].control_type, undefined);
  assert.equal(allModels()[0].capabilities_source, undefined);
  assert.deepEqual(allModels()[0].capabilities, []);
  assert.deepEqual(modelsOf('chat'), []);
  store.cluster.models[0].loaded = [];
  assert.equal(allModels()[0].capabilities_source, 'catalog');
  assert.equal(allModels()[0].control_type, 'flux');
  store.api.status = async () => { throw new ApiError(401, 'key required'); };
  await refresh();
  assert.equal(store.needKey, true);
  assert.deepEqual(allModels(), []);
} finally {
  Object.assign(globalThis, saved);
}
console.log('Polling, role changes and cluster selection passed.');
