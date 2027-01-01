// No inference or network. Check the transport and file lifetime separately
// from the interactive browser coverage in files.cjs.
import assert from 'node:assert/strict';
import { HttpApi } from '../src/lib/api.js';
import { LARGE_MEDIA, appendMedia, signedUrl } from '../src/lib/files.js';

globalThis.document = { baseURI: 'https://local.example/ui/' };
globalThis.location = { hash: '' };
Object.defineProperty(globalThis, 'localStorage', { value: null, configurable: true });
const api = new HttpApi({ features: { files: true, file_max_bytes: LARGE_MEDIA + 8 } });
api.setKey('test');
const calls = [];
let next = 0;
let failUpload = false;
const descriptor = (id) => ({
  id, file_id: id, filename: 'scene.mp4', status: 'ready', content_type: 'video/mp4',
  expires_at: Math.floor(Date.now() / 1000) + 300, download_url: '/v1/files/' + id + '/content?signature=test',
});
globalThis.fetch = async (source, options) => {
  const url = new URL(source);
  const { method, body, headers } = options;
  calls.push([url.pathname, method]);
  if (method === 'PUT') {
    assert.equal(headers.Authorization, undefined);
    assert.equal(options.credentials, 'omit');
    assert.equal(options.redirect, 'error');
    assert.equal(url.search, '?signature=test');
    assert.equal(body.type, 'video/mp4');
    if (failUpload) return Response.json({ error: { message: 'upload refused' } }, { status: 413 });
    return Response.json(descriptor(url.pathname.split('/')[3]));
  }
  assert.equal(headers.Authorization, 'Bearer test');
  if (url.pathname === '/ui/v1/files') {
    const id = 'file-' + ++next;
    const { filename, content_type, bytes } = JSON.parse(body);
    assert.equal(filename, 'scene.mp4');
    assert.equal(content_type, 'video/mp4');
    assert.ok(bytes > 0);
    return Response.json({ file_id: id, status: 'pending', upload_url: '/v1/files/' + id + '/upload?signature=test' });
  }
  if (method === 'GET') return Response.json(descriptor(url.pathname.split('/').at(-1)));
  if (method === 'DELETE') return new Response(null, { status: 204 });
  assert.deepEqual(body.getAll('references[]'), ['file-1', 'file-1']);
  assert.equal(body.get('model'), 'test-model');
  return Response.json({});
};

const files = api.files;
const file = new File([new Uint8Array(LARGE_MEDIA)], 'scene.mp4', { type: 'video/mp4' });
const tiny = new File(['xyz'], 'scene.mp4', { type: 'video/mp4' });
const form = new FormData();
form.append('model', 'test-model');
appendMedia(form, 'references[]', file, file.name);
form.append('references[]', file);
await api.raw('v1/videos', { method: 'POST', body: form });
assert.equal(next, 1);
assert.equal(await files.input(tiny), null);
assert.equal(files.items[0].download_url, 'https://local.example/v1/files/file-1/content?signature=test');
assert.equal((await files.lookup('file-1')).file_id, 'file-1');
assert.equal(files.items.length, 1);
assert.equal(await files.input(files.items[0]), 'file-1');
await files.remove('file-1');
assert.equal(files.items.length, 0);
assert.equal(await files.input(file), 'file-2');
files.mode = 'inline';
assert.equal(await files.input(file), null);
files.mode = 'reference';
failUpload = true;
await assert.rejects(files.input(tiny), /upload refused/);
assert.deepEqual(calls.at(-1), ['/ui/v1/files/file-3', 'DELETE']);
await assert.rejects(files.input(new File([new Uint8Array(LARGE_MEDIA + 9)], 'too-big')), /limit/);
await assert.rejects(files.lookup('../wrong'), /file ID/);
assert.throws(() => files.remember({ ...descriptor('file-old'), expires_at: 1 }), /expired/);
for (const url of ['//elsewhere.example/', 'https://another.example/', 'javascript:void(0)', 'https://user@local.example/']) {
  assert.throws(() => signedUrl(url, api.base), /this server/);
}
api.setKey('other');
assert.equal(files.items.length, 0);
assert.equal(files.mode, 'auto');
assert.equal(new HttpApi({}).files.wants(file), false);
console.log('Temporary uploads, IDs, multipart reuse, expiration, deletion and key changes passed.');
