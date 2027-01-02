// Drive the embedded tools and job list without a live server.
const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright');
const { silence } = require('./fixtures/audio.cjs');
const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=', 'base64');
const source = { name: 'input.png', mimeType: 'image/png', buffer: png };
const model = kind => ({ id: kind, kind, loaded: true, source: kind });
const file = (id, content_type = 'image/png') => ({
  file_id: 'file-' + id, content_type, bytes: 83, download_url: '/v1/files/file-' + id + '/content?signature=once',
  expires_at: Math.floor(Date.now() / 1000) + 180, status: 'ready',
});

async function smoke(page, base) {
  page.setDefaultTimeout(7000);
  const errors = [], queries = [], requests = [];
  let policy = 'restricted', expired = false;
  const rows = new Map();
  const models = ['depth', 'segmentation', 'isolation', 'speech'].map(model);
  const speech = '/v1/audio/speech', isolate = '/v1/audio/isolations';
  const world = '/v1/images/world', depth = '/v1/images/depth', segment = '/v1/images/segment';
  const id = n => 'job_' + n.toString(16).padStart(32, '0');
  const output = {
    [isolate]: { voice: file('voice', 'audio/wav'), background: file('bg', 'audio/wav'), duration: 3, sample_rate: 44100, seconds: 2 },
    [speech]: file('solo', 'audio/wav'),
    [world]: file('world', 'application/vnd.oxinfer.viewer'),
    [depth]: { seconds: 1.5, width: 1, height: 1, png: file('small'), png16: file('inverse'), depth: file('depth', 'application/octet-stream') },
    [segment]: { width: 1, height: 1, instances: [{ area: 1, score: .98, bbox: [0, 0, 1, 1], mask: file('mask') }] },
    '/v1/videos/depth': { width: 16, height: 16, frames: 2, fps: 5, seconds: 1.2, per_frame: [{}, {}] },
  };
  const hook = 'https://example.org/ready?private=123';
  page.on('pageerror', e => errors.push(e.message));
  await page.route(/\/(api|v1)\//, async route => {
    const req = route.request();
    const { pathname, searchParams } = new URL(req.url());
    const send = (json, status = 200) => route.fulfill({ json, status });
    if (pathname === '/api/web/info') return send({ oxinfer: true, features: { files: true, world: true, media: true } });
    if (searchParams.has('signature')) {
      assert(!req.headers().authorization);
      if (pathname.includes('world')) errors.push('fetched offline viewer');
      return route.fulfill({ contentType: 'image/png', body: png });
    }
    assert.equal(req.headers().authorization, 'Bearer client');
    if (pathname === '/api/web/status') return send({ role: 'user', models, downloads: [], job_callbacks: { policy, enabled: policy !== 'disabled' } });
    if (pathname === '/v1/audio/voices') return send({ family: 'zonos', data: [{ id: 'tiny', name: 'Tiny' }] });
    if (pathname === '/v1/jobs') {
      queries.push(Object.fromEntries(searchParams));
      const all = Array.from(rows.values()).reverse().filter(item => ['status', 'endpoint', 'model', 'callback_status']
        .every(k => !searchParams.has(k) || searchParams.get(k) === item[k]));
      const after = searchParams.get('after');
      if (after && expired) return send({ error: { message: 'Missing cursor' } }, 404);
      const start = after ? all.findIndex(row => row.id === after) + 1 : 0;
      const data = all.slice(start, start + Number(searchParams.get('limit')));
      return send({ object: 'list', data, last_id: data.at(-1)?.id, has_more: start + data.length < all.length });
    }
    if (pathname.startsWith('/v1/jobs/')) {
      const [, , , key, action] = pathname.split('/');
      const row = rows.get(key);
      if (!row) return send({ error: { message: 'Missing job' } }, 404);
      if (action === 'cancel') {
        assert.equal(req.method(), 'POST');
        row.status = 'cancelled';
      }
      if (req.method() === 'DELETE') {
        rows.delete(key);
        return send({ id: key, deleted: true });
      }
      if (row.status === 'queued') row.status = 'completed';
      row.elapsed_ms = 1650;
      row.completed_at = 1800000002;
      if (row.callback_status === 'pending') row.callback_status = 'delivered';
      return send({ ...row, result: row.status === 'completed' ? output[row.endpoint] : undefined });
    }
    if (output[pathname]) {
      const body = req.headers()['content-type'].includes('multipart/form-data') ? Object.fromEntries(await new Response(req.postDataBuffer(),
        { headers: { 'content-type': req.headers()['content-type'] } }).formData()) : req.postDataJSON();
      requests.push(body);
      const key = id(requests.length);
      const row = { id: key, model: body.model ?? null, object: 'job', endpoint: pathname, status: 'queued', created_at: 1800000000, elapsed_ms: 157 };
      if (body.callback_url) row.callback_status = 'pending';
      rows.set(key, row);
      // Some jobs already finish before the client starts polling.
      if (pathname === speech || pathname === isolate) {
        row.status = 'completed';
        const result = Array.isArray(body.input) ? { data: [1, 0].map(index => ({ index, ...file('batch' + index, 'audio/wav') })) } : output[pathname];
        return send({ ...row, result }, 202);
      }
      return send(row, 202);
    }
    errors.push(pathname);
    return send({});
  });
  const label = name => page.getByLabel(name, { exact: true });
  const button = name => page.getByRole('button', { name, exact: true });
  const link = name => page.getByRole('link', { name, exact: true });
  const text = name => page.getByText(name, { exact: true });
  const background = label('Run in background');
  const recent = label('Recent jobs');
  const openJobs = button('Open media jobs');
  await page.goto(base + '?mode=depth#key=client');
  await button('3D panorama').click();
  await label('Panorama').setInputFiles(source);
  await label('Radial depth map (optional)').setInputFiles({ name: 'radial.f32', mimeType: 'application/octet-stream', buffer: Buffer.alloc(4) });
  await page.getByRole('combobox', { name: 'Export format' }).selectOption('viewer');
  await background.check();
  await label('Notify a service when this job ends').check();
  const callback = label('Callback URL (optional)');
  await page.getByText(/only allows approved destinations/).waitFor();
  await callback.fill('http://example.org');
  assert(await button('Build Offline HTML viewer').isDisabled());
  await callback.fill(hook);
  await button('Build Offline HTML viewer').click();
  await text(id(1)).waitFor();
  await text('Notification pending').waitFor();
  await text('157 ms elapsed').waitFor();
  assert.equal(requests[0].model, undefined);
  assert.equal(requests[0].async, true);
  assert.equal(requests[0].file_mode, 'reference');
  assert.equal(requests[0].callback_url, hook);
  assert.equal(await callback.count(), 0);
  await page.getByRole('link', { name: /Download world.html/ }).waitFor();
  await text('1.65 s elapsed').waitFor();
  await openJobs.click();
  await link('Download world.html').waitFor();
  await text('1.65 s elapsed').waitFor();
  assert.equal(await page.locator('time').getAttribute('datetime'), new Date(1800000002000).toISOString());
  await text('Notification delivered').waitFor();
  assert.equal(await page.locator('iframe, object').count(), 0);
  assert.equal(queries.length, 0);
  await link('Depth').click();
  await label('Image file').setInputFiles(source);
  await label('Include per-pixel distances').check();
  await background.check();
  await button('Estimate depth').click();
  await text(id(2)).waitFor();
  assert.equal(requests[1].async, 'true');
  assert.equal(requests[1].file_mode, 'reference');
  assert.equal(requests[1].callback_url, undefined);
  await link('Save float32 depth').waitFor();
  await openJobs.click();
  await link('Download depth.f32').waitFor();
  await link('Download inverse-depth.png').waitFor();
  await button('Copy file ID for depth.png').waitFor();
  await link('Segment').click();
  await label('Image').setInputFiles(source);
  await label('Objects to find').fill('cat');
  await background.check();
  await button('Find objects').click();
  await text(id(3)).waitFor();
  await text('1 of 1 selected').waitFor();
  assert.equal(requests[2].prompt, 'cat');
  await button('Find objects').click();
  await text(id(4)).waitFor();
  await label('Objects to find').fill('new input');
  await openJobs.click();
  await button('Cancel job').click();
  await page.locator('strong[role=status]').filter({hasText:'Cancelled'}).waitFor();
  await label('Jobs in this tab').selectOption(id(3));
  await link('Download mask-1.png').waitFor();
  await text('98% confidence').waitFor();
  const next = page.waitForEvent('download');
  await button('Save boxes as JSON').click();
  const boxes = JSON.parse(await require('node:fs/promises').readFile(await (await next).path(), 'utf8'));
  assert.deepEqual(boxes.instances, [{ area: 1, score: .98, bbox: [0, 0, 1, 1] }]);
  await page.setViewportSize({ width: 340, height: 800 });
  await text('Find recent jobs on this server').click();
  await recent.waitFor();
  await label('Task').selectOption(world);
  await label('Status').selectOption('completed');
  await recent.waitFor();
  assert.deepEqual(queries.at(-1), { limit: '16', endpoint: world, status: 'completed' });
  assert.equal(await recent.locator('option').count(), 2);
  await recent.selectOption(id(1));
  await link('Download world.html').waitFor();
  assert(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth + 1));
  const state = await page.evaluate(() => JSON.stringify([localStorage, sessionStorage, location.href, history.state]));
  assert.doesNotMatch(state, /signature=|private=|job_|input\.png/);
  const special = 'Case / X+1';
  for (let n = 100; n < 120; n++) rows.set(id(n), { ...rows.get(id(1)), id: id(n), model: special, callback_status: 'failed' });
  await label('Notification').selectOption('failed');
  await label('Model ID').fill(special);
  await recent.waitFor();
  const expected = { limit: '16', endpoint: world, status: 'completed', callback_status: 'failed', model: special };
  assert.deepEqual(queries.at(-1), expected);
  assert.equal(await recent.locator('option').count(), 17);
  assert(await button('Newer jobs').isDisabled());
  await button('Older jobs').click();
  await text('Page 2').waitFor();
  assert.deepEqual(queries.at(-1), { ...expected, after: id(104) });
  assert.equal(await recent.locator('option').count(), 5);
  assert(await button('Older jobs').isDisabled());
  await recent.selectOption(id(103));
  await text('Notification failed').waitFor();
  await button('Newer jobs').click();
  await text('Page 1').waitFor();
  assert.deepEqual(queries.at(-1), expected);
  assert(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth + 1));
  expired = true;
  await button('Older jobs').click();
  await text('That page expired. Showing the newest matches.').waitFor();
  assert.deepEqual(queries.at(-1), expected);
  assert.equal(queries.at(-2).after, id(104));
  expired = false;
  for (let n = 100; n < 120; n++) rows.delete(id(n));
  await button('Clear filters').click();
  await recent.waitFor();
  assert.deepEqual(queries.at(-1), { limit: '16' });
  await page.setViewportSize({ width: 1280, height: 800 });
  policy = 'disabled';
  await page.reload();
  await text('Find recent jobs on this server').click();
  await recent.selectOption(id(2));
  await link('Download depth.f32').waitFor();
  page.once('dialog', d => d.accept());
  await button('Delete job record').click();
  await page.getByText(/No jobs in this list/).waitFor();
  assert(!rows.has(id(2)));
  await link('Depth').click();
  await button('Video').click();
  await label('Video file').setInputFiles({ name: 'scene.mp4', mimeType: 'video/mp4', buffer: Buffer.alloc(8) });
  await page.locator('aside select').filter({ has: page.locator('option[value="json"]') }).selectOption('json');
  await background.check();
  await button('Estimate depth').click();
  await text(id(5)).waitFor();
  await text('Job notifications are disabled on this server.').waitFor();
  assert.equal(await label('Notify a service when this job ends').count(), 0);
  await openJobs.click();
  await button('Save per-frame JSON').waitFor();
  await link('Audio').click();
  await link('Isolate').click();
  await label('Audio file').setInputFiles({ name: 'voice.wav', mimeType: 'audio/wav', buffer: silence(3) });
  await label('Use part of the WAV').check();
  await label('Start (s)').fill('1.25');
  await label('End (s)').fill('0');
  assert.ok(await button('Isolate voice').isDisabled());
  await label('End (s)').fill('2.25');
  await page.getByRole('combobox', { name: 'Output sample rate' }).selectOption('44100');
  await background.check();
  await button('Isolate voice').click();
  await link('Download voice WAV').waitFor();
  assert.equal(requests.at(-1).async, 'true');
  assert.equal(requests.at(-1).output_sample_rate, '44100');
  assert.deepEqual(Buffer.from(await requests.at(-1).file.arrayBuffer()), silence(1));
  await openJobs.click();
  await link('Download voice.wav').waitFor();
  await link('Download background.wav').waitFor();
  await link('Audio').click();
  await link('Isolate').click();
  await link('Download voice WAV').waitFor();
  assert.equal(await label('Start (s)').inputValue(), '1.25');
  await link('Speak').click();
  const live = label('Play while generating');
  await live.check();
  assert(await background.isDisabled());
  const batch = page.getByLabel(/Generate one clip per line/);
  await batch.check();
  await background.check();
  await label('Voices by line (optional)').fill('tiny\nnone');
  await label('Text to say').fill('First\nSecond');
  await button('Speak').click();
  const clips = page.locator('.clip audio');
  await clips.nth(1).waitFor();
  assert.match(await clips.first().getAttribute('src'), /file-batch0/);
  assert.equal(await clips.first().getAttribute('preload'), 'none');
  assert.deepEqual(requests.at(-1).input, ['First', 'Second']);
  assert.deepEqual(requests.at(-1).voice, ['tiny', 'none']);
  assert.equal(requests.at(-1).stream_format, undefined);
  assert.equal(requests.at(-1).async, true);
  await openJobs.click();
  await link('Download speech-1.wav').waitFor();
  await link('Download speech-2.wav').waitFor();
  await link('Audio').click();
  await batch.uncheck();
  assert(await live.isDisabled());
  assert(!(await live.isChecked()));
  await label('Text to say').fill('Alone');
  await button('Speak').click();
  await clips.nth(2).waitFor();
  assert.equal(requests.at(-1).input, 'Alone');
  assert.equal(requests.at(-1).stream_format, undefined);
  assert.equal(await page.locator('audio[autoplay]').count(), 0);
  await openJobs.click();
  await link('Download speech.wav').waitFor();
  assert.deepEqual(errors, []);
}

async function main() {
  const { preview } = await import('vite');
  const vite = await preview({ root: path.resolve(__dirname, '..'), mode: 'native', base: '/', preview: { host: '127.0.0.1', port: 0 } });
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    await smoke(await browser.newPage(), vite.resolvedUrls.local[0]);
    console.log('Background media, signed files, callback opt-in, recent job filters and cancellation passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
