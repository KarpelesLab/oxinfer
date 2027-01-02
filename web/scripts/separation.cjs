// Exercise stem selection, direct upload and reusable outputs without weights.
const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright');

function silence(seconds) {
  const bytes = 44100 * 2 * 2 * seconds;
  const b = Buffer.alloc(44 + bytes);
  b.write('RIFF'); b.writeUInt32LE(bytes + 36, 4); b.write('WAVEfmt ', 8);
  b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(2, 22);
  b.writeUInt32LE(44100, 24); b.writeUInt32LE(44100 * 4, 28); b.writeUInt16LE(4, 32);
  b.writeUInt16LE(16, 34); b.write('data', 36); b.writeUInt32LE(bytes, 40);
  return b;
}

async function smoke(page, base) {
  page.setDefaultTimeout(6500);
  const model = { id: 'band', kind: 'separation', source: 'fixture', loaded: true, capabilities: ['source-separation'],
    sources: ['drums', 'bass', 'other', 'vocals', 'guitar', 'piano'], sample_rate: 44100, segment: 7.8 };
  const models = [model, { id: 'stt', kind: 'transcription', loaded: true }];
  const errors = [], requests = [], downloads = [];
  const recording = silence(9);
  const clip = silence(3);
  const input = { name: 'test.wav', mimeType: 'audio/wav', buffer: recording };
  const file = stem => ({ file_id: 'file-' + stem, stem, content_type: 'audio/wav', bytes: clip.length,
    download_url: '/v1/files/file-' + stem + '/content?signature=once', status: 'ready' });
  const id = 'job_' + '0'.repeat(32);
  let files = true, uploads = 0, result;
  const endpoint = '/v1/audio/separations';
  page.on('pageerror', e => errors.push(e.message));
  await page.route(/\/(api|v1)\//, async route => {
    const req = route.request();
    const { pathname, searchParams } = new URL(req.url());
    const send = (json, status = 200) => route.fulfill({ json, status });
    if (pathname === '/api/web/info') return send({ oxinfer: true, features: { files, file_max_bytes: 16 << 20 } });
    if (pathname === '/api/web/status') return send({ role: 'user', models, downloads: [] });
    if (searchParams.has('signature')) {
      assert.equal(req.headers().authorization, undefined);
      if (req.method() === 'PUT') {
        uploads++;
        assert.equal(req.headers()['content-type'], 'audio/wav');
        return send({ ...file('in'), bytes: recording.length });
      }
      downloads.push(pathname);
      return route.fulfill({ contentType: 'audio/wav', body: clip });
    }
    assert.equal(req.headers().authorization, 'Bearer user');
    if (pathname === '/v1/files') {
      assert.equal(req.postDataJSON().bytes, recording.length);
      return send({ file_id: 'file-in', upload_url: '/v1/files/file-in/content?signature=once' });
    }
    if (pathname === '/v1/jobs') return send({ data: [] });
    if (pathname === endpoint) {
      const fields = Object.fromEntries(await new Response(req.postDataBuffer(), { headers: req.headers() }).formData());
      requests.push(fields);
      const names = fields.stems?.split(',') ?? (fields.two_stems ? [fields.two_stems, 'no_' + fields.two_stems] : model.sources);
      result = { sample_rate: 44100, channels: 2, seconds: 1.25, data: names.map(stem =>
        files ? file(stem) : { stem, b64_json: clip.toString('base64') }) };
      return fields.async ? send({ id, object: 'job', model: model.id, endpoint, status: 'completed', result }, 202) : send(result);
    }
    errors.push(pathname);
    return send({});
  });
  const label = name => page.getByLabel(name, { exact: true });
  const select = name => page.getByRole('combobox', { name, exact: true });
  const button = name => page.getByRole('button', { name, exact: true });
  const link = name => page.getByRole('link', { name, exact: true });
  const text = name => page.getByText(name, { exact: true });
  const start = button('Separate stems');
  await page.goto(base + '?mode=separate#key=user');
  await label('Audio file').setInputFiles(input);
  await page.getByText(/About .* total/).waitFor();
  await label('Split long recordings').uncheck();
  await page.getByText(/Enable splitting/).waitFor();
  assert.ok(await start.isDisabled());
  await label('Split long recordings').check();
  await label('Segment (s)').fill('8');
  assert.ok(await start.isDisabled());
  await label('Segment (s)').fill('6.5');
  await label('Overlap').fill('1');
  assert.ok(await start.isDisabled());
  await label('Overlap').fill('0.4');
  await label('Shifts').fill('1.5');
  assert.ok(await start.isDisabled());
  await label('Shifts').fill('2');
  await select('Output tracks').selectOption('some');
  assert.ok(await start.isDisabled());
  await label('Piano').check();
  await label('Drums').check();
  await select('WAV format').selectOption({ label: '16-bit PCM' });
  await select('Clipping').selectOption('clamp');
  await start.click();
  await link('Download Piano WAV').waitFor();
  assert.deepEqual(requests[0], { file: 'file-in', model: model.id, file_mode: 'reference', stems: 'piano,drums',
    pcm16: 'true', clip_mode: 'clamp', segment: '6.5', shifts: '2', split: 'true', overlap: '0.4' });
  assert.equal(uploads, 1);
  assert.equal(downloads.length, 0);
  assert.equal(await link('Download Piano WAV').getAttribute('download'), 'test-piano.wav');
  await page.locator('audio').evaluate(a => { a.currentTime = 1; });
  await button('Piano').click();
  await page.waitForFunction(() => document.querySelector('audio').currentTime >= 1);
  assert.ok(downloads.every(p => p.includes('file-piano')));
  await select('Output tracks').selectOption('pair');
  await select('Stem').selectOption('vocals');
  await label('Run in background').check();
  await start.click();
  await link('Download Without vocals WAV').waitFor();
  assert.equal(uploads, 1);
  assert.equal(requests[1].two_stems, 'vocals');
  assert.equal(requests[1].async, 'true');
  assert.equal(requests[1].stems, undefined);
  await button('Open media jobs').click();
  await link('Download no_vocals.wav').waitFor();
  await link('Audio').click();
  await link('Separate').click();
  await link('Download Vocals WAV').waitFor();
  await label('Use temporary file').selectOption('file-vocals');
  await label('Run in background').uncheck();
  await start.click();
  await link('Download Vocals WAV').waitFor();
  assert.equal(requests[2].file, 'file-vocals');
  assert.equal(uploads, 1);
  await page.setViewportSize({ width: 320, height: 900 });
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));

  files = false;
  await page.reload();
  await label('Audio file').setInputFiles({ ...input, buffer: clip });
  await start.click();
  await link('Download Guitar WAV').waitFor();
  assert.match(await link('Download Guitar WAV').getAttribute('href'), /^blob:/);
  assert.equal(requests[3].file.size, clip.length);
  assert.equal(requests[3].pcm16, 'false');
  for (const key of ['file_mode', 'two_stems', 'stems', 'segment', 'clip_mode', 'async']) assert.equal(requests[3][key], undefined);
  assert.equal(await page.locator('.track').count(), 6);
  assert.equal(await page.locator('audio').count(), 1);
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await label('Use part of the WAV').check();
  await label('Start (s)').fill('1.2');
  await label('End (s)').fill('0.4');
  assert.ok(await start.isDisabled());
  await label('End (s)').fill('2.2');
  await page.getByText(/Only the selected 1.00 seconds/).waitFor();
  await start.click();
  await link('Download Guitar WAV').waitFor();
  assert.equal(requests[4].file.size, 44 + 44100 * 4);
  assert.deepEqual(Buffer.from(await requests[4].file.arrayBuffer()), silence(1));
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  assert.deepEqual(errors, []);
}

async function main() {
  const { preview } = await import('vite');
  const vite = await preview({ root: path.resolve(__dirname, '..'), mode: 'native', base: '/', preview: { host: '127.0.0.1', port: 0 } });
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    await smoke(await browser.newPage(), vite.resolvedUrls.local[0]);
    console.log('Demucs stems, direct upload, shared playback, background jobs, file reuse and inline outputs passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
