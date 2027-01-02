// Verify speech timing, selected clips, paging and handoff to transcription.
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
  page.setDefaultTimeout(7000);
  const model = { id: 'gigaam:vad', kind: 'vad', loaded: true, capabilities: ['voice-activity-detection'] };
  const models = [model, { id: 'stt', kind: 'transcription', loaded: true, capabilities: ['speech-to-text'] }];
  const errors = [], requests = [], downloads = [];
  const recording = silence(3);
  const input = { name: 'test.wav', mimeType: 'audio/wav', buffer: recording };
  const file = (n, content_type = 'audio/wav') => ({
    file_id: 'file-' + n, content_type, download_url: '/v1/files/file-' + n + '/content?signature=once', status: 'ready',
  });
  const id = 'job_' + '0'.repeat(32);
  const endpoint = '/v1/audio/segments';
  const times = [{ start: 0.2, end: 0.6 }, { start: 1.1, end: 1.8 }];
  const values = [0.2, 0.1, 0.8, 0.9, 0.4, 0.1];
  page.on('pageerror', e => errors.push(e.message));
  await page.route(/\/(api|v1)\//, async route => {
    const req = route.request();
    const { pathname, searchParams } = new URL(req.url());
    const send = (json, status = 200) => route.fulfill({ json, status });
    if (pathname === '/api/web/info') return send({ oxinfer: true, features: { files: true, file_max_bytes: 16 << 20 } });
    if (pathname === '/api/web/status') return send({ role: 'user', models, downloads: [] });
    if (searchParams.has('signature')) {
      assert.equal(req.headers().authorization, undefined);
      downloads.push(pathname);
      if (pathname.includes('file-scores')) return send(values);
      return route.fulfill({ contentType: 'audio/wav', body: silence(1) });
    }
    assert.equal(req.headers().authorization, 'Bearer client');
    if (pathname === '/v1/jobs') return send({ data: [] });
    if (pathname === endpoint) {
      const fields = Object.fromEntries(await new Response(req.postDataBuffer(), { headers: req.headers() }).formData());
      requests.push(fields);
      const offset = Number(fields.offset || 0);
      const result = { duration: 3, seconds: 0.15, offset, step_seconds: .5, total: times.length,
        segments: times.map(t => ({ ...t })) };
      if (fields.clips === 'true') {
        result.clip_offset = Number(fields.clip_offset || 0);
        const to = result.clip_offset + Number(fields.clip_limit);
        result.segments.forEach((row, i) => {
          const n = i + offset;
          if (n >= result.clip_offset && n < to) Object.assign(row, file(n));
        });
        if (to < result.total) result.next_clip_offset = to;
        if (fields.async) result.probabilities_file = file('scores', 'application/json');
        else result.probabilities = values;
      } else if (fields.mode === 'chunks') {
        result.total = 4098;
        if (!offset) result.next_offset = 4096;
      }
      return fields.async ? send({ id, object: 'job', model: model.id, endpoint, status: 'completed', result }, 202) : send(result);
    }
    errors.push(pathname);
    return send({});
  });
  const label = name => page.getByLabel(name, { exact: true });
  const button = name => page.getByRole('button', { name, exact: true });
  const link = name => page.getByRole('link', { name, exact: true });
  const text = name => page.getByText(name);
  async function download(control) {
    const event = page.waitForEvent('download');
    await control.click();
    return require('node:fs/promises').readFile(await (await event).path());
  }
  const start = button('Find speech');
  await page.goto(base + '?mode=vad#key=client');
  await label('Recording').setInputFiles(input);
  await label('Speech threshold').fill('.48');
  await label('End threshold').fill('.51');
  assert.ok(await start.isDisabled());
  await label('End threshold').fill('');
  await start.click();
  await text('1.10 s covered').waitFor();
  assert.equal(requests[0].file.size, recording.length);
  assert.equal(requests[0].threshold, '0.48');
  assert.equal(requests[0].model, model.id);
  assert.equal(requests[0].probabilities, 'false');
  for (const field of ['neg_threshold', 'file_mode', 'clip_limit', 'clip_offset', 'pad']) assert.equal(requests[0][field], undefined);
  assert.deepEqual(await download(link('Save local clip 1')), silence(.4));
  await button('Play region 2').click();
  await button('Pause region 2').waitFor();
  await page.waitForFunction(() => {
    const el = document.querySelector('audio');
    return el.paused && el.currentTime > 1.7 && el.currentTime < 2;
  });
  await button('Open 2 clips in Transcribe').click();
  await label('Recording in batch').waitFor();
  assert.equal(await label('Recording in batch').locator('option').count(), 2);
  assert.equal(requests.length, 1);
  await link('Audio').click();
  await link('Speech regions').click();
  await link('Save local clip 2').waitFor();
  await page.getByRole('combobox', { name: 'Output', exact: true }).selectOption('chunks');
  await label('Padding (s)').fill('3');
  await label('Maximum length (s)').fill('6');
  assert.ok(await start.isDisabled());
  await label('Maximum length (s)').fill('6.5');
  await start.click();
  await button('Analyze next page').click();
  await text('#4097').waitFor();
  assert.equal(requests.at(-1).offset, '4096');
  assert.equal(requests.at(-1).max_duration, '6.5');
  await button('Analyze previous page').click();
  await text('#1').waitFor();
  await label('Return 16 kHz mono WAV clips').check();
  await label('Include frame probabilities').check();
  await label('Clips per request').fill('33');
  assert.ok(await start.isDisabled());
  await label('Clips per request').fill('1');
  await start.click();
  await link('Save clip 1').waitFor();
  assert.equal(requests.at(-1).file_mode, 'reference');
  assert.equal(requests.at(-1).clip_limit, '1');
  assert.equal(downloads.length, 0);
  await label('Speech timeline').fill('1.2');
  await text('Speech probability 80.0%').waitFor();
  const csv = await download(button('Save regions (CSV)'));
  assert.equal(csv.toString(), 'region,start_seconds,end_seconds\r\n1,0.2,0.6\r\n2,1.1,1.8\r\n');
  const json = JSON.parse(await download(button('Save timings (JSON)')));
  assert.deepEqual(json.segments, times);
  assert.deepEqual(json.probabilities, values);
  assert.doesNotMatch(JSON.stringify(json), /signature|file-|b64_json/);
  await label('Padding (s)').fill('1');
  await button('Request next clips').click();
  await link('Save clip 2').waitFor();
  assert.equal(requests.at(-1).clip_offset, '1');
  assert.equal(requests.at(-1).pad, '3');
  await label('Run in background').check();
  await label('Notify a service when this job ends').check();
  await label('Callback URL (optional)').fill('https://example.org/ready');
  await label('Clips per request').fill('2');
  await start.click();
  await button('Show probabilities').waitFor();
  assert.equal(requests.at(-1).callback_url, 'https://example.org/ready');
  assert.equal(requests.at(-1).async, 'true');
  await page.setViewportSize({ width: 320, height: 900 });
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await button('Open media jobs').click();
  await label('Clip 1').waitFor();
  assert.equal(downloads.length, 0);
  await button('Show probabilities').click();
  await text('Speech probability 20.0%').waitFor();
  assert.deepEqual(downloads, ['/v1/files/file-scores/content']);
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  page.once('dialog', d => d.accept());
  await button('Open 2 clips in Transcribe').click();
  await label('Recording in batch').waitFor();
  assert.equal(await label('Recording in batch').locator('option').count(), 2);
  assert.deepEqual(errors, []);
}

async function main() {
  const { preview } = await import('vite');
  const vite = await preview({ root: path.resolve(__dirname, '..'), mode: 'native', base: '/', preview: { host: '127.0.0.1', port: 0 } });
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    await smoke(await browser.newPage(), vite.resolvedUrls.local[0]);
    console.log('Speech regions, local WAV clips, paging, exports, background jobs and batch handoff passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
