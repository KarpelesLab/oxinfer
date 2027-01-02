// Check both voice isolator checkpoints and single-track output formats.
const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright');
const { silence } = require('./fixtures/audio.cjs');

async function smoke(page, base) {
  page.setDefaultTimeout(6000);
  const model = (id, isolation) => ({ id, kind: 'isolation', capabilities: ['voice-isolation'], loaded: true, isolation });
  const models = [
    model('room', { mode: 'offline', sample_rate: 48000 }),
    model('live', { mode: 'streaming', sample_rate: 48000, lookahead_choices: [0, 4], default_lookahead: 4, attention_window_frames: 800 }),
  ];
  const requests = [], errors = [], signed = [];
  const input = { name: 'clip.wav', mimeType: 'audio/wav', buffer: silence(3) };
  const id = 'job_' + '1'.repeat(32);
  const endpoint = '/v1/audio/isolations';
  const file = (name, content_type = 'audio/wav') => ({ file_id: 'file-' + name, content_type, status: 'ready',
    download_url: '/v1/files/file-' + name + '/content?signature=once' });
  page.on('pageerror', e => errors.push(e.message));
  await page.route(/\/(api|v1)\//, async route => {
    const req = route.request();
    const { pathname, searchParams } = new URL(req.url());
    const send = (json, status = 200) => route.fulfill({ json, status });
    if (pathname === '/api/web/info') return send({ oxinfer: true, features: { files: true } });
    if (pathname === '/api/web/status') return send({ models, role: 'user', downloads: [] });
    if (searchParams.has('signature')) {
      signed.push(pathname);
      assert.equal(req.headers().authorization, undefined);
      return route.fulfill({ contentType: 'audio/wav', body: silence(1) });
    }
    if (pathname === '/v1/jobs') return send({ data: [] });
    if (pathname === endpoint) {
      const fields = Object.fromEntries(await new Response(req.postDataBuffer(), { headers: req.headers() }).formData());
      requests.push(fields);
      if (fields.response_format === 'json') return send({ duration: 3, seconds: .8, sample_rate: 48000,
        voice: file('spoken'), background: file('noise') });
      if (fields.async) return send({ object: 'job', id, status: 'completed', model: fields.model,
        endpoint, result: file(fields.output, 'application/octet-stream') }, 202);
      return route.fulfill({ contentType: 'audio/wav', body: silence(3) });
    }
    errors.push(pathname);
    return send({});
  });
  const select = name => page.getByRole('combobox', { name, exact: true });
  const label = name => page.getByLabel(name, { exact: true });
  const button = name => page.getByRole('button', { name, exact: true });
  const link = name => page.getByRole('link', { name, exact: true });
  const go = button('Isolate voice');
  const options = select('Processing options');
  await page.goto(base + '?mode=isolate');
  await select('Voice isolation model').selectOption('room');
  await label('Audio file').setInputFiles(input);
  assert.equal(await options.locator('option[value=streaming]').count(), 0);
  await options.selectOption('offline');
  await select('Output sample rate').selectOption('custom');
  await label('Custom rate (Hz)').fill('384001');
  assert.ok(await go.isDisabled());
  await label('Custom rate (Hz)').fill('48000');
  await label('Window (s)').fill('6');
  await label('Overlap (s)').fill('1.5');
  await label('Passes').fill('17');
  assert.ok(await go.isDisabled());
  await label('Passes').fill('2');
  await go.click();
  await link('Download background WAV').waitFor();
  const { file: uploaded, ...settings } = requests[0];
  assert.equal(uploaded.size, input.buffer.length);
  assert.deepEqual(settings, { model: 'room', response_format: 'json', output_sample_rate: '48000',
    file_mode: 'reference', chunk_seconds: '6', overlap_seconds: '1.5', offline_passes: '2' });
  assert.equal(signed.length, 0);
  await select('Voice isolation model').selectOption('live');
  assert.equal(await options.locator('option[value=offline]').count(), 0);
  await options.selectOption('streaming');
  assert.equal(await label('Cache (frames)').getAttribute('placeholder'), '800');
  assert.equal(await select('Look-ahead').locator('option[value="2"]').count(), 0);
  await select('Look-ahead').selectOption('0');
  await label('Window (frames)').fill('120');
  assert.ok(await go.isDisabled());
  await label('Crossfade (frames)').fill('100');
  await label('Block (frames)').fill('1025');
  assert.ok(await go.isDisabled());
  await label('Block (frames)').fill('32');
  await select('Output tracks').selectOption('voice');
  await select('Output sample rate').selectOption('16000');
  await go.click();
  await link('Download voice WAV').waitFor();
  assert.match(await link('Download voice WAV').getAttribute('href'), /^blob:/);
  assert.equal(await link('Download background WAV').count(), 0);
  const { file: _, ...second } = requests[1];
  assert.deepEqual(second, { model: 'live', output: 'voice', response_format: 'wav16', output_sample_rate: '16000',
    lookahead_frames: '0', window_frames: '120', crossfade_frames: '100', block_frames: '32' });
  await label('Window (frames)').fill('0');
  await select('Output tracks').selectOption('background');
  await select('Audio format').selectOption('pcm');
  assert.equal(await link('Download voice WAV').count(), 1);
  await label('Run in background').check();
  await go.click();
  const result = link('Download background float32');
  await result.waitFor();
  assert.equal(await result.getAttribute('download'), 'clip-background.f32');
  assert.equal(requests[2].output, 'background');
  assert.equal(requests[2].response_format, 'pcm');
  assert.equal(requests[2].crossfade_frames, undefined);
  assert.equal(await page.locator('audio').count(), 1);
  await page.setViewportSize({ width: 320, height: 860 });
  await button('Model and settings live').click();
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await button('Open media jobs').click();
  await link('Download isolated.f32').waitFor();
  assert.equal(signed.length, 0);
  assert.deepEqual(errors, []);
}

async function main() {
  const { preview } = await import('vite');
  const vite = await preview({ root: path.resolve(__dirname, '..'), mode: 'native', base: '/', preview: { host: '127.0.0.1', port: 0 } });
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    await smoke(await browser.newPage(), vite.resolvedUrls.local[0]);
    console.log('Isolation checkpoint settings, binary tracks, shared links and raw float downloads passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
