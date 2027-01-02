// Identify languages and ask about recordings through public model aliases.
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs/promises');
const { chromium } = require('playwright');
const { silence } = require('./fixtures/audio.cjs');

async function smoke(page, base) {
  page.setDefaultTimeout(6000);
  const model = (id, transcription, capabilities = []) => ({ id, transcription, capabilities: ['audio-input', 'speech-to-text', ...capabilities],
    kind: 'transcription', loaded: true });
  const models = [
    model('multi', { family: 'whisper', language_detection: true }),
    model('english', { family: 'whisper', language_detection: false }),
    model('meetings', { family: 'nemotron-transcribe' }, ['audio-question-answering', 'translation']),
    model('clean', { family: 'cohere-transcribe' }),
  ];
  const inputs = ['one.wav', 'two.wav'].map(name => ({ name, mimeType: 'audio/wav', buffer: silence(.5) }));
  const errors = [], requests = [];
  let previews = 0;
  page.on('pageerror', e => errors.push(e.message));
  const scores = (a, b) => ({
    language: a, probability: .85, seconds: .12,
    languages: [{ language: a, probability: .85 }, { language: b, probability: .11 }],
  });
  const answer = { text: '<think>Listen</think>\nAn answer with <em>markup</em>.', seconds: 1.5, duration: 3.2, finish_reason: 'length',
    usage: { prompt_tokens: 42, audio_tokens: 30, completion_tokens: 8, total_tokens: 50 },
    timings: { features: .04, encode: .11, prefill: .17, decode: 1.12 } };
  await page.route(/\/(api|v1)\//, async route => {
    const req = route.request();
    const { pathname, searchParams } = new URL(req.url());
    const send = (json, status = 200) => route.fulfill({ json, status });
    if (pathname === '/api/web/info') return send({ oxinfer: true, features: { files: true } });
    if (pathname === '/api/web/status') return send({ models, role: 'user', downloads: [] });
    if (pathname === '/v1/jobs') return send({ data: [] });
    if (searchParams.has('signature')) {
      assert.equal(req.headers().authorization, undefined);
      previews++;
      return send(answer);
    }
    if (pathname.startsWith('/v1/audio/')) {
      const body = await new Response(req.postDataBuffer(), { headers: req.headers() }).formData();
      const fields = Object.fromEntries(body);
      const files = body.getAll('file');
      delete fields.file;
      requests.push({ pathname, fields, files });
      const row = i => pathname === '/v1/audio/languages' ? (i ? scores('ja', 'en') : scores('en', 'fr')) :
        pathname === '/v1/audio/answers' ? answer : { text: 'Transcript ' + (i + 1) };
      const result = files.length === 1 ? row(0) : files.map((_, i) => row(i));
      if (!fields.async) return send(result);
      const descriptor = { file_id: 'file-detail', bytes: 200000, status: 'ready', content_type: 'application/json',
        download_url: '/v1/files/file-detail/content?signature=once', response_format: 'json' };
      return send({ object: 'job', id: 'job_' + String(requests.length).padStart(32, '0'),
        model: fields.model, endpoint: pathname, status: 'completed', result: pathname === '/v1/audio/answers' ? descriptor : result }, 202);
    }
    errors.push(pathname);
    return send({});
  });
  const select = name => page.getByRole('combobox', { name, exact: true });
  const label = name => page.getByLabel(name, { exact: true });
  const button = name => page.getByRole('button', { name, exact: true });
  const link = name => page.getByRole('link', { name, exact: true });
  const text = name => page.getByText(name, { exact: true });
  const picker = select('Speech or emotion model');
  const file = page.locator('input[type=file]');
  const latest = () => requests.at(-1);
  async function download(name) {
    const [dl] = await Promise.all([page.waitForEvent('download'), button(name).click()]);
    return JSON.parse(await fs.readFile(await dl.path()));
  }
  await page.goto(base + '?mode=transcribe');
  await picker.selectOption('english');
  assert.equal(await button('Identify language…').count(), 0);
  await picker.selectOption('multi');
  await file.setInputFiles(inputs);
  await button('Identify language…').click();
  assert.equal(await label('Word timings').count(), 0);
  await label('Languages to show').fill('101');
  assert.ok(await button('Identify language').isDisabled());
  await label('Languages to show').fill('2');
  await button('Identify language').click();
  await text('Most likely · English (en)').waitFor();
  assert.equal(latest().pathname, '/v1/audio/languages');
  assert.deepEqual(latest().fields, { model: 'multi', top_k: '2' });
  assert.equal(latest().files.length, 2);
  await select('Recording in batch').selectOption('1');
  await text('Most likely · Japanese (ja)').waitFor();
  assert.deepEqual(await download('Save language scores (JSON)'), scores('ja', 'en'));
  assert.deepEqual(await download('Download batch (JSON)'), [scores('en', 'fr'), scores('ja', 'en')]);
  await button('Use ja').click();
  assert.equal(await label('Language').inputValue(), 'ja');
  assert.equal(requests.length, 1);
  await button('Transcribe').click();
  await text('Transcript 2').waitFor();
  assert.equal(latest().fields.language, 'ja');
  await button('Use automatic language detection').click();
  assert.equal(await label('Language').inputValue(), '');
  await select('Task').selectOption('languages');
  await label('Run in background').check();
  await button('Identify language').click();
  await text('Most likely · Japanese (ja)').waitFor();
  assert.equal(latest().fields.async, 'true');
  await button('Open media jobs').click();
  await text('Most likely · English (en)').waitFor();
  assert.equal(await button('Use en').count(), 0);
  await select('Recording in batch').selectOption('1');
  await text('Most likely · Japanese (ja)').waitFor();
  await link('Audio').click();
  await link('Transcribe').click();
  await label('Run in background').uncheck();
  await picker.selectOption('meetings');
  await button('Ask about the recording…').click();
  await file.setInputFiles(inputs[0]);
  const ask = button('Ask question');
  assert.ok(await ask.isDisabled());
  await label('Question').fill('  Summarize this. ');
  await text('System prompt and prefill').click();
  await label('System prompt').fill('Be concise.');
  await label('Enable reasoning').check();
  await label('Prefill chunk (tokens)').fill('1025');
  assert.ok(await ask.isDisabled());
  await label('Prefill chunk (tokens)').fill('128');
  await text('Decoding options').click();
  await label('Maximum new tokens').fill('4097');
  assert.ok(await ask.isDisabled());
  await label('Maximum new tokens').fill('2000');
  await label('Temperature').fill('.4');
  await label('Sampling seed').fill('18446744073709551615');
  await ask.click();
  await text('Answer').waitFor();
  assert.equal(latest().pathname, '/v1/audio/answers');
  assert.deepEqual(latest().fields, { model: 'meetings', prompt: 'Summarize this.', think: 'true', system: 'Be concise.',
    prefill_chunk: '128', temperature: '0.4', max_new_tokens: '2000', seed: '18446744073709551615' });
  assert.equal(await page.locator('pre.out').textContent(), answer.text);
  assert.equal(await page.locator('pre.out em').count(), 0);
  await text('Tokens and processing time').click();
  await text('1.120 s').waitFor();
  assert.deepEqual(await download('Save answer and usage (JSON)'), answer);
  await page.setViewportSize({ width: 320, height: 780 });
  await page.locator('aside.side .disclosure').click();
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await page.setViewportSize({ width: 1280, height: 900 });
  await label('Run in background').check();
  await ask.click();
  await button('Open result here').waitFor();
  assert.equal(previews, 0);
  await button('Open media jobs').click();
  await button('Open result here').click();
  await text('Answer').waitFor();
  assert.equal(previews, 1);
  await link('Audio').click();
  await link('Transcribe').click();
  await label('Run in background').uncheck();
  await picker.selectOption('clean');
  await label('Maximum new tokens').fill('3200');
  await select('Excluded tokens').selectOption('custom');
  await label('Excluded token IDs').fill('2, 4');
  await button('Transcribe').click();
  await text('Transcript 1').waitFor();
  assert.equal(latest().fields.suppress_tokens, '2,4');
  assert.equal(latest().fields.max_new_tokens, '3200');
  for (const hidden of ['system', 'prompt', 'seed', 'think', 'prefill_chunk', 'top_k']) assert.equal(latest().fields[hidden], undefined);
  assert.deepEqual(errors, []);
}

async function main() {
  const { preview } = await import('vite');
  const vite = await preview({ root: path.resolve(__dirname, '..'), mode: 'native', base: '/', preview: { host: '127.0.0.1', port: 0 } });
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    await smoke(await browser.newPage(), vite.resolvedUrls.local[0]);
    console.log('Language detection, recording questions, token usage, saved jobs and batch handoff passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
