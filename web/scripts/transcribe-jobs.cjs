// Run against the embedded bundle and a private, in-memory job history.
const assert = require('node:assert/strict');
const { readFile } = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require('playwright');

async function smoke(page, base) {
  page.setDefaultTimeout(7000);
  const errors = [], requests = [], queries = [], downloads = [];
  const models = [
    { id: 'captions', kind: 'transcription', capabilities: ['audio-input', 'speech-to-text', 'translation'] },
    { id: 'tone', kind: 'transcription', capabilities: ['audio-input', 'embeddings', 'emotion-recognition'] },
    { id: 'ocr', kind: 'ocr' }, { id: 'language', kind: 'chat', capabilities: ['text'] },
  ].map(model => ({ ...model, loaded: true }));
  const transcribe = '/v1/audio/transcriptions', translate = '/v1/audio/translations', ocr = '/v1/ocr';
  const hook = 'https://example.org/ready?secret=once';
  const batch = ['first', 'second'].map((text, i) => ({
    text, language: 'ja', duration: i + 1, segments: [{ text, start: i, end: i + 1 }], words: [{ word: text, start: i, end: i + 1 }],
  }));
  const document = { width: 128, height: 32, seconds: .5, text: 'Heading',
    lines: [{ text: 'Heading', script: 'latin', box: [1, 2, 3, 4], confidence: .99 }] };
  const subtitle = { text: '1\n00:00:00,000 --> 00:00:01,000\nHi\n', response_format: 'srt' };
  const markdown = { text: '# Notes\n<img src="not-a-url">', response_format: 'markdown' };
  const file = { file_id: 'file-test', content_type: 'application/json', bytes: 600000, status: 'ready',
    download_url: '/v1/files/file-test/content?signature=once' };
  const id = n => 'job_' + n.toString(16).padStart(32, '0');
  const rows = new Map();
  function job(n, endpoint, result, model) {
    rows.set(id(n), { object: 'job', id: id(n), status: 'completed', model, endpoint, result });
  }
  job(5, ocr, markdown, 'ocr');
  job(6, transcribe, file, 'captions');
  job(7, ocr, { ...file, bytes: 9 * 1024 * 1024 }, 'ocr');
  job(8, ocr, { ...file, status: 'unavailable' }, 'ocr');
  page.on('pageerror', e => errors.push(e.message));
  await page.route(/\/(api|v1)\//, async route => {
    const req = route.request();
    const { pathname, searchParams } = new URL(req.url());
    const send = (json, status = 200) => route.fulfill({ json, status });
    if (pathname === '/api/web/info') return send({ oxinfer: true, features: { files: true } });
    if (searchParams.has('signature')) {
      assert(!req.headers().authorization);
      downloads.push(pathname);
      return send(batch);
    }
    assert.equal(req.headers().authorization, 'Bearer client');
    if (pathname === '/api/web/status') return send({ role: 'user', models, response_storage: true, downloads: [], job_callbacks: { enabled: true } });
    if (pathname === '/v1/jobs') {
      queries.push(Object.fromEntries(searchParams));
      const data = [...rows.values()].filter(row => !searchParams.has('endpoint') || row.endpoint === searchParams.get('endpoint'))
        .map(({ result, ...summary }) => summary);
      return send({ object: 'list', data, has_more: false });
    }
    if (pathname.startsWith('/v1/jobs/')) return send(rows.get(pathname.split('/').pop()));
    if ([transcribe, translate, ocr].includes(pathname)) {
      const form = await new Response(req.postDataBuffer(), { headers: req.headers() }).formData();
      const model = form.get('model');
      const result = pathname === ocr ? document : pathname === translate ? subtitle :
        model === 'tone' ? [{ text: 'calm', emotions: { calm: .8, sad: .2 } }, { text: 'sad', emotions: { calm: .1, sad: .9 } }] : batch;
      requests.push(form);
      if (!form.has('async')) return send(result);
      const n = requests.length;
      job(n, pathname, result, model);
      const row = rows.get(id(n));
      if (form.has('callback_url')) {
        row.callback_status = 'delivered';
        return send({ ...row, status: 'queued', callback_status: 'pending', result: undefined }, 202);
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
  const batchPicker = label('Recording in batch');
  const upload = label('Choose a file…');
  const picker = page.getByRole('combobox', { name: 'Speech or emotion model' });
  const task = page.getByRole('combobox', { name: 'Task' });
  const output = page.getByRole('combobox', { name: 'Output' });
  const audio = name => ({ name, mimeType: 'audio/wav', buffer: Buffer.alloc(128) });
  async function download(name, filename) {
    const [dl] = await Promise.all([page.waitForEvent('download'), button(name).click()]);
    assert.equal(dl.suggestedFilename(), filename);
    return readFile(await dl.path(), 'utf8');
  }
  async function open(n) {
    await label('Media job ID').fill(id(n));
    await button('Open by ID').click();
    await text(id(n)).waitFor();
  }
  await page.goto(base + '?mode=transcribe#key=client');
  await picker.selectOption('captions');
  await upload.setInputFiles(audio('one.wav'));
  await task.selectOption('translate');
  await output.selectOption('stream');
  assert(await background.isDisabled());
  await output.selectOption('srt');
  await background.check();
  await output.locator('option[value="stream"]:disabled').waitFor({ state: 'attached' });
  await label('Notify a service when this job ends').check();
  await label('Callback URL (optional)').fill(hook);
  await button('Translate').click();
  await text('Notification delivered').waitFor();
  assert.equal(requests[0].get('callback_url'), hook);
  assert.equal(requests[0].get('response_format'), 'srt');
  assert.equal(requests[0].get('file_mode'), 'reference');
  assert.equal(await download('Download', 'one.srt'), subtitle.text);
  await task.selectOption('transcribe');
  assert.equal(await text(id(1)).count(), 0);
  await upload.setInputFiles([audio('first.wav'), audio('second.wav')]);
  await label('Word timings').check();
  await button('Transcribe').click();
  await button('00:00.000').waitFor();
  const request = requests[1];
  assert.equal(request.get('async'), 'true');
  assert.equal(request.has('callback_url'), false);
  assert.equal(request.get('response_format'), 'verbose_json');
  assert.deepEqual(request.getAll('file').map(f => f.name), ['first.wav', 'second.wav']);
  assert.deepEqual(request.getAll('timestamp_granularities[]'), ['segment', 'word']);
  await batchPicker.selectOption('1');
  await button('00:01.000').waitFor();
  assert.equal(await download('Download', 'second.txt'), 'second');
  assert.deepEqual(JSON.parse(await download('Download batch (JSON)', 'transcripts.json')), batch);
  await picker.selectOption('tone');
  await button('Classify emotion').click();
  await text('Top prediction · sad').waitFor();
  await button('Open media jobs').click();
  await text('Top prediction · calm').waitFor();
  await batchPicker.selectOption('1');
  await text('Top prediction · sad').waitFor();
  await link('OCR').click();
  await label('Image file').setInputFiles({ name: 'page.png', mimeType: 'image/png', buffer: Buffer.alloc(32) });
  await label('Page DPI').fill('300');
  await text('Text detection').click();
  await label('Threshold').fill('0.3');
  await background.check();
  await button('Read text').click();
  await label('Show line boxes').waitFor();
  assert.equal(requests[3].get('det_thresh'), '0.3');
  assert.equal(requests[3].get('dpi'), '300');
  assert.equal(requests[3].get('structure'), 'true');
  assert.equal(await page.locator('polygon').count(), 1);
  await button('Open media jobs').click();
  await button('Save JSON with boxes').waitFor();
  assert.equal(await label('Show line boxes').count(), 0);
  await page.getByRole('combobox', { name: 'Inspect line' }).selectOption('0');
  await page.getByText(/Box 1, 2, 3, 4/).waitFor();
  assert.deepEqual(JSON.parse(await download('Save JSON with boxes', 'page.json')), document);
  await page.reload();
  await text('Find recent jobs on this server').click();
  await label('Task').selectOption(transcribe);
  await recent.selectOption(id(2));
  assert.equal(queries.at(-1).endpoint, transcribe);
  await batchPicker.selectOption('1');
  await page.locator('time.time').waitFor();
  assert.equal(await button('00:01.000').count(), 0);
  await page.getByLabel('Show words').check();
  await text('second').waitFor();
  assert.match(await download('Save SRT', 'transcript-2.srt'), /second/);
  await open(1);
  assert.equal(await download('Download', 'transcript.srt'), subtitle.text);
  await open(5);
  assert.equal(await label('Recognized text').inputValue(), markdown.text);
  assert.equal(await page.locator('main img').count(), 0);
  assert.equal(await download('Save Markdown', 'page.md'), markdown.text);
  await open(6);
  await link('Download transcript.json').waitFor();
  assert.deepEqual(downloads, []);
  await button('Open result here').click();
  await batchPicker.selectOption('1');
  await text('second').waitFor();
  assert.deepEqual(downloads, ['/v1/files/file-test/content']);
  await page.setViewportSize({ width: 320, height: 860 });
  assert(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth + 1));
  await button('Close preview').click();
  await open(7);
  await link('Download document.json').waitFor();
  assert.equal(await button('Open result here').count(), 0);
  await open(8);
  await text('This result file expired or was removed.').waitFor();
  assert.equal(downloads.length, 1);
  const state = await page.evaluate(() => JSON.stringify([localStorage, sessionStorage, location.href, history.state]));
  assert.doesNotMatch(state, /signature=|secret=|job_|first\.wav|transcripts\.json/);
  await open(5);
  await button('Draft background reply').click();
  assert.equal(await label('Prompt').inputValue(), markdown.text);
  await link('Media jobs').click();
  await open(1);
  await button('Draft background reply').click();
  await button('Append text').click();
  assert.equal(await label('Prompt').inputValue(), markdown.text + '\n\n' + subtitle.text);
  assert.deepEqual(errors, []);
}
async function main() {
  const { preview } = await import('vite');
  const vite = await preview({ root: path.resolve(__dirname, '..'), mode: 'native', base: '/', preview: { host: '127.0.0.1', port: 0 } });
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    await smoke(await browser.newPage(), vite.resolvedUrls.local[0]);
    console.log('Transcription batches, translation, emotion and OCR job recovery and large file previews passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
