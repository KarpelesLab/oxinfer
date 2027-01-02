// Optional native UI smoke. Run with Playwright on NODE_PATH, like decisions.cjs.
// Use public aliases with no source field, as seen by a user key.
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

async function smoke(page, url) {
  page.setDefaultTimeout(6000);
  const models = Object.entries({
    bilingual: ['audio-input', 'speech-to-text', 'translation'],
    dictation: ['audio-input', 'embeddings', 'speech-to-text'],
    tone: ['audio-input', 'embeddings', 'emotion-recognition'],
    legacy: undefined,
  }).map(([id, capabilities]) => ({ id, capabilities, kind: 'transcription', state: 'ready', loaded: true }));
  models.push({ id: 'multi', kind: 'speech', capabilities: ['speech-to-text', 'text-to-speech', 'translation'], state: 'ready', loaded: true });
  const errors = [];
  const requests = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.route('**/api/web/info', (r) => r.fulfill({ json: { oxinfer: true } }));
  await page.route('**/api/web/status', (r) => r.fulfill({ json: { models, role: 'user', admin: false, downloads: [] } }));
  let release;
  const pending = new Promise((resolve) => { release = resolve; });
  const prediction = { task: 'classify', text: 'neutral', duration: 2, emotions: { positive: 0.25, neutral: 0.75 } };
  await page.route('**/v1/audio/**', async (route) => {
    const req = route.request();
    const fields = await new Response(req.postDataBuffer(), { headers: req.headers() }).formData();
    requests.push({ path: new URL(req.url()).pathname, fields });
    if (fields.get('model') === 'legacy') await pending;
    const json = fields.get('model') === 'tone' ? prediction : { text: 'Hello' };
    await route.fulfill({ json });
  });
  const button = (name) => page.getByRole('button', { name, exact: true });
  const picker = page.getByRole('combobox', { name: 'Speech or emotion model' });
  const task = page.getByRole('combobox', { name: 'Task' });
  await page.goto(url + '?mode=transcribe');
  await picker.selectOption('bilingual');
  await page.locator('input[type=file]').setInputFiles({ name: 'clip.wav', mimeType: 'audio/wav', buffer: Buffer.from('sample') });
  await page.getByLabel('Language').fill('fr');
  await page.getByLabel('Word timings').check();
  await page.getByLabel('Beam size').fill('3');
  await page.getByLabel('Prompt').fill('example');
  await task.selectOption('translate');
  await button('Translate').click();
  await page.getByText('Hello', { exact: true }).waitFor();
  assert.equal(requests[0].path, '/v1/audio/translations');
  assert.equal(requests[0].fields.has('language'), false);
  assert.equal(requests[0].fields.get('prompt'), 'example');
  await page.getByLabel('Output').selectOption('srt');
  await picker.selectOption('tone');
  assert.equal(await task.count(), 0);
  assert.equal(await page.getByLabel('Output').count(), 0);
  await button('Classify emotion').click();
  await page.getByText('Top prediction · neutral').waitFor();
  assert.equal(requests[1].path, '/v1/audio/transcriptions');
  assert.deepEqual([...requests[1].fields.keys()].sort(), ['file', 'model', 'response_format']);
  assert.equal(requests[1].fields.get('response_format'), 'verbose_json');
  assert.deepEqual(await page.locator('meter').evaluateAll((list) => list.map((v) => v.value)), [0.75, 0.25]);
  const [dl] = await Promise.all([page.waitForEvent('download'), button('Download scores (JSON)').click()]);
  assert.equal(dl.suggestedFilename(), 'clip.emotions.json');
  assert.deepEqual(JSON.parse(readFileSync(await dl.path())).emotions, prediction.emotions);
  await picker.selectOption('dictation');
  assert.equal(await page.locator('meter').count(), 0);
  assert.equal(await task.count(), 0);
  assert.equal(await page.getByLabel('Beam size').count(), 0);
  await page.getByLabel('Output').selectOption('verbose_json');
  await button('Transcribe').click();
  await page.getByText('Hello', { exact: true }).waitFor();
  assert.equal(requests[2].path, '/v1/audio/transcriptions');
  assert.deepEqual(requests[2].fields.getAll('timestamp_granularities[]'), ['segment', 'word']);
  assert.equal(requests[2].fields.has('prompt'), false);
  assert.equal(requests[2].fields.has('beam_size'), false);
  await picker.selectOption('multi');
  await task.selectOption('translate');
  await page.getByLabel('Target language').fill('Japanese');
  await page.getByLabel('Instructions').fill('Keep names unchanged.');
  assert.equal(await page.getByLabel('Beam size').count(), 0);
  assert.equal(await page.getByLabel('Word timings').count(), 0);
  await button('Translate').click();
  await page.getByText('Hello', { exact: true }).waitFor();
  assert.equal(requests[3].path, '/v1/audio/translations');
  assert.equal(requests[3].fields.get('target_language'), 'Japanese');
  assert.equal(requests[3].fields.get('prompt'), 'Keep names unchanged.');
  assert.equal(requests[3].fields.has('timestamp_granularities[]'), false);
  assert.equal(requests[3].fields.has('beam_size'), false);
  await picker.selectOption('legacy');
  await task.selectOption('translate');
  await Promise.all([page.waitForRequest('**/v1/audio/translations'), button('Translate').click()]);
  await button('Cancel').click();
  release();
  await button('Translate').waitFor();
  assert.equal(await page.locator('#stt-out-h').count(), 0);
  // A permission prompt can outlive the request. Its late stream
  // must be stopped without ever starting the recorder.
  await page.evaluate(() => {
    window.mic = { stops: 0, starts: 0 };
    Object.defineProperty(navigator, 'mediaDevices', { value: {
      getUserMedia: () => new Promise(resolve => {
        mic.allow = () => resolve({ getTracks: () => [{ stop: () => mic.stops++ }] });
      }),
    } });
    window.MediaRecorder = class {
      start() { mic.starts++; this.state = 'recording'; }
      stop() { this.state = 'inactive'; }
    };
  });
  await button('Record').click();
  await button('Cancel recording').click();
  await page.evaluate(() => mic.allow());
  await page.waitForFunction(() => mic.stops === 1);
  assert.equal(await page.evaluate(() => mic.starts), 0);
  await button('Record').click();
  await page.evaluate(() => mic.allow());
  await page.getByRole('button', { name: /^Stop recording/ }).waitFor();
  await page.getByRole('link', { name: 'Chat', exact: true }).click();
  await page.waitForFunction(() => mic.stops === 2);
  assert.equal(await page.evaluate(() => mic.starts), 1);
  assert.deepEqual(errors, []);
}

async function main() {
  const { createServer } = await import('vite');
  const vite = await createServer({
    root: path.resolve(__dirname, '..'), mode: 'native', base: '/', server: { host: '127.0.0.1', port: 0 },
  });
  let browser;
  try {
    await vite.listen();
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    await smoke(await browser.newPage(), vite.resolvedUrls.local[0]);
    console.log('Transcription, translation and emotion recognition checks passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}

main().catch((e) => { console.error(e); process.exitCode = 1; });
