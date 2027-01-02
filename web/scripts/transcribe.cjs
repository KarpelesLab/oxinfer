// Optional native UI smoke. Run with Playwright on NODE_PATH, like decisions.cjs.
// Use public aliases with no source field, as seen by a user key.
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');
const { silence } = require('./fixtures/audio.cjs');

async function smoke(page, url) {
  page.setDefaultTimeout(6000);
  const models = Object.entries({
    bilingual: ['audio-input', 'speech-to-text', 'translation'],
    dictation: ['audio-input', 'embeddings', 'speech-to-text'],
    tone: ['audio-input', 'embeddings', 'emotion-recognition'],
    legacy: undefined,
  }).map(([id, capabilities]) => ({ id, capabilities, kind: 'transcription', state: 'ready', loaded: true }));
  models.push({ id: 'multi', kind: 'speech', capabilities: ['speech-to-text', 'text-to-speech', 'translation'], state: 'ready', loaded: true });
  for (const [id, transcription] of Object.entries({
    studio: { family: 'whisper', word_timestamps: true },
    interview: { family: 'cohere-transcribe', modes: ['verbatim', 'clean'], word_timestamps: false },
    meeting: { family: 'gigaam', modes: ['e2e', 'raw'], future_context_ms: [160, 320, 640] },
    notes: { family: 'nemotron-transcribe', word_timestamps: false },
  })) models.push({ id, transcription, capabilities: ['audio-input', 'speech-to-text'], kind: 'transcription', loaded: true });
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
    if (fields.get('stream')) {
      const items = [{ type: 'transcript.text.delta', delta: 'Part' }];
      if (fields.get('model') === 'meeting') items.push({ type: 'transcript.text.done', text: 'Final transcript.' });
      return route.fulfill({ contentType: 'text/event-stream', body: items.map(v => 'data: ' + JSON.stringify(v) + '\n\n').join('') });
    }
    if (fields.get('model') === 'legacy') await pending;
    const json = fields.get('model') === 'tone' ? prediction : { text: 'Hello' };
    if (fields.get('model') === 'dictation') {
      json.segments = Array.from({ length: 250 }, (_, i) => ({ start: i, end: i + 1, text: i ? 'Segment #' + i : 'Hello' }));
      json.words = Array.from({ length: 20000 }, (_, i) => ({ start: i / 10, end: (i + 1) / 10, word: 'word' + i }));
    }
    await route.fulfill({ json: fields.getAll('file').length > 1 ? fields.getAll('file').map(() => json) : json });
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
  await page.getByText('Decoding options', { exact: true }).click();
  await page.getByLabel('Beam patience').fill('1.5');
  await page.getByLabel('Best of').fill('4');
  await page.getByLabel('Length penalty').fill('0');
  await page.getByLabel('Prompt').fill('example');
  await task.selectOption('translate');
  await button('Translate').click();
  await page.getByText('Hello', { exact: true }).waitFor();
  assert.equal(requests[0].path, '/v1/audio/translations');
  assert.equal(requests[0].fields.has('language'), false);
  assert.equal(requests[0].fields.get('prompt'), 'example');
  assert.equal(requests[0].fields.get('patience'), '1.5');
  assert.equal(requests[0].fields.get('best_of'), '4');
  assert.equal(requests[0].fields.get('length_penalty'), '0');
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
  assert.equal(await page.locator('.timings li').count(), 40);
  await button('Next').click();
  await page.getByText('Segment #40', { exact: true }).waitFor();
  await page.getByLabel('Find in transcript').fill('#249');
  assert.equal(await page.locator('.timings li').count(), 1);
  await page.locator('audio').evaluate(el => {
    Object.defineProperty(el, 'currentTime', { value: 0, writable: true });
    el.play = async () => el.dispatchEvent(new Event('timeupdate'));
  });
  await button('04:09.000').click();
  await page.locator('.timings li[aria-current="time"]').waitFor();
  assert.equal(await page.locator('audio').evaluate(el => el.currentTime), 249);
  await page.getByLabel('Find in transcript').clear();
  await page.getByLabel('Show words').check();
  assert.equal(await page.locator('.words button').count(), 150);
  await button('word5').click();
  assert.equal(await page.locator('audio').evaluate(el => el.currentTime), 0.5);
  const [subs] = await Promise.all([page.waitForEvent('download'), button('Save WebVTT').click()]);
  assert.equal(subs.suggestedFilename(), 'clip.vtt');
  assert.match(readFileSync(await subs.path(), 'utf8'), /04:09\.000 --> 00:04:10\.000\nSegment #249/);
  assert.equal(requests.length, 3);
  await picker.selectOption('multi');
  await task.selectOption('translate');
  await page.getByLabel('Target language').fill('Japanese');
  await page.getByLabel('Instructions').fill('Keep names unchanged.');
  assert.equal(await page.getByLabel('Beam size').count(), 0);
  assert.equal(await page.getByLabel('Word timings').count(), 0);
  await page.getByText('Decoding options', { exact: true }).click();
  await page.getByLabel('Maximum output tokens').fill('16384');
  assert.ok(await button('Translate').isDisabled());
  await page.getByLabel('Maximum output tokens').fill('800');
  await page.getByLabel('Top P').fill('0.95');
  await page.getByLabel('Top K').fill('4');
  await page.getByLabel('Sampling seed').fill('18446744073709551615');
  await button('Translate').click();
  await page.getByText('Hello', { exact: true }).waitFor();
  assert.equal(requests[3].path, '/v1/audio/translations');
  assert.equal(requests[3].fields.get('target_language'), 'Japanese');
  assert.equal(requests[3].fields.get('prompt'), 'Keep names unchanged.');
  assert.equal(requests[3].fields.get('max_tokens'), '800');
  assert.equal(requests[3].fields.get('top_p'), '0.95');
  assert.equal(requests[3].fields.get('top_k'), '4');
  assert.equal(requests[3].fields.get('seed'), '18446744073709551615');
  assert.equal(requests[3].fields.has('timestamp_granularities[]'), false);
  assert.equal(requests[3].fields.has('beam_size'), false);
  await picker.selectOption('legacy');
  await task.selectOption('translate');
  await Promise.all([page.waitForRequest('**/v1/audio/translations'), button('Translate').click()]);
  await button('Cancel').click();
  release();
  await button('Translate').waitFor();
  assert.equal(await page.locator('#stt-out-h').count(), 0);
  await picker.selectOption('interview');
  assert.equal(await page.getByLabel('Word timings').count(), 0);
  assert.equal(await page.getByLabel('Beam size').count(), 0);
  assert.equal(await page.getByLabel('Prompt').count(), 0);
  await page.getByLabel('Transcript mode').selectOption('clean');
  await button('Transcribe').click();
  await page.getByText('Hello', { exact: true }).waitFor();
  assert.equal(requests.at(-1).fields.get('transcript_mode'), 'clean');
  assert.equal(requests.at(-1).fields.has('prompt'), false);
  assert.equal(requests.at(-1).fields.has('beam_size'), false);
  assert.deepEqual(requests.at(-1).fields.getAll('timestamp_granularities[]'), ['segment']);
  await picker.selectOption('meeting');
  await page.getByLabel('Transcript mode').selectOption('raw');
  await page.getByLabel('Output').selectOption('stream');
  await page.getByLabel('Lookahead').selectOption('320');
  await button('Transcribe').click();
  await page.getByText('Final transcript.').waitFor();
  assert.equal(requests.at(-1).fields.get('transcript_mode'), 'raw');
  assert.equal(requests.at(-1).fields.get('future_context_ms'), '320');
  assert.equal(requests.at(-1).fields.get('response_format'), 'text');
  assert.equal(requests.at(-1).fields.get('stream'), 'true');
  await picker.selectOption('notes');
  assert.equal(await page.getByLabel('Lookahead').count(), 0);
  assert.equal(await page.getByLabel('Transcript mode').count(), 0);
  assert.equal(await page.getByLabel('Word timings').count(), 0);
  await button('Transcribe').click();
  await page.getByText('The stream ended before the transcript was complete.').waitFor();
  assert.equal(requests.at(-1).fields.has('future_context_ms'), false);
  assert.equal(requests.at(-1).fields.has('language'), false);
  assert.equal(requests.at(-1).fields.has('transcript_mode'), false);
  assert.equal(await page.locator('#stt-out-h').count(), 0);
  await picker.selectOption('bilingual');
  await page.getByLabel('Output').selectOption('verbose_json');
  await page.locator('input[type=file]').setInputFiles({ name: 'range.wav', mimeType: 'audio/wav', buffer: silence(3) });
  await page.getByLabel('Use part of the WAV').check();
  await page.getByLabel('Start (s)').fill('1.25');
  await page.getByLabel('End (s)').fill('4');
  assert.ok(await button('Transcribe').isDisabled());
  await page.getByLabel('End (s)').fill('2.25');
  await button('Transcribe').click();
  await page.getByText('Hello', { exact: true }).waitFor();
  const sent = requests.at(-1).fields.get('file');
  assert.equal(sent.name, 'range-1.250-2.250.wav');
  assert.deepEqual(Buffer.from(await sent.arrayBuffer()), silence(1));
  await page.getByLabel('Use part of the WAV').uncheck();
  assert.equal(await page.locator('#stt-out-h').count(), 0);
  await button('Remove recording').click();
  assert.ok(await button('Transcribe').isDisabled());
  await picker.selectOption('studio');
  await page.locator('input[type=file]').setInputFiles(['one', 'two'].map(name => ({ name: name + '.wav', mimeType: 'audio/wav', buffer: silence(.5) })));
  if (!(await page.getByLabel('Sampling seed').isVisible())) await page.getByText('Decoding options', { exact: true }).click();
  await page.getByLabel('Temperature', { exact: true }).fill('0.7');
  await page.getByLabel('Sampling seed').fill('18446744073709551616');
  assert.ok(await button('Transcribe').isDisabled());
  await page.getByLabel('Sampling seed').fill('9007199254740993');
  await page.getByLabel('Decode at once').fill('2');
  await page.getByLabel('Use previous text as context').check();
  await page.getByLabel('Tokens per window').fill('140');
  await page.getByLabel('Force the transcript to start with').fill('Be careful');
  await button('Use Whisper fallback').click();
  await page.getByLabel('Log probability').fill('');
  assert.ok(await button('Transcribe').isDisabled());
  await page.getByLabel('Log probability').fill('-1.2');
  await page.getByLabel('Beam size').fill('3');
  await page.getByLabel('Suppress initial blank or end').uncheck();
  await page.getByLabel('Excluded tokens').selectOption('custom');
  await page.getByLabel('Excluded token IDs').fill('1, x');
  assert.ok(await button('Transcribe').isDisabled());
  await page.getByLabel('Excluded token IDs').fill('1, 2, 3');
  await page.getByLabel('Skip timings for a smaller batch result').check();
  await page.setViewportSize({ width: 320, height: 780 });
  await page.locator('aside.side .disclosure').click();
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await page.setViewportSize({ width: 1280, height: 900 });
  await button('Transcribe').click();
  await button('Download batch (JSON)').waitFor();
  const { file: ignored, ...fields } = Object.fromEntries(requests.at(-1).fields);
  assert.deepEqual(fields, { model: 'studio', response_format: 'json', prompt: 'Keep names unchanged.', language: 'fr',
    temperatures: '0,0.2,0.4,0.6,0.8,1', compression_ratio_threshold: '2.4', no_speech_threshold: '0.6',
    logprob_threshold: '-1.2', condition_on_prev_tokens: 'true', suppress_blank: 'false',
    prefix: 'Be careful', max_new_tokens: '140', batch_size: '2', seed: '9007199254740993', beam_size: '3',
    suppress_tokens: '1,2,3' });
  await button('Clear retries and thresholds').click();
  assert.equal(await page.getByLabel('Beam size').count(), 0);
  await button('Reset decoding options').click();
  assert.equal(await page.getByLabel('Sampling seed').inputValue(), '');
  await page.getByLabel('Excluded tokens').selectOption('none');
  await button('Transcribe').click();
  await button('Download batch (JSON)').waitFor();
  assert.equal(requests.at(-1).fields.get('suppress_tokens'), '[]');
  assert.equal(requests.at(-1).fields.get('temperatures'), null);
  await picker.selectOption('interview');
  await page.getByLabel('Sampling seed').fill('12345');
  await button('Transcribe').click();
  await button('Download batch (JSON)').waitFor();
  assert.equal(requests.at(-1).fields.get('seed'), '12345');
  assert.equal(requests.at(-1).fields.get('suppress_tokens'), null);
  assert.equal(requests.at(-1).fields.get('max_tokens'), null);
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
