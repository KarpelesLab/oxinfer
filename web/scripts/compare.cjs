// Local, embedded bundle. No model weights, external hosts or real keys.
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require('playwright');

const a = 'org/Model-1-GGUF:Q8_0';
const b = 'org/Model-2';
const media = ['text', 'thinking', 'image-input'];
const local = [
  { id: a, kind: 'chat', capabilities: media, loaded: true },
  { id: 'voice', kind: 'speech', capabilities: ['text', 'audio-input', 'speech-to-text', 'text-to-audio'], loaded: true },
  { id: 'pick', kind: 'chat', capabilities: ['decisions', 'choice'] },
  { id: 'studio', kind: 'image', capabilities: ['text-to-image'] },
];
const worker = { id: b, kind: 'chat', state: 'loaded', usable: true, capabilities: media, loaded: [{ name: 'worker' }], loading: [], members: [] };
const png = { name: 'sample.png', mimeType: 'image/png', buffer: Buffer.from('fixture') };

async function check(page, url) {
  const errors = [];
  const requests = [];
  const uploads = [];
  let fail = '', gate = '', release;
  let hold;
  const block = model => {
    gate = model;
    hold = new Promise(resolve => { release = () => { gate = ''; resolve(); }; });
  };
  page.setDefaultTimeout(6000);
  page.on('pageerror', e => errors.push(e.message));
  await page.route(/\/(api|v1)\//, async route => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    const send = json => route.fulfill({ json });
    if (path === '/api/web/info') return send({ oxinfer: true, features: { files: true } });
    if (path === '/api/web/status') return send({ role: 'user', cluster: 1, models: local });
    if (path === '/v1/cluster/models') return send({ members: [{ name: 'worker' }], models: [worker] });
    if (path === '/v1/files') {
      uploads.push(req.postDataJSON());
      return send({ file_id: 'file-pic', upload_url: '/v1/files/file-pic/upload?signature=temporary' });
    }
    if (path === '/v1/files/file-pic/upload') return send({ file_id: 'file-pic', status: 'ready', download_url: '/v1/files/file-pic/content?signature=temporary' });
    if (path === '/v1/chat/completions') {
      const body = req.postDataJSON();
      requests.push(body);
      if (gate === body.model) await hold;
      if (fail === body.model) return route.fulfill({ status: 503, json: { error: { message: 'Busy worker' } } });
      const rows = [
        { choices: [{ delta: { content: 'Answer from ' }, finish_reason: null }] },
        { choices: [{ delta: { content: body.model }, finish_reason: 'stop' }] },
        { choices: [], usage: { prompt_tokens: 77, prompt_tokens_details: { cached_tokens: 9 }, completion_tokens: 5 } },
      ];
      return route.fulfill({ contentType: 'text/event-stream', body: rows.map(r => 'data: ' + JSON.stringify(r) + '\n\n').join('') });
    }
    errors.push(path);
    return send({});
  });
  const button = name => page.getByRole('button', { name, exact: true });
  const label = name => page.getByLabel(name, { exact: true });
  const link = name => page.getByRole('link', { name, exact: true });
  const reply = side => page.getByRole('article', { name: 'Reply ' + side });
  const sent = model => page.waitForRequest(req => req.url().endsWith('/v1/chat/completions') && req.postDataJSON().model === model);
  const submit = button('Compare replies');

  await page.goto(url + '?mode=compare');
  await label('Model B').locator('option').filter({ hasText: b }).waitFor({ state: 'attached' });
  assert.deepEqual(await label('Model A').locator('option').evaluateAll(items => items.map(x => x.value)), [a, 'voice', b]);
  await label('Model B').selectOption(b);
  await label('Prompt').fill('What color is this?');
  await page.getByText('Shared settings', { exact: true }).click();
  await label('System prompt').fill('Be brief.');
  await label('Seed').fill('123');
  await label('Let both models think first').check();
  await label('Shared attachment').setInputFiles({ ...png, buffer: Buffer.alloc(1024 * 1024) });
  await label('Tokens per image').fill('512');
  await label('Model B').selectOption('voice');
  assert.equal(await label('Let both models think first').count(), 0);
  assert.equal(await submit.isDisabled(), true);
  await label('Model B').selectOption(a);
  assert.equal(await submit.isDisabled(), true);
  await label('Model B').selectOption(b);
  for (const width of [320, 760, 768, 1280]) {
    await page.setViewportSize({ width, height: 860 });
    assert.equal(await page.locator('main').evaluate(m => m.scrollWidth - m.clientWidth), 0);
    assert.equal(await page.evaluate(() => document.body.scrollWidth - innerWidth), 0);
  }
  block(a);
  const first = sent(a);
  await submit.click();
  await first;
  await button('Stop A').waitFor();
  assert.equal(requests.length, 1);
  await link('Chat').click();
  await page.locator('nav [title="comparing replies"]').waitFor();
  release();
  await page.locator('nav [title="comparing replies"]').waitFor({ state: 'hidden' });
  await link('Tools').click();
  await button('Save comparison JSON').waitFor();
  assert.equal(uploads.length, 1);
  assert.equal(requests.length, 2);
  assert.equal(requests[0].messages[1].content[0].file_id, 'file-pic');
  assert.equal(requests[0].messages[1].max_soft_tokens, 512);
  assert.equal(requests[0].reasoning_effort, 'medium');
  assert.equal(requests[0].seed, 123);
  assert.equal(requests[0].tools, undefined);
  assert.deepEqual(requests[1], { ...requests[0], model: b });
  assert.match(await reply('A').textContent(), /9 \/ 77 prompt tokens cached/);
  assert.match(await reply('B').textContent(), /5 generated tokens/);
  await label('Prompt').fill('Edited prompt');
  const download = page.waitForEvent('download');
  await button('Save comparison JSON').click();
  const saved = await fs.readFile(await (await download).path(), 'utf8');
  assert.doesNotMatch(saved, /signature|file-pic|Edited prompt/);
  assert.equal(JSON.parse(saved).input.prompt, 'What color is this?');
  await page.setViewportSize({ width: 320, height: 860 });
  assert.equal(await page.locator('main').evaluate(m => m.scrollWidth - m.clientWidth), 0);
  await page.setViewportSize({ width: 1280, height: 860 });

  await button('Remove sample.png').click();
  await label('Run both at once').check();
  block(a);
  fail = b;
  await submit.click();
  await reply('B').getByRole('alert').waitFor();
  await button('Stop A').click();
  await button('Save comparison JSON').waitFor();
  assert.match(await reply('B').textContent(), /Busy worker/);
  assert.match(await reply('A').textContent(), /Stopped/);
  release();
  fail = '';
  await label('Run both at once').uncheck();
  assert.equal(await label('Tokens per image').count(), 0);
  await label('Model B').selectOption('voice');
  block(a);
  const next = sent(a);
  await submit.click();
  await next;
  await button('Stop comparison').click();
  release();
  await button('Save comparison JSON').waitFor();
  assert.match(await reply('B').textContent(), /Stopped/);
  assert.equal(requests.length, 5);
  await submit.click();
  await button('Save comparison JSON').waitFor();
  assert.equal(requests.length, 7);
  assert.equal(requests[6].model, 'voice');
  assert.equal(requests[6].reasoning_effort, undefined);
  assert.equal(requests[5].reasoning_effort, 'none');
  await reply('A').getByRole('button', { name: 'Use in chat' }).click();
  assert.equal(await label('Message').inputValue(), 'Answer from ' + a);
  await button('Send').click();
  await button('Compare').click();
  await button('Replace draft').click();
  assert.equal(await label('Prompt').inputValue(), 'Answer from ' + a);
  assert.equal(requests.length, 8, 'changing views cannot submit the message');
  await label('Model B').selectOption(b);
  await label('Shared attachment').setInputFiles({ name: 'notes.txt', mimeType: 'text/plain', buffer: Buffer.from('hello') });
  await submit.click();
  await button('Save comparison JSON').waitFor();
  assert.equal(requests.length, 10);
  assert.deepEqual(requests[8].messages.at(-1).content[0], { type: 'file', file: { file_data: 'data:text/plain;base64,aGVsbG8=' } });
  assert.deepEqual(requests[9].messages.at(-1), requests[8].messages.at(-1));
  assert.deepEqual(errors, []);
}

async function main() {
  const { preview } = await import('vite');
  const server = await preview({ root: path.resolve(__dirname, '..'), mode: 'native', base: '/', preview: { host: '127.0.0.1', port: 0 } });
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    await check(await browser.newPage(), server.resolvedUrls.local[0]);
    console.log('Comparing replies, shared attachments, independent stops, transitions and export passed.');
  } finally {
    await browser?.close();
    await server.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
