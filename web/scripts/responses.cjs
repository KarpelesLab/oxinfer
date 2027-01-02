// Check the bundled response workflow against a transient job store.
const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright');

async function smoke(page, base) {
  page.setDefaultTimeout(6000);
  const local = { id: 'local', source: 'fixture', kind: 'chat', capabilities: ['text', 'thinking'], loaded: true };
  const models = [local, { ...local, id: 'special', runtime: 'fermion' }, { ...local, id: 'scores', systemone: true }];
  const remote = { ...local, id: 'remote', members: [], loaded: [], usable: true, state: 'loaded' };
  const errors = [], started = [], stored = new Map(), pages = [];
  const cursor = 'user-item#one & two+1';
  let role = 'admin', enabled = false, counted, stalled, delayed;
  const id = n => 'resp_' + n.toString(16).padStart(32, '0');
  const callback = 'https://example.org/notify?private=7';
  const exact = '{"large":18446744073709551615,"html":"<img src=unused>"}';
  const complete = (obj, status = 'completed') => ({
    ...obj, status, output: [
      { type: 'reasoning', content: [{ type: 'reasoning_text', text: 'Working.' }] },
      { type: 'message', content: [{ type: 'output_text', text: 'The answer', logprobs: [{ token: 'The', logprob: -1.5 }] }] },
    ], usage: { input_tokens: 45, input_tokens_details: { cached_tokens: 7 }, output_tokens: 2 },
  });
  page.on('pageerror', e => errors.push(e.message));
  await page.route(/\/(api|v1)\//, async route => {
    const req = route.request();
    const { pathname } = new URL(req.url());
    const send = (json, status = 200) => route.fulfill({ json, status });
    if (pathname === '/api/web/info') return send({ oxinfer: true, features: { files: true } });
    if (pathname === '/v1/files/file-report') return send({
      file_id: 'file-report', filename: 'report.md', content_type: 'text/markdown', status: 'ready', bytes: 1000,
      download_url: '/v1/files/file-report/content?signature=once',
    });
    if (pathname === '/api/web/status') return send({ role, models, response_storage: enabled, cluster: 1, downloads: [] });
    if (pathname === '/api/web/update') return send({});
    if (pathname === '/v1/cluster/models') return send({ members: [], models: [remote] });
    if (pathname === '/v1/responses/input_tokens') {
      counted = req.postDataJSON();
      return send({ object: 'response.input_tokens', input_tokens: 23 });
    }
    if (pathname === '/v1/responses') {
      const body = req.postDataJSON();
      if (body.callback_url?.endsWith('/bad')) return send({ error: { message: 'Invalid ' + body.callback_url } }, 400);
      started.push(body);
      const row = { id: id(started.length), object: 'response', status: 'queued', output: [], model: body.model, background: true };
      if (body.callback_url) row.callback_status = 'pending';
      if (body.text) {
        row.text = body.text;
        const done = body.text.format.type === 'json_schema';
        row.status = done ? 'completed' : 'incomplete';
        row.output = [{ type: 'message', content: [{ type: 'output_text', text: done ? exact : '{"large":' }] }];
      }
      stored.set(row.id, row);
      return send({ ...row, callback_url: body.callback_url });
    }
    if (pathname.startsWith('/v1/responses/')) {
      const [, , , key, action] = pathname.split('/');
      const row = stored.get(key);
      if (!row) return send({ error: { message: 'Not found.' } }, 404);
      if (action === 'input_items') {
        const query = Object.fromEntries(new URL(req.url()).searchParams);
        pages.push(query);
        const data = query.after ? [{ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'Earlier reply' }] }] :
          [{ type: 'message', role: 'user', content: [{ type: 'input_text', text: 'A saved question' },
            { type: 'input_image', image_url: '/v1/files/private-history' }] },
          { type: 'function_call', arguments: 'private-history' }];
        return send({ object: 'list', data, has_more: !query.after, last_id: query.after ? 'end' : cursor });
      }
      if (action === 'cancel') {
        assert.equal(req.method(), 'POST');
        const result = key === id(2) ? complete(row) : { ...row, status: 'cancelled' };
        stored.set(key, result);
        return send(result);
      }
      if (req.method() === 'DELETE') {
        stored.delete(key);
        return send({ id: key, deleted: true });
      }
      if (key === stalled) {
        delayed = () => send(row);
        return;
      }
      return send(row);
    }
    errors.push(pathname);
    return send({});
  });

  const label = name => page.getByLabel(name, { exact: true });
  const button = name => page.getByRole('button', { name, exact: true });
  const text = name => page.getByText(name, { exact: true });
  const submit = button('Run in background');
  const lookup = label('Response ID');
  const open = button('Open by ID');
  await page.goto(base + '?mode=responses');
  await text('--response-store-mb 64').waitFor();
  assert.equal(await submit.count(), 0);
  enabled = true;
  role = 'user';
  await page.goto(base + '?mode=chat');
  await label('Message').fill('A draft');
  await button('Draft background reply').click();
  await submit.waitFor();
  assert.equal(await label('Prompt').inputValue(), 'A draft');
  assert.deepEqual(await label('Local language model').locator('option').allTextContents(), ['local (loaded)']);
  assert.equal(started.length, 0);
  await label('Instructions').fill('Be concise.');
  await label('Include token probabilities').check();
  await page.getByRole('combobox', { name: 'Reasoning' }).selectOption('high');
  await label('Seed').fill('987');
  const notify = label('Notify a service when this job ends');
  await notify.check();
  await label('Callback URL (optional)').fill('http://example.org');
  assert(await submit.isDisabled());
  await label('Callback URL (optional)').fill('https://example.org/bad');
  await submit.click();
  await page.getByText(/Check the callback URL/).waitFor();
  assert.doesNotMatch(await page.locator('main').innerText(), /example\.org/);
  await notify.check();
  await label('Callback URL (optional)').fill(callback);
  await button('Count tokens').click();
  await text('23 input tokens').waitFor();
  assert.deepEqual(counted, {
    model: 'local', input: 'A draft', instructions: 'Be concise.', max_output_tokens: 1024,
    seed: 987, top_logprobs: 3, reasoning: { effort: 'high' }, store: true,
  });
  await submit.click();
  await text(id(1)).waitFor();
  await text('Notification pending').waitFor();
  assert.deepEqual(started[0], { ...counted, background: true, callback_url: callback });
  assert.equal(await label('Prompt').inputValue(), '');
  assert(!await notify.isChecked());
  await label('Prompt').fill('Second draft');
  await notify.check();
  await label('Callback URL (optional)').fill(callback);
  await page.getByRole('link', { name: 'Chat', exact: true }).click();
  await label('Message').waitFor();
  stored.set(id(1), { ...complete(stored.get(id(1)), 'incomplete'), callback_status: 'delivered' });
  await page.goBack();
  await text('Token limit reached').waitFor();
  await text('Notification delivered').waitFor();
  assert.equal(await label('Prompt').inputValue(), 'Second draft');
  assert(!await notify.isChecked());
  await text('The answer').waitFor();
  await text('45 input tokens · 7 cached · 2 generated').waitFor();
  await text('Token probabilities · 1').click();
  await text('Working.').waitFor({ state: 'attached' });
  await button('Follow up').click();
  await button('Count tokens').click();
  await text('23 input tokens').waitFor();
  assert.equal(counted.previous_response_id, id(1));
  await submit.click();
  await text(id(2)).waitFor();
  assert.equal(started[1].previous_response_id, id(1));
  assert.equal(started[1].callback_url, undefined);
  assert.equal(started[1].input, 'Second draft');
  // Cancellation may race a pending status read or a completed generation.
  stalled = id(2);
  await button('Refresh job').click();
  await button('Cancel job').click();
  await text('Complete').waitFor();
  assert.ok(delayed);
  await delayed();
  await text('The answer').waitFor();
  await label('Prompt').fill('Stop this');
  await submit.click();
  await text(id(3)).waitFor();
  await button('Cancel job').click();
  await text('Cancelled').waitFor();
  assert.equal(await button('Follow up').count(), 0);
  await button('Forget from tab').click();
  assert(stored.has(id(3)));
  await text(id(2)).waitFor();
  page.once('dialog', d => d.accept());
  await button('Delete from server').click();
  await text(id(1)).waitFor();
  assert(!stored.has(id(2)));
  const state = await page.evaluate(() => JSON.stringify([localStorage, sessionStorage, location.href, history.state]));
  assert.doesNotMatch(state, /resp_|private=7|A draft/);
  await page.reload();
  await submit.waitFor();
  assert.equal(await text(id(1)).count(), 0);
  await lookup.fill('resp_../../bad');
  assert(await open.isDisabled());
  await lookup.fill(id(2));
  await open.click();
  await page.getByText(/Response not found/).waitFor();
  await lookup.fill(id(1));
  await open.click();
  await text('The answer').waitFor();
  await page.setViewportSize({ width: 340, height: 800 });
  await button('Follow up').click();
  assert(await page.locator('.pane').evaluate(el => el.scrollWidth <= el.clientWidth + 1));
  assert.deepEqual(pages, []);
  await button('View saved inputs').click();
  await text('A saved question').waitFor();
  await text('Other parts omitted · 1').waitFor();
  assert.doesNotMatch(await page.locator('main').innerText(), /private-history/);
  assert(await page.locator('.pane').evaluate(el => el.scrollWidth <= el.clientWidth + 1));
  await button('Older inputs').click();
  await text('Earlier reply').waitFor();
  assert.deepEqual(pages[1], { order: 'desc', limit: '10', after: cursor });
  assert(await button('Older inputs').isDisabled());
  await button('Newer inputs').click();
  await text('A saved question').waitFor();
  await label('Follow-up').fill('Keep my draft');
  page.once('dialog', d => d.dismiss());
  await button('Use text as new prompt').click();
  assert.equal(await label('Follow-up').inputValue(), 'Keep my draft');
  page.once('dialog', d => d.accept());
  await button('Use text as new prompt').click();
  assert.equal(await label('Prompt').inputValue(), 'A saved question');
  assert.equal(await button('Start fresh').count(), 0);
  await button('Hide saved inputs').click();
  assert.equal(await text('A saved question').count(), 0);
  await button('Use in chat').click();
  assert.equal(await label('Message').inputValue(), 'The answer');
  // Text files also work on text-only models. No signed URL or file
  // contents should reach the prompt summary or browser storage.
  models.push({ ...local, id: 'Gemma-3-demo', capabilities: ['text', 'image-input', 'audio-input', 'video-input'] });
  await page.setViewportSize({ width: 1280, height: 860 });
  await page.goto(base + '?mode=files');
  await label('Find by file ID').fill('file-report');
  await button('Find file').click();
  await button('Open with…').click();
  const destinations = page.getByRole('combobox', { name: 'Tool and model' });
  assert.deepEqual(await destinations.locator('option').evaluateAll(rows => rows.map(row => row.value).sort()),
    ['', 'chat:Gemma-3-demo', 'chat:local', 'chat:remote', 'responses:Gemma-3-demo', 'responses:local']);
  await destinations.selectOption('responses:local');
  await button('Open').click();
  await button('Remove report.md').waitFor();
  await label('Prompt').fill('Describe the evidence');
  await button('Count tokens').click();
  await text('23 input tokens').waitFor();
  assert.deepEqual(counted.input, [{ role: 'user', content: [
    { type: 'input_file', file_id: 'file-report' }, { type: 'input_text', text: 'Describe the evidence' },
  ] }]);
  const attachments = label('Attachments (optional)');
  const media = (name, mimeType) => ({ name, mimeType, buffer: Buffer.from('hello') });
  await attachments.setInputFiles([media('pic.png', 'image/png'), media('recording.wav', 'audio/wav')]);
  await page.getByText(/Remove pic.png or choose a model/).waitFor();
  assert(await submit.isDisabled());
  assert(await button('Count tokens').isDisabled());
  assert.equal(await text('23 input tokens').count(), 0);
  await label('Local language model').selectOption('Gemma-3-demo');
  await attachments.setInputFiles([media('clip.mp4', 'video/mp4'), media('notes.txt', 'text/plain')]);
  await label('Tokens per image').fill('-1');
  assert(await submit.isDisabled());
  await label('Tokens per image').fill('140');
  await label('Include detail crops').check();
  await button('Count tokens').click();
  await text('23 input tokens').waitFor();
  assert.equal(counted.pan_and_scan, true);
  assert.equal(counted.max_soft_tokens, 140);
  assert.deepEqual(counted.input[0].content, [
    { type: 'input_file', file_id: 'file-report' },
    { type: 'input_image', image_url: 'data:image/png;base64,aGVsbG8=' },
    { type: 'audio_url', audio_url: 'data:audio/wav;base64,aGVsbG8=' },
    { type: 'input_video', video_url: 'data:video/mp4;base64,aGVsbG8=' },
    { type: 'input_file', file_data: 'data:text/plain;base64,aGVsbG8=' },
    { type: 'input_text', text: 'Describe the evidence' },
  ]);
  await page.setViewportSize({ width: 320, height: 864 });
  assert(await page.locator('.pane').evaluate(el => el.scrollWidth <= el.clientWidth + 1));
  await submit.click();
  await text(id(4)).waitFor();
  assert.deepEqual(started.at(-1), { ...counted, background: true });
  assert.equal(await button('Remove pic.png').count(), 0);
  assert.equal(await label('Tokens per image').count(), 0);
  assert.doesNotMatch(await page.locator('article').innerText(), /report.md|signature=|file-report|aGVsbG8=|notes.txt/);
  const saved = await page.evaluate(() => JSON.stringify([localStorage, sessionStorage, location.href, history.state]));
  assert.doesNotMatch(saved, /report.md|signature=|file-report|aGVsbG8=|notes.txt/);
  await page.setViewportSize({ width: 1280, height: 800 });
  await label('Prompt').fill('Write JSON');
  await label('Include token probabilities').check();
  await label('Top candidates per token').fill('21');
  assert(await submit.isDisabled());
  await label('Top candidates per token').fill('0');
  await text('Sampling and output').click();
  await label('Top-p').fill('0.8');
  await label('Min-p').fill('0.01');
  await label('No repeat n-gram').fill('0');
  await label('Top-k').fill('7');
  await label('Repetition penalty').fill('0');
  assert(await submit.isDisabled());
  await label('Repetition penalty').fill('1.05');
  const stops = label('Stop sequences, one per line');
  await stops.fill('a\n'.repeat(17));
  assert(await submit.isDisabled());
  await stops.fill('end\nstop');
  const format = page.getByRole('combobox', { name: 'Reply format' });
  await format.selectOption('json_schema');
  await label('Schema').fill('{');
  await text('Enter a valid JSON schema.').waitFor();
  assert(await submit.isDisabled());
  await label('Schema').fill('[]');
  await text('The schema must be a JSON object.').waitFor();
  assert(await button('Count tokens').isDisabled());
  const schema = { type: 'object', properties: { large: { type: 'integer' }, html: { type: 'string' } } };
  await label('Schema').fill(JSON.stringify(schema));
  await button('Count tokens').click();
  await text('23 input tokens').waitFor();
  assert.deepEqual(counted, {
    model: 'Gemma-3-demo', input: 'Write JSON', max_output_tokens: 1024, store: true, top_logprobs: 0,
    top_p: 0.8, top_k: 7, min_p: 0.01, repetition_penalty: 1.05, no_repeat_ngram_size: 0, stop: ['end', 'stop'],
    text: { format: { type: 'json_schema', name: 'reply', strict: true, schema } },
  });
  await submit.click();
  await text('JSON reply').waitFor();
  assert.deepEqual(started.at(-1), { ...counted, background: true });
  assert.equal(await page.locator('article img').count(), 0);
  const [savedJson] = await Promise.all([page.waitForEvent('download'), button('Save JSON').click()]);
  assert.equal(savedJson.suggestedFilename(), 'reply.json');
  assert.equal(await require('node:fs/promises').readFile(await savedJson.path(), 'utf8'), exact);
  await label('Prompt').fill('More JSON');
  await format.selectOption('json_object');
  await submit.click();
  await page.getByText(/incomplete or invalid JSON/).waitFor();
  assert.deepEqual(started.at(-1).text, { format: { type: 'json_object' } });
  assert.equal(await button('Save JSON').count(), 0);
  const [fragment] = await Promise.all([page.waitForEvent('download'), button('Save text').click()]);
  assert.equal(fragment.suggestedFilename(), 'reply.txt');
  assert.equal(await require('node:fs/promises').readFile(await fragment.path(), 'utf8'), '{"large":');
  // Moving a draft should not read or upload attachments. If the
  // destination already has files, even a blank prompt needs a choice.
  const link = name => page.getByRole('link', { name, exact: true });
  const transfer = button('Draft background reply');
  const before = started.length;
  await page.goto(base + '?mode=chat');
  await page.getByRole('combobox', { name: 'Chat model' }).selectOption('local');
  await label('Message').fill('First question');
  await page.locator('input[type=file]').setInputFiles(media('first.txt', 'text/plain'));
  await transfer.click();
  await button('Remove first.txt').waitFor();
  await label('Prompt').clear();
  await link('Chat').click();
  await button('Remove first.txt').click();
  await label('Message').fill('Second question');
  await page.locator('input[type=file]').setInputFiles(media('second.txt', 'text/plain'));
  await transfer.click();
  await button('Keep draft').click();
  await button('Remove first.txt').waitFor();
  assert.equal(await label('Prompt').inputValue(), '');
  await label('Prompt').fill('Notes');
  await link('Chat').click();
  await transfer.click();
  await button('Append text and files').click();
  await button('Remove second.txt').waitFor();
  assert.equal(await label('Prompt').inputValue(), 'Notes\n\nSecond question');
  await button('Count tokens').click();
  await text('23 input tokens').waitFor();
  assert.deepEqual(counted.input[0].content.map(p => p.type), ['input_file', 'input_file', 'input_text']);
  await link('Chat').click();
  await transfer.click();
  await button('Replace draft').click();
  assert.equal(await label('Prompt').inputValue(), 'Second question');
  assert.equal(await button('Remove first.txt').count(), 0);
  assert.equal(await button('Remove second.txt').count(), 1);
  assert.equal(started.length, before);
  assert.deepEqual(errors, []);
}

async function main() {
  const { preview } = await import('vite');
  const vite = await preview({ root: path.resolve(__dirname, '..'), mode: 'native', base: '/', preview: { host: '127.0.0.1', port: 0 } });
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    await smoke(await browser.newPage(), vite.resolvedUrls.local[0]);
    console.log('Background replies, attachments, JSON export, sampling, storage access, token counts, callbacks, continuation, cancellation and resume passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
