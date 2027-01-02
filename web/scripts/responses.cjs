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
    if (pathname === '/api/web/info') return send({ oxinfer: true });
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
  assert.deepEqual(errors, []);
}

async function main() {
  const { preview } = await import('vite');
  const vite = await preview({ root: path.resolve(__dirname, '..'), mode: 'native', base: '/', preview: { host: '127.0.0.1', port: 0 } });
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    await smoke(await browser.newPage(), vite.resolvedUrls.local[0]);
    console.log('Background replies, storage access, token counts, callbacks, continuation, cancellation and resume passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
