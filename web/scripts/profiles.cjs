// Profile opt-in, session boundaries and outcome review with bundled assets.
const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright');

async function smoke(page, base) {
  page.setDefaultTimeout(6000);
  const model = 'example/Learn:Q4';
  const local = { id: model, source: 'fixture', kind: 'chat', capabilities: ['text', 'tools'], loaded: true };
  const models = [local, { ...local, id: model + '@occupied' }, { ...local, id: 'special', runtime: 'fermion' }];
  const errors = [], calls = [], pages = [], outcomes = [];
  let role = 'admin', profiles_enabled = true, listings = 0, deleted = false;
  const item = (id, session) => ({
    id, model, session, profile: 'examples', time: 1795774391, prompt_tokens: 7, completion_tokens: 2,
    adapter: true, finish_reason: 'stop', outcomes: 0, outcome: null,
  });
  page.on('pageerror', e => errors.push(e.message));
  await page.route(/\/(api|v1)\//, async route => {
    const req = route.request();
    const { pathname, searchParams } = new URL(req.url());
    const send = (json, status = 200) => route.fulfill({ json, status });
    if (pathname === '/api/web/info') return send({ oxinfer: true });
    if (pathname === '/api/web/status') return send({ role, models, profiles_enabled, downloads: [] });
    if (pathname === '/api/web/update') return send({});
    if (pathname === '/api/web/cache') return send({ models: [] });
    if (role !== 'admin' || !profiles_enabled) errors.push('unexpected ' + pathname);
    const profiles = '/v1/models/' + model + '/profiles';
    if (pathname === profiles) {
      listings++;
      return send({ data: [{ id: model + '@examples', model, profile: 'examples', episodes: 7, outcomes: 2,
        path: '/private-profile-directory', adapter: deleted ? null : { version: 'fixture' } }] });
    }
    if (pathname === profiles + '/examples/adapter' && req.method() === 'DELETE') {
      deleted = true;
      return send({ deleted });
    }
    if (pathname === '/v1/chat/completions') {
      const body = req.postDataJSON();
      calls.push({ model: body.model, session: req.headers()['x-session-id'] });
      const id = 'chatcmpl-' + calls.length;
      const tool = { index: 0, id: 'call_0', type: 'function', function: { name: 'get_datetime', arguments: '{}' } };
      const delta = body.tool_choice ? { tool_calls: [tool] } : { content: 'Done.' };
      const finish_reason = body.tool_choice ? 'tool_calls' : 'stop';
      if (body.return_token_ids) return send({ id, choices: [{ message: delta, token_ids: [1], finish_reason }], prompt_token_ids: [2] });
      return route.fulfill({
        contentType: 'text/event-stream',
        body: 'data: ' + JSON.stringify({ id, choices: [{ delta, finish_reason }] }) + '\n\ndata: [DONE]\n\n',
      });
    }
    if (pathname === '/v1/outcomes') {
      const { ids, ...fields } = req.postDataJSON();
      outcomes.push({ ids, ...fields });
      if (outcomes.length === 1) return send({ error: { code: 'episode_not_found', message: 'Unknown' } }, 404);
      return send({ recorded: ids.length, data: ids.map(id => ({ id, ...fields })) });
    }
    if (pathname === '/v1/episodes') {
      const query = Object.fromEntries(searchParams);
      pages.push(query);
      const data = query.after ? [item('previous', 's')] : [item('first', query.session), {
        ...item('last#&+', query.session), outcomes: 1, outcome: { reward: -0.5, note: '<img src=unsafe>' },
      }];
      return send({ data, has_more: !query.after });
    }
    errors.push(pathname);
    return send({});
  });
  const text = s => page.getByText(s, { exact: true });
  const label = name => page.getByLabel(name, { exact: true });
  const button = name => page.getByRole('button', { name, exact: true });
  const chat = () => page.goto(base + '?mode=chat');
  const send = async () => {
    await label('Message').fill('Question');
    await button('Send').click();
    await button('Stop').waitFor({ state: 'hidden' });
    await text('Done.').last().waitFor();
  };
  await chat();
  const toggle = text('Learning profile · Off');
  await toggle.waitFor();
  assert.equal(listings, 0);
  await send();
  assert.deepEqual(calls[0], { model, session: undefined });
  assert.equal(await text('Rate this turn').count(), 0);
  await toggle.click();
  await page.getByText('Start a new conversation to change').waitFor();
  assert.equal(await label('Profile name').count(), 0);
  await button('New conversation').click();
  const enable = button('Use profile and log replies');
  await label('Profile name').fill('.invalid');
  assert.ok(await enable.isDisabled());
  await label('Profile name').fill('occupied');
  await page.getByText('This name would select another model.').waitFor();
  assert.ok(await enable.isDisabled());
  await label('Profile name').fill('examples');
  await text('7 episodes · 2 outcomes · Adapter available').waitFor();
  await enable.click();
  await text('Logging to @examples').waitFor();
  await page.getByRole('combobox', { name: 'First tool per turn' }).selectOption('required');
  await send();
  const { session } = calls[1];
  assert.match(session, /^web-[a-f0-9]{32}$/);
  assert.deepEqual(calls.slice(1), [1, 2].map(() => ({ model: model + '@examples', session })));
  await text('Rate this turn').click();
  await label('Reward').fill('1.5');
  const submit = button('Record outcome for 2 episodes');
  assert.ok(await submit.isDisabled());
  await label('Reward').fill('0.25');
  await label('Kind (optional)').fill('tests');
  await label('Note (optional)').fill('private note');
  await submit.click();
  await page.getByText('This server has no matching episode.').waitFor();
  await submit.click();
  await text('Recorded reward 0.25').waitFor();
  assert.deepEqual(outcomes[1], { ids: ['chatcmpl-2', 'chatcmpl-3'], reward: 0.25, kind: 'tests', note: 'private note' });
  await page.getByRole('combobox', { name: 'First tool per turn' }).selectOption('');
  await text('Sampling and output').click();
  await label('Show prompt and reply token IDs').check();
  await send();
  assert.deepEqual(calls[3], calls[2]);
  await text('Rate this turn').click();
  await button('Good (+1)').last().click();
  await button('Record outcome for 1 episode').click();
  await text('Recorded reward 1').waitFor();
  assert.deepEqual(outcomes[2], { ids: ['chatcmpl-4'], reward: 1 });
  await button('Review conversation').click();
  await label('Rate first').waitFor();
  assert.deepEqual(pages[0], { limit: '25', order: 'desc', model, profile: 'examples', session });
  assert.equal(new URL(page.url()).search, '?mode=learning');
  await text('<img src=unsafe>').waitFor();
  assert.equal(await page.locator('article img').count(), 0);
  assert.doesNotMatch(await page.locator('main').innerText(), /private-profile-directory/);
  await button('Next page').click();
  await label('Rate previous').waitFor();
  assert.equal(pages.at(-1).after, 'last#&+');
  await button('Previous page').click();
  await button('Select unrated on page').click();
  await button('Bad (−1)').click();
  await button('Record outcome for 1 episode').click();
  await text('Recorded 1 outcome.').waitFor();
  assert.deepEqual(outcomes.at(-1), { ids: ['first'], reward: -1 });
  await text('Adapter available').click();
  page.once('dialog', d => d.dismiss());
  await button('Delete adapter…').click();
  assert.equal(deleted, false);
  page.once('dialog', d => d.accept());
  await button('Delete adapter…').click();
  await text('Adapter deleted.').waitFor();
  assert.equal(deleted, true);
  await page.setViewportSize({ width: 320, height: 840 });
  await button('Select page').click();
  await button('Record outcome for 2 episodes').waitFor();
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  assert.doesNotMatch(await page.evaluate(() => JSON.stringify([localStorage, sessionStorage, history.state])), /web-[a-f0-9]{32}|private note/);
  await page.setViewportSize({ width: 1160, height: 820 });
  await page.getByRole('link', { name: 'Chat', exact: true }).click();
  await text('Logging to @examples').waitFor();
  await button('New conversation').click();
  await toggle.waitFor();
  await send();
  assert.deepEqual(calls.at(-1), calls[0]);
  for (const [r, enabled] of [['admin', false], ['user', true]]) {
    role = r;
    profiles_enabled = enabled;
    await page.goto(base + '?mode=learning');
    await label('Message').waitFor();
    assert.equal(new URL(page.url()).search, '?mode=chat');
    assert.equal(await toggle.count(), 0);
  }
  assert.deepEqual(errors, []);
}

async function main() {
  const { preview } = await import('vite');
  const vite = await preview({ root: path.resolve(__dirname, '..'), mode: 'native', base: '/', preview: { host: '127.0.0.1', port: 0 } });
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    await smoke(await browser.newPage(), vite.resolvedUrls.local[0]);
    console.log('Profile opt-in, scoped sessions, streamed and complete episodes, outcomes, review and access checks passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
