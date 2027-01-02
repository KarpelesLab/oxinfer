// Exercise the bundled chat client with in-process API responses.
const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright');

const model = (id, source, capabilities) => ({ id, source, kind: 'chat', capabilities, loaded: true, state: 'ready' });
const models = [
  model('chat', 'example/instruct', ['text', 'thinking', 'tools']),
  model('text', 'example/text', ['text']),
];
const sse = rows => ({ contentType: 'text/event-stream', body: rows.map(row => 'data: ' + JSON.stringify(row) + '\n\n').join('') + 'data: [DONE]\n\n' });

async function smoke(page, url) {
  page.setDefaultTimeout(6000);
  const errors = [], calls = [];
  let count;
  page.on('pageerror', e => errors.push(e.message));
  await page.route(/\/(api|v1)\//, async route => {
    const req = route.request();
    const { pathname } = new URL(req.url());
    const send = json => route.fulfill({ json });
    if (pathname === '/api/web/info') return send({ oxinfer: true });
    if (pathname === '/api/web/status') return send({ role: 'user', models, downloads: [] });
    if (pathname === '/v1/tokenize') {
      count = req.postDataJSON();
      return send({ count: 64, max_model_len: 4096 });
    }
    if (pathname !== '/v1/chat/completions') {
      errors.push(pathname);
      return send({});
    }
    const body = req.postDataJSON();
    calls.push(body);
    const tool = (index, name) => ({
      index, id: 'call_' + index, type: 'function', function: { name, arguments: name === 'get_datetime' ? '{}' : '{"code":"return 6 * 7"}' },
    });
    const name = body.tool_choice === 'required' ? 'get_datetime' : body.tool_choice?.function?.name;
    const tools = name ? [tool(0, name)] : body.messages.at(-1).content === 'Both'
      ? [tool(0, 'get_datetime'), tool(1, 'run_javascript')] : null;
    const delta = tools ? { tool_calls: tools } : { content: 'All done.' };
    return route.fulfill(sse([{ choices: [{ delta, finish_reason: tools ? 'tool_calls' : 'stop' }] }]));
  });
  const label = name => page.getByLabel(name, { exact: true });
  const button = name => page.getByRole('button', { name, exact: true });
  const select = name => page.getByRole('combobox', { name, exact: true });
  const first = select('First tool per turn');
  const submit = async text => {
    if (text) await label('Message').fill(text);
    await button('Send').click();
    await button('Stop').waitFor({ state: 'hidden' });
    return calls.at(-1);
  };
  await page.goto(url + '?mode=chat');
  await first.selectOption('get_datetime');
  await label('Message').fill('What time is it?');
  await button('Count tokens').click();
  await page.getByText('64 prompt tokens of 4,096').waitFor();
  assert.deepEqual(count.tool_choice, { type: 'function', function: { name: 'get_datetime' } });
  const answer = await submit();
  assert.equal(calls.length, 2);
  assert.deepEqual(calls[0].tool_choice, count.tool_choice);
  assert.equal(calls[0].tools.length, 2);
  assert.equal(answer.tool_choice, undefined);
  assert.equal(answer.messages.at(-1).role, 'tool');
  assert.equal(answer.messages.at(-1).tool_call_id, 'call_0');
  assert.equal(typeof JSON.parse(answer.messages.at(-1).content).unixMs, 'number');
  await page.getByText('Checked the date and time').waitFor();
  await page.getByText('All done.').waitFor();
  await first.selectOption('run_javascript');
  const calc = await submit('Calculate');
  assert.equal(calls.at(-2).tool_choice.function.name, 'run_javascript');
  assert.equal(calc.messages.at(-1).content, 'returned: 42');
  assert.equal(calc.tool_choice, undefined);
  await first.selectOption('required');
  await submit('Pick a tool.');
  assert.equal(calls.at(-2).tool_choice, 'required');
  await first.selectOption('');
  const both = await submit('Both');
  assert.equal(calls.at(-2).tool_choice, undefined);
  assert.deepEqual(both.messages.slice(-2).map(m => m.tool_call_id), ['call_0', 'call_1']);
  assert.equal(await page.locator('details.tool').count(), 5);
  await first.selectOption('required');
  await label('Let the model use tools').uncheck();
  assert.equal(await first.count(), 0);
  const plain = await submit('Plain');
  assert.equal(plain.tool_choice, undefined);
  assert.equal(plain.tools, undefined);
  await label('Let the model use tools').check();
  assert.equal(await first.inputValue(), '');
  await first.selectOption('required');
  await select('Chat model').selectOption('text');
  assert.equal(await first.count(), 0);
  await select('Chat model').selectOption('chat');
  assert.equal(await first.inputValue(), '');
  assert.deepEqual(errors, []);
}

async function main() {
  const { preview } = await import('vite');
  const vite = await preview({ root: path.resolve(__dirname, '..'), mode: 'native', base: '/', preview: { host: '127.0.0.1', port: 0 } });
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    await smoke(await browser.newPage(), vite.resolvedUrls.local[0]);
    console.log('Tool selection, multi-call replies and automatic follow-up passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
