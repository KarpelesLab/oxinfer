// Exercise the bundled chat client with in-process API responses.
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs/promises');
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
    if (pathname === '/v1/detokenize') return send({ content: req.postDataJSON().tokens.join('-') });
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
    if (body.return_token_ids) {
      const prompt = Array.from({ length: tools ? 30 : 60 }, (_, i) => 100 + i);
      const choice = {
        message: { role: 'assistant', content: null, ...delta },
        token_ids: tools ? [25, 89, 123] : [4, 5], finish_reason: tools ? 'tool_calls' : 'stop',
      };
      if (!tools && body.logprobs) choice.logprobs = { content: [{ token: 'All done.', logprob: 0 }] };
      return send({ prompt_token_ids: prompt, choices: [choice],
        usage: { prompt_tokens: prompt.length, completion_tokens: choice.token_ids.length } });
    }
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
  await page.getByText('Sampling and output').click();
  const inspect = label('Show prompt and reply token IDs');
  await inspect.check();
  await label('Inspect token probabilities').check();
  await first.selectOption('get_datetime');
  const full = await submit('Check IDs');
  assert.equal(full.stream, false);
  assert.equal(full.stream_options, undefined);
  assert.equal(full.return_token_ids, true);
  assert.equal(full.messages.at(-2).tool_calls[0].function.name, 'get_datetime');
  await page.getByText('Token probabilities · 1').waitFor();
  await page.getByText('Token IDs · 60 prompt · 2 reply').click();
  assert.doesNotMatch(await page.locator('.metrics').innerText(), /First token|tok.s/);
  const list = page.getByRole('region', { name: 'Token list' });
  await list.waitFor();
  assert.equal(await list.locator('tbody tr').count(), 2);
  assert.equal(await list.getByText('Vocabulary spelling').count(), 0);
  await select('Request').selectOption({ label: '1 of 2' });
  assert.equal(await list.locator('tbody tr').count(), 3);
  const [event] = await Promise.all([page.waitForEvent('download'), button('Save all tokens JSON').click()]);
  assert.deepEqual(JSON.parse(await fs.readFile(await event.path(), 'utf8')), {
    model: 'chat', round: 1, part: 'reply', tokens: [25, 89, 123],
  });
  await button('Prompt').click();
  assert.equal(await list.locator('tbody tr').count(), 24);
  await button('Next').click();
  assert.equal(await list.locator('tbody tr').count(), 6);
  await list.getByText('Choose a token range', { exact: false }).click();
  await list.getByLabel('First token').fill('28');
  await button('Decode these IDs').click();
  await page.getByRole('heading', { name: 'Detokenize', exact: true }).waitFor();
  assert.equal(await select('Language model').inputValue(), 'chat');
  assert.equal(await label('Token IDs').inputValue(), '127, 128, 129');
  assert.doesNotMatch(page.url(), /127,|128,|129$/);
  await button('Detokenize').click();
  await page.getByText('127-128-129').waitFor();
  await page.goBack();
  await button('Reply').click();
  await button('Complete these IDs').click();
  await page.getByRole('heading', { name: 'Complete', exact: true }).waitFor();
  assert.equal(await label('Token IDs').inputValue(), '25, 89, 123');
  await page.goBack();
  await inspect.uncheck();
  await first.selectOption('');
  const streamed = await submit('Keep streaming');
  assert.equal(streamed.stream, true);
  assert.equal(streamed.return_token_ids, undefined);
  assert.equal(streamed.messages.some(m => m.token_ids || m.prompt_token_ids), false);
  assert.deepEqual(errors, []);
}

async function main() {
  const { preview } = await import('vite');
  const vite = await preview({ root: path.resolve(__dirname, '..'), mode: 'native', base: '/', preview: { host: '127.0.0.1', port: 0 } });
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    await smoke(await browser.newPage(), vite.resolvedUrls.local[0]);
    console.log('Tool selection, multi-call replies, token IDs and handoff to Text tools passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
