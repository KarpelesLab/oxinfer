// Optional Playwright check, run like transcribe.cjs with Playwright on NODE_PATH.
const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright');

async function smoke(page, url) {
  page.setDefaultTimeout(6000);
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  let admin = false;
  let release;
  let chat, load;
  let gate;
  let failReply = false;
  let reply = 'A short reply.';
  const cluster = new Promise((resolve) => { release = resolve; });
  await page.route(/\/(api|v1)\//, async (route) => {
    const pathname = new URL(route.request().url()).pathname;
    const send = (json) => route.fulfill({ json });
    if (pathname === '/api/web/info') return send({ oxinfer: true });
    if (pathname === '/api/web/status') {
      return send({ role: admin ? 'admin' : 'user', admin, chat_defaults: { parallel: 4, max_batch: 8, prompt_share: 4 }, models: [
        { id: 'local', source: 'AtomicChat/MiniCPM-o-5_5-Uncensored-GGUF', kind: 'chat', loaded: true },
        { id: 'words', source: 'org/text', kind: 'chat', capabilities: ['text'], context_length: 65536, loaded: true },
        { id: 'studio', kind: 'speech', source: 'Zyphra/ZONOS3-Small:Q4_0', capabilities_source: 'catalog',
          capabilities: ['text-to-speech', 'voice-cloning', 'audio-input', 'speech-to-text', 'translation', 'text', 'text-to-audio'] },
        { id: 'fermi', source: 'local/fermi', kind: 'chat', runtime: 'fermion', loaded: false, capabilities: ['text', 'thinking', 'tools'] },
        { id: 'sky', source: 'Accio-Lab/SkyCUA-27B', kind: 'computer-use', runtime: 'skycua', loaded: false },
      ], downloads: [], cluster: admin ? 0 : 1 });
    }
    if (pathname === '/v1/cluster/models') {
      await cluster;
      return send({ members: [{ name: 'worker' }], models: [{
        id: 'remote', source: 'org/remote', usable: true, kind: 'image', capabilities: ['image-to-image', 'text-to-image', 'upscaling'],
        state: 'loaded', loaded: [{ name: 'worker' }], members: [], loading: [], disk: [],
      }] });
    }
    if (pathname === '/v1/chat/completions') {
      chat = route.request().postDataJSON();
      await gate;
      if (failReply) return route.fulfill({ status: 503, json: { error: { message: 'No worker' } } });
      const body = 'data: ' + JSON.stringify({ choices: [{ delta: { content: reply } }] }) + '\n\ndata: [DONE]\n\n';
      return route.fulfill({ contentType: 'text/event-stream', body });
    }
    if (pathname === '/v1/audio/voices') return send({ data: [] });
    if (!admin) errors.push(pathname);
    if (pathname === '/api/web/plan') return send({ missing: 0, files: [], total: 18000000000, free: 1e11, fits: true });
    if (pathname === '/api/web/models/load') {
      load = route.request().postDataJSON();
      return send({ id: 'wide' });
    }
    if (pathname === '/api/web/cache') return send({ entries: [] });
    if (pathname === '/api/web/catalog') return send({
      calibrated: true, hardware: { memory_gb: 16 },
      models: [{
        model: 'Zyphra/ZONOS3-Small:Q4_0', family: 'zonos3-small', family_name: 'ZONOS3-Small',
        kind: 'text-to-speech', params_b: 61, download_gb: 38.736, servable: true,
        capabilities: ['text-to-speech', 'text-to-audio', 'speech-to-text', 'text'], variants: [{ runs_on: 'cpu' }],
      }, {
        model: 'AtomicChat/MiniCPM-o-5_5-Uncensored-GGUF', family: 'mini', family_name: 'Mini', family_pick: true,
        kind: 'chat', packaging: 'GGUF', params_b: 8, download_gb: 5, servable: true, cached: true,
        capabilities: ['text', 'image-input', 'tools'], variants: [{ runs_on: 'gpu', memory_gb: 6, accel: { prefill: 'cuda', decode: 'cuda' } }],
      }, {
        model: 'org/large', family: 'mini', family_name: 'Mini', kind: 'chat', packaging: 'large',
        params_b: 8, download_gb: 18, servable: true, capabilities: ['text', 'image-input', 'thinking'],
        variants: [
          { label: 'bf16', runs_on: 'streamed', memory_gb: 19, decode_tok_s: 45.7, recommended: true, accel: { prefill: 'cuda', decode: 'cpu' } },
          { label: '--quant q4', args: '--quant q4', runs_on: 'gpu', memory_gb: 6, accelerator: 'CUDA', decode_tok_s: 91.4 },
        ],
      }, {
        model: 'inclusionAI/GroovaMusic', family: 'groovamusic', family_name: 'GroovaMusic',
        kind: 'music', params_b: 3.095, download_gb: 12.393, servable: false,
        capabilities: ['text-to-music'], variants: [{ runs_on: 'catalog-only' }],
      }, {
        model: 'FermionResearch/Neutrino-2', family: 'neutrino', family_name: 'Neutrino-2',
        kind: 'chat', params_b: 26.4, download_gb: 4.8, servable: false,
        capabilities: ['text'], variants: [{ runs_on: 'catalog-only' }],
      }, {
        model: 'tencent/Joi-C1-Avatar', family: 'joi', family_name: 'Joi-C1-Avatar',
        kind: 'video', params_b: 20, download_gb: 44.53, servable: false,
        capabilities: ['image-input', 'image-to-video', 'audio-input'], variants: [{ runs_on: 'catalog-only' }],
      }, {
        model: 'Accio-Lab/SkyCUA-27B', family_name: 'SkyCUA-27B',
        kind: 'computer-use', params_b: 28.5, download_gb: 57, servable: false,
        capabilities: ['computer-use', 'image-input'], variants: [{ runs_on: 'catalog-only' }],
      }],
    });
    if (pathname === '/v1/keys') return send({ data: [{ name: 'sample', id: '0123456789ab', role: 'user' }] });
    if (pathname === '/api/web/activity') return send({
      uptime: 100, served: 10, admin: true, warnings: ['A slower kernel is active'],
      host_fallbacks: { count: 2, last: 'Device limit', seconds_ago: 4 },
      recent: [{ id: 'r1', model: 'local', outcome: 'ok', kind: 'chat', host: 'KV cache' }],
      session_cache: { bytes: 1048576, budget: 2097152 },
      models: [{ id: 'local', loaded: true, state: 'ready', device: 'cuda', device_check: 'streamed weights',
        prompt_usage: { inputs: 9, reused_inputs: 3, tokens: 1000, cached_tokens: 250, restored_tokens: 50, restore_secs: 0.25 } }],
    });
    return send({});
  });

  // A restricted deep link must resolve before the slower cluster request completes.
  const active = page.locator('nav a[aria-current="page"]');
  try {
    await page.goto(url + '?mode=keys');
    await page.locator('nav a[aria-current="page"][href*="mode=chat"]').waitFor();
    assert.equal(await active.innerText(), 'Chat');
    assert.equal(await page.locator('#ky-new-h').count(), 0);
  } finally {
    release();
  }
  for (const mode of ['models', 'cluster', 'status']) {
    await page.goto(url + '?mode=' + mode);
    await page.locator('nav a[aria-current="page"][href*="mode=chat"]').waitFor();
    assert.equal(new URL(page.url()).search, '?mode=chat');
  }
  // A history entry might have been written under a more privileged key.
  await page.evaluate(() => history.replaceState(null, '', '?mode=keys'));
  await page.locator('nav a[href*="mode=transcribe"]').first().click();
  await page.goBack();
  await page.locator('nav a[aria-current="page"][href*="mode=chat"]').waitFor();
  assert.equal(new URL(page.url()).search, '?mode=chat');
  assert.equal(await page.locator('#ky-new-h').count(), 0);
  assert.deepEqual(errors, []);

  // Pasting and dropping use the same media checks as the file picker.
  // A prepared attachment cannot silently follow a draft to a text model.
  const input = page.getByLabel('Message', { exact: true });
  const model = page.getByRole('combobox', { name: 'Chat model' });
  await page.getByRole('button', { name: 'Explain a concept' }).click();
  assert.match(await input.inputValue(), /simple example/);
  assert.equal(await input.evaluate(el => el === document.activeElement), true);
  await input.fill('');
  const transfer = (type, name) => input.evaluate((el, [event, filename]) => {
    const data = new DataTransfer();
    data.items.add(new File(['test'], filename, { type: 'image/png' }));
    const opts = { bubbles: true, cancelable: true, dataTransfer: data, clipboardData: data };
    const e = event === 'paste' ? new ClipboardEvent(event, opts) : new DragEvent(event, opts);
    return !el.dispatchEvent(e);
  }, [type, name]);
  assert.ok(await transfer('paste', 'pasted.png'));
  const preview = page.locator('.attached img');
  assert.match(await preview.getAttribute('src'), /^blob:/);
  await page.getByRole('button', { name: 'Read text', exact: true }).click();
  assert.match(await input.inputValue(), /visible text/);
  await model.selectOption('words');
  await page.getByText(/Remove pasted.png or choose/).waitFor();
  assert.equal(await page.getByRole('button', { name: 'Send', exact: true }).isEnabled(), false);
  await page.getByRole('button', { name: 'Remove pasted.png' }).click();
  assert.ok(await transfer('drop', 'bad.png'));
  await page.getByText('bad.png is not supported by words.').waitFor();
  assert.equal(await preview.count(), 0);
  await model.selectOption('local');
  await input.fill('');
  assert.ok(await transfer('drop', 'dropped.png'));
  await page.getByRole('button', { name: 'Remove dropped.png' }).click();

  // The source identifies a model listed under an alias. The detail
  // option belongs to the turn so replaying history keeps its crops.
  await page.locator('input[type=file]').setInputFiles({ name: 'test.png', mimeType: 'image/png', buffer: Buffer.from('test') });
  await page.getByLabel('Include detail crops').check();
  await page.getByRole('button', { name: 'Send', exact: true }).click();
  await page.getByRole('button', { name: 'Stop', exact: true }).waitFor({ state: 'hidden' });
  assert.equal(chat.model, 'local');
  assert.equal(chat.messages.at(-1).pan_and_scan, true);
  assert.equal(chat.messages.at(-1).content[0].type, 'image_url');
  assert.equal(chat.messages.at(-1).content[0].image_url.url, 'data:image/png;base64,dGVzdA==');

  // A native conversation can continue in the background. Its user-visible
  // transcript, unsent draft and HTTP replay must all survive a page switch.
  const message = page.getByLabel('Message', { exact: true });
  const send = page.getByRole('button', { name: 'Send', exact: true });
  const stop = page.getByRole('button', { name: 'Stop', exact: true });
  const chatModel = page.getByRole('combobox', { name: 'Chat model' });
  let finish;
  gate = new Promise(resolve => { finish = resolve; });
  await message.fill('second');
  await send.click();
  await stop.waitFor();
  await message.fill('still typing');
  await page.locator('nav a[href*="mode=transcribe"]').first().click();
  await page.locator('nav a[href*="mode=chat"]').getByText(/writing a reply/).waitFor({state: 'attached'});
  finish();
  await page.locator('nav a[href*="mode=chat"]').first().click();
  await stop.waitFor({ state: 'hidden' });
  assert.equal(await message.inputValue(), 'still typing');
  assert.equal(await page.locator('.reply').count(), 2);
  await send.click();
  await stop.waitFor({ state: 'hidden' });
  assert.deepEqual(chat.messages.filter(m => m.role === 'assistant').map(m => m.content), ['A short reply.', 'A short reply.']);
  const retry = page.getByRole('button', { name: 'Retry', exact: true });
  await message.fill('unsent');
  await retry.click();
  await stop.waitFor({ state: 'hidden' });
  assert.equal(await message.inputValue(), 'unsent');
  assert.equal(await page.locator('.reply').count(), 3);
  assert.equal(chat.messages.filter(m => m.role === 'user').length, 3);
  await page.getByRole('button', { name: 'Edit', exact: true }).first().click();
  await page.getByLabel('Edit message').fill('describe the picture');
  await page.getByRole('button', { name: 'Send edit' }).click();
  await stop.waitFor({ state: 'hidden' });
  assert.equal(await page.locator('.reply').count(), 1);
  assert.equal(chat.messages.filter(m => m.role === 'user').length, 1);
  assert.equal(chat.messages.at(-1).pan_and_scan, true);
  assert.equal(chat.messages.at(-1).content[1].text, 'describe the picture');
  const original = page.getByRole('button', { name: 'Show original' });
  const revised = page.getByRole('button', { name: 'Show revision' });
  const latestRequest = chat;
  const previewUrl = await page.locator('.msg .media img').getAttribute('src');
  await original.click();
  assert.equal(await page.locator('.reply').count(), 3);
  assert.equal(await page.locator('.msg .media img').getAttribute('src'), previewUrl);
  assert.equal(await message.inputValue(), 'unsent');
  await revised.click();
  assert.equal(await page.locator('.reply').count(), 1);
  assert.equal(chat, latestRequest, 'switching versions must not replay the request');
  failReply = true;
  await retry.click();
  await page.getByText('No worker', { exact: true }).waitFor();
  assert.equal(await page.locator('.reply').count(), 1);
  failReply = false;
  // HTTP on the local network can lack navigator.clipboard. A temporary
  // selection should preserve the reply, clean up and return focus.
  await page.evaluate(() => {
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: undefined });
    document.execCommand = command => {
      const el = document.activeElement;
      window.copied = el.value.slice(el.selectionStart, el.selectionEnd);
      return command === 'copy';
    };
  });
  const copyReply = page.getByRole('button', { name: 'Copy reply' });
  await copyReply.click();
  assert.equal(await page.evaluate(() => window.copied), 'A short reply.');
  assert.equal(await copyReply.evaluate(el => document.activeElement === el), true);
  assert.equal(await page.locator('body > textarea').count(), 0);
  await page.evaluate(() => { document.execCommand = () => false; });
  await copyReply.click();
  await copyReply.getByText(/Select the text/).waitFor();
  assert.equal(await page.locator('body > textarea').count(), 0);
  await page.evaluate(() => { delete document.execCommand; window.copied = null; });
  await page.evaluate(() => Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText: text => { window.copied = text; } } }));
  await page.getByRole('button', { name: 'Copy reply' }).click();
  assert.equal(await page.evaluate(() => window.copied), 'A short reply.');
  await original.click();
  await send.click();
  await stop.waitFor({ state: 'hidden' });
  assert.equal(chat.messages.filter(m => m.role === 'user').length, 4);
  assert.equal(chat.messages.at(-1).content, 'unsent');
  assert.equal(chat.messages.at(-3).content, 'still typing');
  assert.equal(chat.messages.find(m => m.role === 'user').pan_and_scan, true);
  assert.equal(await revised.count(), 0);
  await retry.click();
  await original.waitFor();
  await chatModel.selectOption('words');
  assert.equal(await original.count(), 0);
  assert.equal(await page.locator('.reply').count(), 0);
  assert.equal(await page.getByLabel('Let the model use tools').count(), 0);
  assert.equal(await page.getByLabel('Let the model think first').count(), 0);
  assert.equal(await page.getByRole('button', { name: 'Attach…' }).count(), 0);
  assert.equal(await page.getByLabel(/Longest reply/).getAttribute('max'), '65535');
  const code = 'fn main() { println!("こんにちは"); }';
  reply = ['# Output', '', '**Check** the `result`:', '', '```rust', code, '```', '',
    '| Lang | Script |', '| ---- | ----- |', '| 日本語 | 漢字 |', '',
    '![remote](https://example.invalid/p.png)', '<img src=x onerror=alert(1)>', '',
    '[link](javascript:void(0))', '', '```text', 'unfinished'].join('\n');
  await message.fill('one');
  await send.click();
  await stop.waitFor({ state: 'hidden' });
  assert.equal(chat.tools, undefined);
  assert.equal(chat.messages.filter(m => m.role === 'user').length, 1);
  const answer = page.locator('.reply');
  await answer.locator('table').waitFor();
  assert.equal(await answer.locator('td').last().innerText(), '漢字');
  assert.equal(await answer.locator('strong').innerText(), 'Check');
  assert.equal(await answer.locator('img, a, script').count(), 0);
  assert.equal(await answer.locator('pre').last().innerText(), 'unfinished');
  await page.getByRole('button', { name: 'Copy code' }).first().click();
  assert.equal(await page.evaluate(() => window.copied), code);
  await page.getByRole('button', { name: 'Plain text', exact: true }).click();
  assert.equal(await answer.textContent(), reply);
  await page.getByRole('button', { name: 'Formatted', exact: true }).click();
  await answer.locator('table').waitFor();
  await page.getByRole('button', { name: 'Copy reply' }).click();
  assert.equal(await page.evaluate(() => window.copied), reply);
  reply = 'A short reply.';
  await page.getByText('Sampling and output', { exact: true }).click();
  await page.getByLabel('Reply format').selectOption('json_object');
  await page.getByLabel('Min-p').fill('0.05');
  await chatModel.selectOption('fermi');
  await page.getByText('Managed by the local Fermion service').waitFor();
  assert.equal(await page.getByLabel('Reply format').count(), 0);
  assert.equal(await page.getByLabel('Min-p').count(), 0);
  assert.equal(await page.getByRole('button', { name: 'Attach…' }).count(), 0);
  await page.getByLabel('Let the model think first').check();
  await page.getByLabel('Reasoning effort').selectOption('high');
  await page.getByLabel('Thinking tokens').fill('128');
  await message.fill('try');
  await send.click();
  await stop.waitFor({ state: 'hidden' });
  assert.equal(chat.response_format, undefined);
  assert.equal(chat.min_p, undefined);
  assert.equal(chat.enable_thinking, true);
  assert.equal(chat.thinking_budget, 128);
  assert.equal(chat.reasoning_effort, 'high');
  assert.ok(chat.tools.length);
  await chatModel.selectOption('local');

  for (const width of [320, 375]) {
    await page.setViewportSize({ width, height: 800 });
    const panel = page.getByRole('button', { name: /Model and settings/ });
    assert.equal(await panel.getAttribute('aria-expanded'), 'false');
    assert.equal(await page.evaluate(() => document.body.scrollWidth - innerWidth), 0);
    assert.ok((await page.getByLabel('Message', { exact: true }).boundingBox()).y < 750);
    await panel.click();
    await page.getByRole('combobox', { name: 'Chat model' }).waitFor();
    await panel.click();
  }
  await page.setViewportSize({ width: 1280, height: 800 });
  const find = page.getByRole('combobox', { name: 'Search tools and models' });
  const hits = page.getByRole('listbox', { name: 'Matches' });
  await page.keyboard.press('Control+k');
  await find.fill('api keys');
  assert.equal(await hits.getByRole('option').count(), 0);
  await find.fill('worker upscale');
  await hits.getByText('remote', { exact: true }).waitFor();
  await find.fill('studio');
  assert.equal(await hits.getByRole('option').count(), 3);
  await find.press('ArrowDown');
  assert.equal(await find.getAttribute('aria-activedescendant'), 'finder-item-1');
  await find.fill('zonos3 voice cloning');
  await find.press('Enter');
  await page.getByText(/Capabilities estimated/).waitFor();
  assert.equal(await page.getByRole('combobox', { name: 'Text-to-speech model' }).inputValue(), 'studio');
  await page.getByRole('button', { name: 'Transcribe', exact: true }).click();
  assert.equal(await page.getByRole('combobox', { name: 'Speech or emotion model' }).inputValue(), 'studio');
  await page.getByRole('button', { name: 'Find tools and models' }).click();
  await find.press('Escape');
  await find.waitFor({ state: 'hidden' });
  await page.getByRole('button', { name: /Appearance is system/ }).click();
  await page.getByRole('button', { name: /Appearance is light/ }).click();
  assert.equal(await page.locator('html').getAttribute('data-appearance'), 'dark');

  admin = true;
  await page.goto(url + '?mode=status');
  await page.getByText('Session cache', { exact: true }).waitFor();
  await page.getByText(/CPU fallbacks since startup · 2/).waitFor();
  await page.getByText('A slower kernel is active').waitFor();
  await page.getByText(/25% of prompt tokens reused · 3 of 9 inputs/).waitFor();
  await page.getByText('50 tokens restored in 0.25 s').waitFor();
  await page.getByText('Self-check skipped · streamed weights').waitFor();
  await page.getByText('CPU fallback · KV cache').waitFor();
  for (const width of [320, 375, 768, 1280]) {
    await page.setViewportSize({ width, height: 820 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0, 'Status page overflow at ' + width);
  }
  await page.goto(url + '?mode=keys');
  await page.getByText('sample', { exact: true }).waitFor();
  assert.equal(await page.locator('html').getAttribute('data-appearance'), 'dark');
  await page.getByRole('button', { name: /Appearance is dark/ }).click();
  for (const width of [320, 360, 375, 768, 1120, 1150, 1280]) {
    await page.setViewportSize({ width, height: 820 });
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    assert.equal(overflow, 0, 'Keys page overflow at ' + width);
  }
  await page.goto(url + '?mode=models');
  const compare = page.getByRole('dialog', { name: 'Compare models' });
  await page.getByRole('button', { name: 'Compare models' }).click();
  await compare.getByLabel('Model A').selectOption('org/large');
  await compare.getByLabel('Model B').selectOption('AtomicChat/MiniCPM-o-5_5-Uncensored-GGUF');
  await compare.getByText('Streams slowly').waitFor();
  await compare.getByText('thinking', { exact: true }).waitFor();
  await compare.getByText('tools', { exact: true }).waitFor();
  await compare.getByLabel('Precision A').selectOption('--quant q4');
  await compare.getByText('~91.4 tok/s').waitFor();
  assert.equal(await compare.getByText('Fits on GPU').count(), 2);
  await compare.getByRole('button', { name: 'Compare another precision' }).click();
  await compare.getByText(/Both use the same checkpoint.*13 GB less memory.*100% higher decode rate/).waitFor();
  assert.equal(await compare.getByLabel('Precision B').inputValue(), 'bf16');
  await compare.getByLabel('Filter comparison choices').fill('neutrino');
  assert.equal(await compare.getByLabel('Model A').inputValue(), 'org/large');
  await compare.getByLabel('Model B').selectOption('FermionResearch/Neutrino-2');
  assert.equal(await compare.getByRole('button', { name: 'Set up B…' }).count(), 0);
  for (const width of [320, 375, 768, 1280]) {
    await page.setViewportSize({ width, height: 800 });
    assert.equal(await compare.evaluate(el => el.scrollWidth - el.clientWidth), 0);
  }
  assert.equal(load, undefined);
  await compare.getByRole('button', { name: 'Set up A…' }).click();
  const selected = page.getByRole('dialog', { name: 'org/large' });
  await selected.getByText(/Selected --quant q4/).waitFor();
  assert.equal(await selected.getByRole('radio', { name: /q4/ }).isChecked(), true);
  await selected.getByRole('button', { name: 'Close' }).click();
  assert.equal(load, undefined);
  const groups = page.getByRole('group', { name: 'Kind of model' });
  for (const category of ['Speech to text', 'Text to speech', 'Audio', 'Chat']) {
    await groups.getByRole('button', { name: category + (category === 'Chat' ? ' 3' : ' 1'), exact: true }).click();
    await page.getByText('ZONOS3-Small', { exact: true }).waitFor();
    await page.locator('table.catalog').getByText('sound generation', { exact: true }).waitFor();
  }
  await groups.getByRole('button', { name: 'All 6', exact: true }).click();
  const filters = page.getByRole('group', { name: 'Abilities (all of those picked)' });
  await page.getByRole('button', { name: 'Filters', exact: true }).click();
  await filters.getByRole('button', { name: 'thinking' }).click();
  await page.getByRole('button', { name: 'Set up org/large' }).waitFor();
  const none = page.getByText('No single version matches all the selected filters.');
  await filters.getByRole('button', { name: 'tools' }).click();
  await none.waitFor();
  await filters.getByRole('button', { name: 'tools' }).click();
  await page.getByLabel('Search the catalog').fill('GGUF');
  await none.waitFor();
  await page.getByLabel('Search the catalog').fill('');
  await page.getByLabel('Fits this computer').check();
  await none.waitFor();
  await page.getByRole('button', { name: 'Clear filters' }).click();
  await page.getByLabel('Default execution').selectOption('mixed');
  await page.getByRole('button', { name: 'Set up org/large' }).click();
  const setup = page.getByRole('dialog');
  await setup.getByText('Performance and memory', { exact: true }).click();
  await setup.getByLabel('Concurrent sessions').fill('16');
  await setup.getByText(/Up to 8 simultaneous decode rows/).waitFor();
  await setup.getByLabel('Decode batch limit').fill('16');
  await setup.getByText(/Up to 16 simultaneous decode rows/).waitFor();
  await setup.getByLabel('KV cache').selectOption('f16');
  await setup.getByLabel('Weight streaming').selectOption('on');
  await setup.getByLabel('Expert cache').fill('512');
  await setup.getByLabel('Shared prompts').fill('0.5');
  const loadButton = setup.getByRole('button', { name: 'Load', exact: true });
  await setup.getByLabel('Decode time share').fill('96');
  await setup.getByText(/must be between 0 and 95/).waitFor();
  assert.equal(await loadButton.isDisabled(), true);
  await setup.getByLabel('Decode time share').fill('85');
  await setup.getByText('Drafts and verification', { exact: true }).click();
  await setup.getByLabel('Speculative decoding').selectOption('file');
  await setup.getByText(/Enter a draft checkpoint/).waitFor();
  assert.ok(await loadButton.isDisabled());
  await setup.getByLabel('Draft checkpoint', { exact: true }).fill('org/DSpark');
  await setup.getByLabel('DSpark device').selectOption('cpu');
  await setup.getByLabel('Draft length').fill('4');
  await setup.getByRole('combobox', { name: 'Verification', exact: true }).selectOption('off');
  await setup.getByRole('combobox', { name: 'Prompt lookup', exact: true }).selectOption('on');
  await setup.getByLabel('Lookup length').fill('15');
  await setup.getByText(/Lookup length must be between/).waitFor();
  await setup.getByLabel('Lookup length').fill('8');
  await setup.getByText('Prompt reuse', { exact: true }).click();
  await setup.getByLabel('Reuse policy').selectOption('any');
  await setup.getByLabel('Prompt checkpoints').fill('0');
  await setup.getByLabel('Disk prompt cache').selectOption('dir');
  assert.ok(await loadButton.isDisabled());
  await setup.getByLabel('Private cache directory').fill('/opt/cache');
  await setup.getByLabel('Disk cache limit').fill('2');
  await setup.getByText('Weight mapping and vision', { exact: true }).click();
  await setup.getByLabel('Vision projector').selectOption('none');
  await setup.getByLabel('Predict next experts').selectOption('on');
  await setup.getByLabel('Read-ahead').fill('256');
  await setup.getByLabel('Weight mapping').selectOption('on');
  await setup.getByLabel('Weight pages').selectOption('on');
  await setup.getByText('Name and options').click();
  await setup.getByLabel('Name clients use').fill('wide');
  await setup.getByLabel('Model options').fill('parallel=2');
  await setup.getByText(/Set parallel in one place/).waitFor();
  await setup.getByLabel('Model options').fill('think=1');
  await page.setViewportSize({ width: 320, height: 800 });
  assert.equal(await setup.evaluate(el => el.scrollWidth - el.clientWidth), 0);
  await Promise.all([page.waitForResponse('**/api/web/models/load'), loadButton.click()]);
  assert.deepEqual(load, { model: 'org/large', id: 'wide', options: {
    parallel: '16', max_batch: '16', kv_cache: 'f16', stream: 'on', expert_cache_mb: '512', prompt_share: '0.5', decode_share: '85', think: '1',
    draft: 'org/DSpark', draft_device: 'cpu', draft_tokens: '4', fast_verify: 'off', lookup: 'on', lookup_tokens: '8',
    prompt_reuse: 'any', prompt_checkpoints: '0', prompt_cache: '/opt/cache', prompt_cache_gb: '2', mmproj: 'none', expert_predict: 'on', prefetch_mb: '256', mmap: 'on', preload: 'on',
  } });
  await setup.getByRole('button', { name: 'Close' }).click();
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.getByLabel('Availability').selectOption('downloaded');
  await none.waitFor();
  await page.getByLabel('Default execution').selectOption('gpu');
  await page.getByLabel('Search the catalog').fill('minicpm');
  await page.getByRole('button', { name: 'Open local in Chat' }).click();
  await message.fill('local draft');
  const length = await page.evaluate(() => history.length);
  await page.getByRole('link', { name: 'Chat', exact: true }).click();
  assert.equal(await page.evaluate(() => history.length), length);
  await page.keyboard.press('Control+k');
  await find.waitFor();
  await page.goBack();
  await find.waitFor({ state: 'hidden' });
  await page.getByRole('button', { name: 'Open local in Chat' }).waitFor();
  assert.equal(await page.getByLabel('Search the catalog').inputValue(), 'minicpm');
  assert.equal(await page.getByLabel('Default execution').inputValue(), 'gpu');
  assert.equal(await page.getByLabel('Availability').inputValue(), 'downloaded');
  assert.equal(new URL(page.url()).search, '?mode=models');
  await page.goForward();
  await message.waitFor();
  assert.equal(await message.inputValue(), 'local draft');
  assert.equal(new URL(page.url()).search, '?mode=chat');
  await page.goBack();
  await page.getByRole('button', { name: 'Open local in Chat' }).waitFor();
  await page.getByRole('button', { name: 'Clear filters' }).click();
  await page.getByRole('button', { name: 'Open sky in Computer use' }).waitFor();
  await page.getByRole('button', { name: 'SkyCUA-27B', exact: true }).click();
  await page.getByText('oxinfer web --model sky=Accio-Lab/SkyCUA-27B --skycua-port 8000').waitFor();
  await page.getByRole('button', { name: 'Local CLI' }).click();
  const music = page.getByTestId('music-cli');
  assert.match(await music.innerText(), /oxinfer music --model inclusionAI\/GroovaMusic/);
  await page.evaluate(() => Object.defineProperty(navigator, 'clipboard', { value: { writeText: text => { window.copied = text; } } }));
  await music.getByRole('button', { name: 'Copy command' }).click();
  assert.equal(await page.evaluate(() => window.copied), 'oxinfer music --model inclusionAI/GroovaMusic --input request.json -o song.wav');
  await page.getByRole('button', { name: 'Fermion setup' }).click();
  await page.getByRole('button', { name: 'Copy Fermion setup command' }).click();
  assert.equal(await page.evaluate(() => window.copied), 'oxinfer web --model n=FermionResearch/Neutrino-2 --fermion-port 8000');
  await page.getByRole('button', { name: 'Joi setup' }).click();
  const port = page.getByLabel('Joi port');
  await port.fill('65536');
  assert.equal(await page.getByRole('button', { name: 'Copy Joi setup command' }).count(), 0);
  await port.fill('9090');
  await page.getByText('python run.py serve --port 9090').waitFor();
  await page.getByRole('button', { name: 'Copy Joi setup command' }).click();
  assert.equal(await page.evaluate(() => window.copied), 'oxinfer web --model avatar=tencent/Joi-C1-Avatar --joi-port 9090');
  await page.setViewportSize({ width: 320, height: 800 });
  assert.equal(await page.evaluate(() => document.body.scrollWidth - innerWidth), 0);
  await page.getByRole('combobox', { name: 'Kind of model' }).selectOption('vision');
  await page.getByRole('button', { name: 'Open local in Chat' }).waitFor();
  await page.getByRole('button', { name: /Hardware and models/ }).click();
  assert.equal(await page.evaluate(() => document.body.scrollWidth - innerWidth), 0);
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.getByRole('button', { name: 'Use for computer use' }).click();
  await page.getByRole('heading', { name: 'Propose the next step' }).waitFor();
  assert.equal(await page.getByRole('combobox', { name: 'Computer use model' }).inputValue(), 'sky');
  assert.equal(await page.getByRole('button', { name: 'Load now' }).count(), 0);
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
    console.log('Restricted deep links and mobile API key list passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}

main().catch((e) => { console.error(e); process.exitCode = 1; });
