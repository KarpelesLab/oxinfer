// Dedicated one-shot chat routes for OCR and SVG. Check ordered file
// references, token settings and the boundary between drawings and text.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

async function smoke(page, base) {
  page.setDefaultTimeout(6000);
  const models = [
    { id: 'scan', kind: 'ocr', capabilities: ['ocr', 'image-input'] },
    { id: 'pages', kind: 'chat', runtime: 'unlimited-ocr', capabilities: ['text', 'image-input'] },
    { id: 'other', kind: 'chat', capabilities: ['text', 'image-input'] },
  ];
  const remote = { id: 'drawing', runtime: 'unlimited-svg', kind: 'chat', capabilities: ['text', 'image-input'],
    usable: true, loaded: [{ name: 'worker' }], state: 'loaded', members: [], loading: [], disk: [] };
  const first = '<PAGE><BLOCK>title<LEVEL1>[10, 20, 210, 70]<FORK>A title\n<BLOCK>text[60,100,940,650]<FORK>First page';
  const second = '<PAGE><BLOCK>table[350,0,750,1000]<FORK><table><tr><td>你好</td></tr></table>';
  const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="40" viewBox="0 0 100 40"><g id="label"><path fill="#114466" d="M0 0H100V40H0Z"/><text x="10" y="30" fill="white">Label</text></g></svg>';
  const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=', 'base64');
  const large = Buffer.concat([png, Buffer.alloc(1024 * 1024)]);
  const errors = [], requests = [];
  let reply = first + second, finish = 'stop', uploads = 0, hold;
  page.on('pageerror', e => errors.push(e.message));
  await page.route(/\/(api|v1)\//, async route => {
    const req = route.request();
    const { pathname, searchParams } = new URL(req.url());
    const send = json => route.fulfill({ json });
    if (pathname === '/api/web/info') return send({ oxinfer: true, features: { files: true } });
    if (pathname === '/api/web/status') return send({ role: 'user', models, downloads: [], cluster: 1 });
    if (pathname === '/v1/cluster/models') return send({ models: [remote], members: [], downloads: [] });
    if (pathname === '/v1/files') return send({ file_id: 'file-doc', upload_url: '/v1/files/file-doc/upload?signature=put' });
    if (searchParams.has('signature')) {
      assert.equal(req.headers().authorization, undefined);
      if (req.method() === 'PUT') {
        assert.ok(req.postDataBuffer().equals(large));
        uploads++;
        return send({ file_id: 'file-doc', status: 'ready', download_url: '/v1/files/file-doc/content?signature=get' });
      }
      return route.fulfill({ body: png, contentType: 'image/png' });
    }
    if (pathname === '/v1/chat/completions') {
      requests.push(req.postDataJSON());
      if (hold) await hold;
      const data = [reply.slice(0, 10), reply.slice(10)].map(content => ({ choices: [{ delta: { content } }] }));
      data.push({ choices: [{ delta: {}, finish_reason: finish }], usage: { completion_tokens: 43 } });
      return route.fulfill({ contentType: 'text/event-stream', body: data.map(v => 'data: ' + JSON.stringify(v) + '\n\n').join('') });
    }
    errors.push(pathname);
    return send({});
  });
  const label = name => page.getByLabel(name, { exact: true });
  const button = name => page.getByRole('button', { name, exact: true });
  const select = name => page.getByRole('combobox', { name, exact: true });
  const picker = select('OCR model');
  const upload = page.locator('input[type=file]');
  const download = async name => {
    const [file] = await Promise.all([page.waitForEvent('download'), button(name).click()]);
    return fs.readFileSync(await file.path(), 'utf8');
  };
  await page.goto(base + '?mode=ocr');
  await picker.selectOption('pages');
  assert.deepEqual(await picker.locator('option').evaluateAll(opts => opts.map(o => o.value).filter(Boolean)), ['scan', 'pages', 'drawing']);
  await upload.setInputFiles([{ name: 'second.png', mimeType: 'image/png', buffer: png }, { name: 'first.png', mimeType: 'image/png', buffer: large }]);
  await button('Move page 2 up').click();
  assert.ok(await label('Single page overview only').isDisabled());
  await button('Read document').click();
  const text = label('Document text');
  await text.waitFor();
  assert.equal(await text.inputValue(), 'A title\nFirst page');
  assert.equal(uploads, 1);
  assert.equal(requests[0].max_tokens, 16000);
  assert.equal(requests[0].temperature, 0);
  assert.deepEqual(requests[0].messages, [{ role: 'user', content: [
    { type: 'image_url', file_id: 'file-doc' },
    { type: 'image_url', image_url: { url: 'data:image/png;base64,' + png.toString('base64') } },
    { type: 'text', text: 'Multi page parsing.' },
  ] }]);
  await page.locator('.source span').first().click();
  await select('Output').selectOption('block');
  assert.equal(await text.inputValue(), 'A title');
  await select('Page').selectOption('1');
  assert.equal(await text.inputValue(), '<table><tr><td>你好</td></tr></table>');
  assert.equal(await page.locator('figure table').count(), 0);
  await select('Output').selectOption('raw');
  assert.equal(await text.inputValue(), reply);
  const { pages } = JSON.parse(await download('Save blocks as JSON'));
  assert.deepEqual(pages[0].blocks[0], { label: 'title 1', box: [10, 20, 210, 70], text: 'A title' });
  await page.setViewportSize({ width: 320, height: 780 });
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await page.setViewportSize({ width: 1260, height: 920 });
  await button('Remove page 2').click();
  reply = first;
  finish = 'length';
  await label('Single page overview only').check();
  await label('Maximum tokens').fill('32');
  await button('Read document').click();
  await page.getByText(/reached its token limit/).waitFor();
  assert.equal(uploads, 1);
  assert.equal(requests[1].max_tokens, 32);
  assert.equal(requests[1].messages[0].max_soft_tokens, 273);

  let resume;
  hold = new Promise(resolve => { resume = resolve; });
  await Promise.all([page.waitForRequest('**/v1/chat/completions'), button('Read document').click()]);
  await button('Stop').click();
  resume();
  hold = null;
  await button('Read document').waitFor();
  finish = 'stop';
  reply = svg;
  await picker.selectOption('drawing');
  await select('Use temporary file').selectOption('file-doc');
  await label('Temperature').fill('0.6');
  await button('Redraw as SVG').click();
  const preview = page.getByAltText('Static SVG preview');
  await preview.waitFor();
  await preview.evaluate(img => img.decode());
  assert.equal(await preview.evaluate(img => img.naturalWidth), 100);
  assert.equal(await page.locator('figure svg').count(), 0);
  assert.equal(await download('Save SVG'), svg);
  assert.equal(requests.at(-1).temperature, .6);
  assert.equal(requests.at(-1).max_tokens, 30000);
  assert.deepEqual(requests.at(-1).messages, [{ role: 'user', content: [
    { type: 'image_url', file_id: 'file-doc' }, { type: 'text', text: 'SVG:' },
  ] }]);

  for (const unsupported of ['<script>1</script>', '<path onclick="return"/>', '<image href="#label"/>',
    '<rect fill="url(#label)"/>', '<style>.a{color:red}</style>', '<foreignObject/>']) {
    reply = svg.replace('</svg>', unsupported + '</svg>');
    await Promise.all([page.waitForResponse('**/v1/chat/completions'), button('Redraw as SVG').click()]);
    await page.getByText(/outside the static preview/).waitFor();
    assert.equal(await label('Original reply').inputValue(), reply);
    assert.equal(await button('Save SVG').count(), 0);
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
    console.log('Document OCR, page order, file references, cancellation, static SVG and text fallback passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
