// Check overlapping catalog filters and selecting a specific packaging.
const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright');

const model = (name, capabilities = ['text']) => ({
  model: 'example/' + name, kind: 'chat', family: name.toLowerCase(), family_name: name, packaging: 'BF16', publisher: 'example',
  params_b: 9, download_gb: 12, capabilities, servable: true, variants: [{ label: 'as stored', runs_on: 'gpu', memory_gb: 12 }],
});
const vision = ['text', 'image-input', 'video-input', 'thinking', 'tools'];
const ajax = [
  ['', 'BF16'], ['-GGUF:Q4_K_M', 'GGUF Q4_K_M'], ['-GGUF:Q8_0', 'GGUF Q8_0'],
  ['-MLX-4bit', 'MLX 4-bit'], ['-MLX-8bit', 'MLX 8-bit'], ['-GPTQ-Int4', 'GPTQ Int4'],
].map(([suffix, packaging], i) => ({
  ...model('Ajax-9B', vision), packaging, publisher: 'pewdsiepie', model: 'pewdsiepie/Ajax-9B' + suffix,
  note: 'Ajax-9B by PewDiePie.', family_pick: i === 1,
}));
const models = [
  ...ajax, model('Qwen3.5-9B', vision), model('Text'), model('Audio', ['text', 'audio-input']),
  model('Rank', ['rerank']), model('Decide', ['decisions', 'image-input']),
  { ...model('Paint', ['text-to-image', 'image-input']), kind: 'image' },
];

async function smoke(page, url) {
  page.setDefaultTimeout(6000);
  const errors = [], plans = [], loads = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.route(/\/(api|v1)\//, async route => {
    const req = route.request();
    const { pathname } = new URL(req.url());
    const send = json => route.fulfill({ json });
    if (pathname === '/api/web/info') return send({ oxinfer: true });
    if (pathname === '/api/web/status') return send({ role: 'admin', admin: true, models: [], downloads: [] });
    if (pathname === '/api/web/catalog') return send({ calibrated: true, hardware: { memory_gb: 16 }, models });
    if (pathname === '/api/web/cache') return send({ entries: [] });
    if (pathname === '/api/web/plan') {
      plans.push(req.postDataJSON().model);
      return send({ missing: 0, files: [], total: 12e9, free: 1e11, fits: true });
    }
    if (pathname === '/api/web/models/load') {
      const { model } = req.postDataJSON();
      loads.push(model);
      return send({ id: model });
    }
    if (req.method() !== 'GET') errors.push(pathname);
    return send({});
  });
  const button = name => page.getByRole('button', { name, exact: true });
  const rows = page.locator('table.catalog tbody');
  const row = rows.filter({ has: button('Ajax-9B') });
  const search = page.getByLabel('Search the catalog');
  const group = page.getByRole('group', { name: 'Kind of model' });
  const only = page.getByLabel('Text input only');
  await page.goto(url + '?mode=models');
  for (const name of ['All 7', 'Chat 4', 'Vision 2']) {
    await group.getByRole('button', { name, exact: true }).click();
    assert.equal(await rows.count(), Number(name.split(' ')[1]));
    await row.getByText('Chat', { exact: true }).waitFor();
    await row.getByText('vision', { exact: true }).waitFor();
    await row.getByText(/6 versions/).waitFor();
    await button('Set up ' + ajax[1].model).waitFor();
  }
  await group.getByRole('button', { name: 'Chat 4' }).click();
  await only.check();
  assert.equal(await rows.count(), 1);
  await button('Text').waitFor();
  await button('Filters').click();
  const abilities = page.getByRole('group', { name: 'Abilities (all of those picked)' });
  await abilities.getByRole('button', { name: 'vision' }).click();
  assert.equal(await only.isChecked(), false);
  assert.equal(await rows.count(), 2);
  await only.check();
  assert.equal(await rows.count(), 1);
  await group.getByRole('button', { name: 'Vision 2' }).click();
  assert.equal(await rows.count(), 2);
  assert.equal(await only.count(), 0);
  await search.fill('PewDiePie chat');
  assert.equal(await rows.count(), 1);
  await button('Ajax-9B').click();
  assert.equal(await row.getByRole('radio').count(), 6);
  assert.equal(await row.getByText(/Derivatives/).count(), 0);
  for (const { model } of ajax) {
    await row.getByRole('radio', { name: new RegExp(model + '$') }).check();
    await button('Set up ' + model).waitFor();
  }
  await search.fill('Ajax GGUF Q8_0');
  await button('Set up ' + ajax[2].model).click();
  const dialog = page.getByRole('dialog', { name: ajax[2].model });
  await dialog.getByRole('button', { name: 'Load', exact: true }).click();
  await dialog.getByRole('button', { name: 'Close' }).click();
  assert.deepEqual(plans, [ajax[2].model]);
  assert.deepEqual(loads, plans);
  await page.setViewportSize({ width: 340, height: 800 });
  await search.fill('Ajax');
  const kind = page.getByRole('combobox', { name: 'Kind of model' });
  for (const value of ['chat', 'vision']) {
    await kind.selectOption(value);
    await row.getByText(/6 versions/).waitFor();
    assert.equal(await page.evaluate(() => document.body.scrollWidth - innerWidth), 0);
  }
  await search.fill('Ajax GPTQ');
  await button('Set up ' + ajax[5].model).waitFor();
  assert.deepEqual(errors, []);
}
async function main() {
  const { preview } = await import('vite');
  const vite = await preview({ root: path.resolve(__dirname, '..'), mode: 'native', base: '/', preview: { host: '127.0.0.1', port: 0 } });
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    await smoke(await browser.newPage(), vite.resolvedUrls.local[0]);
    console.log('Chat and vision catalogs, Ajax packaging search and setup passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
