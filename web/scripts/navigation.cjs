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
  let chat;
  const cluster = new Promise((resolve) => { release = resolve; });
  await page.route(/\/(api|v1)\//, async (route) => {
    const pathname = new URL(route.request().url()).pathname;
    const send = (json) => route.fulfill({ json });
    if (pathname === '/api/web/info') return send({ oxinfer: true });
    if (pathname === '/api/web/status') {
      return send({ role: admin ? 'admin' : 'user', admin, models: [
        { id: 'local', source: 'AtomicChat/MiniCPM-o-5_5-Uncensored-GGUF', kind: 'chat', loaded: true },
        { id: 'sky', source: 'Accio-Lab/SkyCUA-27B', kind: 'computer-use', runtime: 'skycua', loaded: false },
      ], downloads: [], cluster: admin ? 0 : 1 });
    }
    if (pathname === '/v1/cluster/models') {
      await cluster;
      return send({ members: [], models: [] });
    }
    if (pathname === '/v1/chat/completions') {
      chat = route.request().postDataJSON();
      return route.fulfill({ contentType: 'text/event-stream', body: 'data: [DONE]\n\n' });
    }
    if (!admin) errors.push(pathname);
    if (pathname === '/api/web/cache') return send({ entries: [] });
    if (pathname === '/api/web/catalog') return send({
      calibrated: true,
      models: [{
        model: 'Zyphra/ZONOS3-Small:Q4_0', family: 'zonos3-small', family_name: 'ZONOS3-Small',
        kind: 'text-to-speech', params_b: 61, download_gb: 38.736, servable: true,
        capabilities: ['text-to-speech', 'text-to-audio', 'speech-to-text', 'text'], variants: [{ runs_on: 'cpu' }],
      }, {
        model: 'inclusionAI/GroovaMusic', family: 'groovamusic', family_name: 'GroovaMusic',
        kind: 'music', params_b: 3.095, download_gb: 12.393, servable: false,
        capabilities: ['text-to-music'], variants: [{ runs_on: 'catalog-only' }],
      }, {
        model: 'Accio-Lab/SkyCUA-27B', family_name: 'SkyCUA-27B',
        kind: 'computer-use', params_b: 28.5, download_gb: 57, servable: false,
        capabilities: ['computer-use', 'image-input'], variants: [{ runs_on: 'catalog-only' }],
      }],
    });
    if (pathname === '/v1/keys') return send({ data: [{ name: 'sample', id: '0123456789ab', role: 'user' }] });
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
  }
  assert.deepEqual(errors, []);

  // The source identifies a model listed under an alias. The detail
  // option belongs to the turn so replaying history keeps its crops.
  await page.locator('input[type=file]').setInputFiles({ name: 'test.png', mimeType: 'image/png', buffer: Buffer.from('test') });
  await page.getByLabel('Include detail crops').check();
  await page.getByRole('button', { name: 'Send', exact: true }).click();
  await page.getByRole('button', { name: 'Stop', exact: true }).waitFor({ state: 'hidden' });
  assert.equal(chat.model, 'local');
  assert.equal(chat.messages.at(-1).pan_and_scan, true);
  assert.equal(chat.messages.at(-1).content[0].type, 'image_url');

  admin = true;
  await page.goto(url + '?mode=keys');
  await page.getByText('sample', { exact: true }).waitFor();
  for (const width of [320, 360, 1280]) {
    await page.setViewportSize({ width, height: 820 });
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    assert.equal(overflow, 0, 'Keys page overflow at ' + width);
  }
  await page.goto(url + '?mode=models');
  const groups = page.getByRole('group', { name: 'Kind of model' });
  for (const category of ['Speech to text', 'Text to speech', 'Audio', 'Chat']) {
    await groups.getByRole('button', { name: category + ' 1', exact: true }).click();
    await page.getByText('ZONOS3-Small', { exact: true }).waitFor();
    await page.locator('table.catalog').getByText('sound generation', { exact: true }).waitFor();
  }
  await groups.getByRole('button', { name: 'All 3', exact: true }).click();
  await page.getByRole('button', { name: 'Service setup' }).click();
  await page.getByText('oxinfer web --model sky=Accio-Lab/SkyCUA-27B --skycua-port 8000').waitFor();
  await page.getByRole('button', { name: 'Local CLI' }).click();
  const music = page.getByTestId('music-cli');
  assert.match(await music.innerText(), /oxinfer music --model inclusionAI\/GroovaMusic/);
  await page.evaluate(() => Object.defineProperty(navigator, 'clipboard', { value: { writeText: text => { window.copied = text; } } }));
  await music.getByRole('button', { name: 'Copy command' }).click();
  assert.equal(await page.evaluate(() => window.copied), 'oxinfer music --model inclusionAI/GroovaMusic --input request.json -o song.wav');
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
