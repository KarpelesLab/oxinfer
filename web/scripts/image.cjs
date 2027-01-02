// Browser-only mask editing. Check pixels and the multipart request from
// the native bundle, without loading weights or contacting a live server.
const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright');

async function smoke(page, url) {
  page.setDefaultTimeout(6000);
  const errors = [], edits = [];
  page.on('pageerror', e => errors.push(e.message));
  const sd = { id: 'paint', source: 'paint', kind: 'image', loaded: true, state: 'ready', capabilities: ['inpainting'] };
  const source = await page.evaluate(() => {
    const c = document.createElement('canvas');
    c.width = 320;
    c.height = 192;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#25655a';
    ctx.fillRect(0, 0, c.width, c.height);
    return c.toDataURL().split(',')[1];
  });
  await page.route(/\/(api|v1)\//, async route => {
    const req = route.request(), { pathname } = new URL(req.url());
    if (pathname === '/api/web/info') return route.fulfill({ json: { oxinfer: true } });
    if (pathname === '/api/web/status') return route.fulfill({ json: { role: 'user', models: [sd], downloads: [] } });
    if (pathname === '/v1/images/edits') {
      edits.push(await new Response(req.postDataBuffer(), { headers: { 'content-type': req.headers()['content-type'] } }).formData());
      const reply = { type: 'image_edit.completed', b64_json: source, seed: 24 };
      return route.fulfill({ contentType: 'text/event-stream', body: 'data: ' + JSON.stringify(reply) + '\n\n' });
    }
    errors.push(pathname);
    return route.fulfill({ json: {} });
  });
  const button = name => page.getByRole('button', { name, exact: true });
  await page.goto(url + '?mode=image');
  await page.locator('input[type=file]').first().setInputFiles({
    name: 'input.png', mimeType: 'image/png', buffer: Buffer.from(source, 'base64'),
  });
  await page.getByLabel('Image description').fill('test');
  assert(await button('Edit').isDisabled());
  await button('Draw mask').click();
  const dialog = page.getByRole('dialog', { name: 'Paint a mask' });
  const layer = dialog.locator('canvas');
  const pixel = (x, y) => layer.evaluate((c, [x, y]) => c.getContext('2d').getImageData(x, y, 1, 1).data[3], [x, y]);
  await layer.waitFor();
  assert.equal(await pixel(160, 96), 0);
  const box = await layer.boundingBox();
  await page.mouse.move(box.x + box.width / 4, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 3 / 4, box.y + box.height / 2);
  await page.mouse.up();
  assert.equal(await pixel(160, 96), 255);
  await button('Erase').click();
  await layer.click();
  assert.equal(await pixel(160, 96), 0);
  await button('Undo').click();
  assert.equal(await pixel(160, 96), 255);
  await button('Redo').click();
  assert.equal(await pixel(160, 96), 0);
  await button('Invert').click();
  assert.equal(await pixel(0, 0), 255);
  await button('Clear').click();
  assert.equal(await pixel(0, 0), 0);
  await page.keyboard.press('Control+z');
  assert.equal(await pixel(0, 0), 255);
  await button('Invert').click();
  assert.equal(await pixel(0, 0), 0);
  assert(await button('Redo').isDisabled());
  await button('Paint').click();
  await layer.press('Space');
  assert.equal(await pixel(160, 96), 255);
  await dialog.getByLabel(/Mask only/).check();
  const [mask] = await Promise.all([page.waitForEvent('download'), button('Save mask PNG').click()]);
  assert.equal(mask.suggestedFilename(), 'mask.png');
  await page.setViewportSize({ width: 340, height: 720 });
  assert(await dialog.evaluate(el => el.scrollWidth <= el.clientWidth + 1));
  assert(await dialog.locator('.mask-tools').evaluateAll(bars => bars.every(el => el.scrollHeight <= el.clientHeight + 1)));
  await button('Apply mask').click();
  await dialog.waitFor({ state: 'hidden' });
  await page.setViewportSize({ width: 1280, height: 850 });
  const applied = page.getByAltText('Mask', { exact: true });
  await applied.waitFor();
  const urlBefore = await applied.getAttribute('src');
  const samples = await applied.evaluate(async img => {
    await img.decode();
    const c = document.createElement('canvas');
    c.width = img.naturalWidth;
    c.height = img.naturalHeight;
    const ctx = c.getContext('2d');
    ctx.drawImage(img, 0, 0);
    return [c.width, c.height, ...ctx.getImageData(0, 0, 1, 1).data, ...ctx.getImageData(160, 96, 1, 1).data];
  });
  assert.deepEqual(samples, [320, 192, 0, 0, 0, 255, 255, 255, 255, 255]);
  await button('Refine mask').click();
  await button('Clear').click();
  await button('Undo').click();
  assert.equal(await pixel(160, 96), 255);
  await button('Clear').click();
  await layer.tap();
  assert.equal(await pixel(160, 96), 255);
  await page.keyboard.press('Escape');
  await dialog.waitFor({ state: 'hidden' });
  assert.equal(await applied.getAttribute('src'), urlBefore);
  assert.equal(edits.length, 0);
  await Promise.all([page.waitForResponse('**/v1/images/edits'), button('Edit').click()]);
  assert.equal(edits.length, 1);
  assert.equal(edits[0].get('mask').type, 'image/png');
  assert.deepEqual(Buffer.from(await edits[0].get('mask').arrayBuffer()), Buffer.from(urlBefore.split(',')[1], 'base64'));
  await button('Remove mask').click();
  assert(await button('Edit').isDisabled());
  assert.deepEqual(errors, []);
}

async function main() {
  const { preview } = await import('vite');
  const vite = await preview({ root: path.resolve(__dirname, '..'), mode: 'native', base: '/', preview: { host: '127.0.0.1', port: 0 } });
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    const page = await browser.newPage({ hasTouch: true });
    await smoke(page, vite.resolvedUrls.local[0]);
    console.log('Paint, erase, undo, keyboard, narrow layout and PNG mask requests passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
