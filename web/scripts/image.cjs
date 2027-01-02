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
  const layers = { ...sd, id: 'layers', capabilities: ['layer-decomposition'] };
  const [source, top] = await page.evaluate(() => {
    const c = document.createElement('canvas');
    c.width = 320;
    c.height = 192;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#25655a';
    ctx.fillRect(0, 0, c.width, c.height);
    const bottom = c.toDataURL().split(',')[1];
    ctx.fillStyle = '#d22f45';
    ctx.fillRect(0, 0, c.width, c.height);
    return [bottom, c.toDataURL().split(',')[1]];
  });
  await page.route(/\/(api|v1)\//, async route => {
    const req = route.request(), { pathname } = new URL(req.url());
    if (pathname === '/api/web/info') return route.fulfill({ json: { oxinfer: true } });
    if (pathname === '/api/web/status') return route.fulfill({ json: { role: 'user', models: [sd, layers], downloads: [] } });
    if (pathname === '/v1/images/edits') {
      edits.push(await new Response(req.postDataBuffer(), { headers: { 'content-type': req.headers()['content-type'] } }).formData());
      if (edits.at(-1).get('model') === layers.id) {
        const rows = [top, source].map((b64_json, i) => ({
          type: 'image_edit.completed', layer_index: 1 - i, layers: 2,
          layer_order: 'back_to_front', seed: 12, b64_json,
        }));
        return route.fulfill({ contentType: 'text/event-stream', body: rows.map(r => 'data: ' + JSON.stringify(r) + '\n\n').join('') });
      }
      const rows = Array.from({ length: Number(edits.at(-1).get('n') || 1) }, (_, i) => ({
        type: 'image_edit.completed', image_index: i, b64_json: source, seed: i + 24,
      }));
      return route.fulfill({ contentType: 'text/event-stream', body: rows.map(r => 'data: ' + JSON.stringify(r) + '\n\n').join('') });
    }
    errors.push(pathname);
    return route.fulfill({ json: {} });
  });
  const button = name => page.getByRole('button', { name, exact: true });
  await page.goto(url + '?mode=image');
  // Oversized inputs are resized and encoded once into an immutable PNG.
  const jpeg = await page.evaluate(() => {
    const c = document.createElement('canvas');
    c.width = 1536;
    c.height = 960;
    return c.toDataURL('image/jpeg').split(',')[1];
  });
  await page.locator('input[type=file]').first().setInputFiles({
    name: 'large.jpg', mimeType: 'image/jpeg', buffer: Buffer.from(jpeg, 'base64'),
  });
  const resized = page.getByAltText('Input image, 1024×640');
  const preview = await resized.getAttribute('src');
  assert.match(preview, /^blob:/);
  assert.equal(await resized.evaluate(async img => (await fetch(img.src)).headers.get('content-type')), 'image/png');
  await page.locator('input[type=file]').first().setInputFiles({
    name: 'input.png', mimeType: 'image/png', buffer: Buffer.from(source, 'base64'),
  });
  await page.getByLabel('Image description').fill('test');
  assert(await button('Edit').isDisabled());
  await button('Draw mask').click();
  assert(await page.evaluate(url => fetch(url).then(() => false, () => true), preview), 'revoke replaced previews');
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
  assert.match(urlBefore, /^blob:/);
  const originalMask = Buffer.from(await applied.evaluate(async img => Array.from(new Uint8Array(await (await fetch(img.src)).arrayBuffer()))));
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
  assert.deepEqual(Buffer.from(await edits[0].get('mask').arrayBuffer()), originalMask);
  assert.deepEqual(Buffer.from(await edits[0].get('image').arrayBuffer()), Buffer.from(source, 'base64'));
  await button('Remove mask').click();
  assert(await page.evaluate(url => fetch(url).then(() => false, () => true), urlBefore), 'revoke discarded previews');
  assert(await button('Edit').isDisabled());
  await page.getByLabel('Image description').fill('Keep my draft');
  await Promise.all([page.waitForResponse('**/v1/images/edits'), button('Run again').click()]);
  assert.equal(edits[1].get('prompt'), 'test');
  assert.equal(edits[1].get('seed'), edits[0].get('seed'));
  assert.deepEqual(Buffer.from(await edits[1].get('mask').arrayBuffer()), originalMask);
  assert.equal(await page.getByLabel('Image description').inputValue(), 'Keep my draft');
  assert.equal(await button('Remove mask').count(), 0);
  // Byte-identical batch members can have different seeds and positions.
  await button('Draw mask').click();
  await layer.tap();
  await button('Apply mask').click();
  await dialog.waitFor({ state: 'hidden' });
  await button('Refine mask').waitFor();
  await page.getByLabel('Image count').fill('2');
  await button('Edit').click();
  await button('Image 2').click();
  assert.equal(await button('Image 1').getAttribute('aria-pressed'), 'false');
  await page.getByText('Seed 25', { exact: true }).waitFor();
  // A decomposition can be adjusted and re-used locally without inference.
  await page.locator('aside select').first().selectOption('layers');
  await page.getByLabel('Layers', { exact: true }).fill('2');
  await button('Separate layers').click();
  const panel = page.getByRole('region', { name: 'Image layers' });
  await panel.waitFor();
  assert.equal(edits[3].get('layers'), '2');
  const order = () => panel.locator('.layers img').evaluateAll(images => images.map(im => im.alt));
  assert.deepEqual(await order(), ['Layer 0', 'Layer 1']);
  await button('Move layer 0 forward').click();
  assert.deepEqual(await order(), ['Layer 1', 'Layer 0']);
  const visible = id => panel.getByRole('checkbox', { name: 'Layer ' + id, exact: true });
  const opacity = id => panel.getByLabel('Layer ' + id + ' opacity');
  await visible(0).uncheck();
  await visible(1).uncheck();
  assert(await button('Save visible layers as PNG').isDisabled());
  await visible(1).check();
  await opacity(1).press('Home');
  assert(await button('Use visible layers as input').isDisabled());
  await opacity(1).evaluate(el => { el.value = '50'; el.dispatchEvent(new Event('input')); });
  const [flat] = await Promise.all([page.waitForEvent('download'), button('Save visible layers as PNG').click()]);
  assert.equal(flat.suggestedFilename(), 'oxinfer-12-combined.png');
  await button('Use visible layers as input').click();
  const input = page.locator('img[alt^="Input image"]');
  const selected = await input.evaluate(async img => {
    await img.decode();
    const ctx = document.createElement('canvas').getContext('2d');
    ctx.drawImage(img, 0, 0);
    return Array.from(ctx.getImageData(0, 0, 1, 1).data);
  });
  assert(Math.abs(selected[0] - 210) <= 2 && Math.abs(selected[3] - 128) <= 1, 'only the half-transparent red layer remains');
  await button('Reset layers').click();
  assert.deepEqual(await order(), ['Layer 0', 'Layer 1']);
  assert(await visible(0).isChecked());
  assert.equal(await opacity(1).inputValue(), '100');
  assert.equal(edits.length, 4);
  await page.setViewportSize({ width: 340, height: 720 });
  assert(await panel.evaluate(el => el.scrollWidth <= el.clientWidth + 1));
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
    console.log('Paint, erase, undo, keyboard, narrow layout, PNG mask requests and layer compositing passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
