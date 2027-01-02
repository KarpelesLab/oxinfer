// Native image jobs use the same temporary file IDs as ordinary results.
const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright');
const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=', 'base64');

async function smoke(page, base) {
  page.setDefaultTimeout(6000);
  const model = { id: 'sd', kind: 'image', loaded: true, source: 'sd1', capabilities: ['text-to-image', 'image-to-image'], lora_ids: ['ink'] };
  const models = [model, { ...model, id: 'other' }];
  const errors = [], requests = [], refreshed = [], downloads = [], records = new Map();
  const jobId = n => 'job_' + 'a'.repeat(32) + '_' + String(n).padStart(32, '0');
  const hook = 'https://example.org/notify?token=private';
  const file = n => ({
    file_id: 'file-' + n, download_url: '/v1/files/file-' + n + '/content?signature=download',
    status: 'ready', expires_at: Math.floor(Date.now() / 1000) + 300, content_type: 'image/png', bytes: png.length,
  });
  const image = n => ({ ...file(n), size: '1x1', seed_str: String(18446744073709551615n - BigInt(n)), node: 'worker', steps: 5, step_unit: 'denoising' });
  function finish(n, ...data) {
    Object.assign(records.get(jobId(n)), { status: 'completed', result: { data }, elapsed_ms: 75000 });
  }
  page.on('pageerror', e => errors.push(e.message));
  await page.route(/\/(api|v1)\//, async route => {
    const req = route.request();
    const { pathname, searchParams } = new URL(req.url());
    const send = (json, status = 200) => route.fulfill({ json, status });
    const auth = req.headers().authorization;
    if (searchParams.has('signature')) {
      if (auth || searchParams.get('signature') !== 'download') errors.push('unexpected signed request');
      downloads.push(pathname);
      return route.fulfill({ contentType: 'image/png', body: png, headers: { 'cache-control': 'no-store' } });
    }
    if (pathname === '/api/web/info') return send({ oxinfer: true, features: { files: true } });
    if (auth !== 'Bearer tester') errors.push('missing key on ' + pathname);
    if (pathname === '/api/web/status') return send({ role: 'user', models, downloads: [] });
    if (pathname.startsWith('/v1/files/file-')) {
      const n = pathname.split('-').at(-1);
      refreshed.push(n);
      return send(file(n));
    }
    if (pathname.startsWith('/v1/images/')) {
      const body = pathname.endsWith('edits') ? Object.fromEntries(await new Response(req.postDataBuffer(),
        { headers: { 'content-type': req.headers()['content-type'] } }).formData()) : req.postDataJSON();
      if (body.callback_url?.endsWith('/bad')) return send({ error: { message: 'Invalid ' + body.callback_url } }, 400);
      requests.push(body);
      const id = jobId(requests.length);
      const record = { id, object: 'job', model: body.model, status: 'queued', status_url: '/v1/jobs/' + id };
      if (body.callback_url) record.callback_status = 'pending';
      records.set(id, record);
      return send(record, 202);
    }
    if (pathname.startsWith('/v1/jobs/')) {
      const [, , , id, action] = pathname.split('/');
      const row = records.get(id);
      if (!row) return send({ error: { message: 'Job missing.' } }, 404);
      if (action === 'cancel') {
        assert.equal(req.method(), 'POST');
        row.status = 'in_progress';
      }
      if (req.method() === 'DELETE') {
        records.delete(id);
        return send({ id, deleted: true });
      }
      return send(row);
    }
    errors.push(pathname);
    return send({});
  });

  const label = name => page.getByLabel(name, { exact: true });
  const button = name => page.getByRole('button', { name, exact: true });
  const text = name => page.getByText(name, { exact: true });
  const background = label('Run in background');
  const notify = label('Notify a service when this job ends');
  const callback = label('Callback URL (optional)');
  const refresh = button('Refresh job');
  const lookup = label('Image job ID');
  const open = button('Open by ID');
  const result = n => page.locator('.picture[src*="file-' + n + '/content"]');
  await page.goto(base + '?mode=image#key=tester');
  await label('Image description').fill('A winter scene');
  await label('Image count').fill('2');
  await label('Add LoRA').selectOption('ink');
  await background.check();
  await notify.check();
  await callback.fill('http://example.org/hook');
  assert(await button('Generate').isDisabled());
  await callback.fill('https://example.org/bad');
  await button('Generate').click();
  await page.getByText(/Check the callback URL/).waitFor();
  assert.doesNotMatch(await page.locator('main').innerText(), /example\.org/);
  await notify.check();
  await callback.fill(hook);
  await button('Generate').click();
  await text(jobId(1)).waitFor();
  await text('Notification pending').waitFor();
  assert.equal(requests[0].stream, undefined);
  assert.equal(requests[0].file_mode, 'reference');
  assert.equal(requests[0].async, true);
  assert.equal(requests[0].callback_url, hook);
  assert.deepEqual(requests[0].loras, [{ id: 'ink', scale: 1 }]);
  assert.equal(await callback.count(), 0);
  Object.assign(records.get(jobId(1)), { status: 'in_progress', step: 3, steps: 8 });
  await refresh.click();
  await text('Step 3 of 8').waitFor();
  await label('Image description').fill('New draft');
  finish(1, { ...image(1), image_index: 1, n: 2 }, { ...image(0), image_index: 0, n: 2, url_expires_at: 1 });
  await refresh.click();
  await result(0).waitFor();
  records.get(jobId(1)).callback_status = 'failed';
  await text('Notification failed').waitFor();
  assert.deepEqual(refreshed, ['0']);
  await text('On worker').waitFor();
  await text('Seed 18446744073709551615').waitFor();
  await button('Image 2').click();
  await result(1).waitFor();
  await text('1 min 15 s elapsed').waitFor();
  await button('Run batch again').click();
  await text(jobId(2)).waitFor();
  const { callback_url, ...replay } = requests[0];
  assert.deepEqual(requests[1], replay);
  assert.equal(await label('Image description').inputValue(), 'New draft');
  await button('Cancel job').click();
  await text('Cancelling · sd').waitFor();
  assert(await button('Cancelling…').isDisabled());
  records.get(jobId(2)).status = 'cancelled';
  await refresh.click();
  await text('Cancelled · sd').waitFor();
  page.once('dialog', d => d.accept());
  await button('Delete job record').click();
  await text(jobId(1)).waitFor();
  assert(!records.has(jobId(2)));
  await button('Use as input').click();
  await label('Image count').fill('1');
  await notify.check();
  await callback.fill(hook);
  await button('Edit').click();
  await text(jobId(3)).waitFor();
  assert.equal(requests[2].image, 'file-1');
  assert.equal(requests[2].async, 'true');
  assert.equal(requests[2].callback_url, hook);
  assert.equal(requests[2].stream, undefined);
  assert.equal(requests[2].file_mode, 'reference');
  // A late job on a different model must wait for an explicit click.
  await page.getByRole('combobox', { name: 'Image model' }).selectOption('other');
  finish(3, image(2));
  await refresh.click();
  await button('Show result').waitFor();
  await result(1).waitFor();
  await button('Show result').click();
  await result(2).waitFor();
  assert.equal(downloads.filter(p => p === '/v1/files/file-2/content').length, 1, 'avoid a separate image size probe');
  await button('Forget from tab').click();
  assert(records.has(jobId(3)));
  await page.setViewportSize({ width: 340, height: 740 });
  const pane = page.locator('.canvas-pane');
  assert(await pane.evaluate(el => el.scrollWidth <= el.clientWidth + 1));
  assert(await page.locator('.jobs').evaluate(el => el.scrollWidth <= el.clientWidth + 1));
  await page.setViewportSize({ width: 1280, height: 820 });
  await background.uncheck();
  const state = await page.evaluate(() => JSON.stringify([localStorage, sessionStorage, location.href, history.state]));
  assert.doesNotMatch(state, /job_|token=private|signature=download|A winter scene/);
  await page.reload();
  await background.check();
  await lookup.fill('job_../invalid');
  assert(await open.isDisabled());
  await lookup.fill(jobId(1));
  await open.click();
  await result(0).waitFor();
  await button('Image 2').click();
  await result(1).waitFor();
  assert.equal(await button('Run batch again').count(), 0);
  const missing = { file_id: 'file-0', status: 'unavailable', image_index: 0, n: 2 };
  finish(1, missing, { ...image(1), image_index: 1, n: 2 });
  await refresh.click();
  await page.getByText(/1 temporary file is no longer available/).waitFor();
  assert.equal(await button('Image 1').count(), 0);
  await button('Image 2').click();
  await result(1).waitFor();
  finish(1, missing, { ...missing, file_id: 'file-1', image_index: 1 });
  await refresh.click();
  await page.getByText(/These image files have expired/).waitFor();
  await lookup.fill(jobId(2));
  await open.click();
  await page.getByText(/Job not found/).waitFor();
  assert.deepEqual(errors, []);
}

async function main() {
  const { preview } = await import('vite');
  const vite = await preview({ root: path.resolve(__dirname, '..'), mode: 'native', base: '/', preview: { host: '127.0.0.1', port: 0 } });
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    await smoke(await browser.newPage(), vite.resolvedUrls.local[0]);
    console.log('Background image generation, edit, progress, cancellation, replay and retrieval by ID passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
