// Check SD family-specific controls, replay, edits and background metadata.
const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright');

async function smoke(page, base) {
  page.setDefaultTimeout(6500);
  const samplers = ['euler', 'euler_a', 'euler_trailing', 'euler_a_trailing', 'lcm',
    'dpmpp_2m', 'dpmpp_2m_karras', 'dpmpp_2m_sde_karras', 'unipc', 'ddim', 'kdpm2'];
  const sd = (id, family) => ({ id, kind: 'image', loaded: true, state: 'ready', capabilities: ['text-to-image', 'image-to-image', 'inpainting'],
    lora_ids: ['ink'], sd: { family, default_size: family === 'sdxl' ? 1024 : 512, size_multiple: 64, samplers,
      ...(family === 'sd1' ? { hires_fix: true, clip_skip_max: 12 } : {}) } });
  const models = [sd('studio', 'sd1'), sd('other', 'sd2'), sd('large', 'sdxl'),
    { id: 'generic', kind: 'image', loaded: true, capabilities: ['text-to-image'] }];
  const images = await page.evaluate(() => {
    const png = (w, h) => {
      const canvas = document.createElement('canvas');
      canvas.width = w; canvas.height = h;
      canvas.getContext('2d').fillRect(0, 0, w, h);
      return canvas.toDataURL().split(',')[1];
    };
    return { first: png(320, 192), second: png(512, 320) };
  });
  const errors = [], requests = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.route(/\/(api|v1)\//, async route => {
    const req = route.request();
    const { pathname, searchParams } = new URL(req.url());
    const send = (json, status = 200) => route.fulfill({ json, status });
    if (pathname === '/api/web/info') return send({ oxinfer: true, features: { files: true } });
    if (pathname === '/api/web/status') return send({ role: 'user', models, downloads: [] });
    if (searchParams.has('signature')) {
      assert.equal(req.headers().authorization, undefined);
      return route.fulfill({ contentType: 'image/png', body: Buffer.from(images.second, 'base64') });
    }
    if (pathname.startsWith('/v1/images/')) {
      const editing = pathname.endsWith('edits');
      const body = editing ? Object.fromEntries(await new Response(req.postDataBuffer(), { headers: req.headers() }).formData()) : req.postDataJSON();
      requests.push(body);
      const result = {
        type: editing ? 'image_edit.completed' : 'image_generation.completed', image_index: 0,
        seed_str: body.seed, steps: body.steps, node: 'worker', sampler: body.sampler, clip_skip: Number(body.clip_skip) || undefined,
        strength: editing ? Math.fround(body.strength) : undefined,
        ...(body.hires_fix ? {
          requested_steps: body.steps, steps: body.steps + 18,
          width: 512, height: 320, base_width: 320, base_height: 192, hires_fix: true, hires_denoise_steps: 18,
          hires_steps: body.hires_steps, hires_scale: body.hires_scale, hires_strength: body.hires_strength,
        } : {}),
      };
      if (body.async) {
        const file = { file_id: 'file-hires', download_url: '/v1/files/file-hires/content?signature=download', content_type: 'image/png', status: 'ready' };
        return send({ object: 'job', id: 'job_' + '9'.repeat(32), model: body.model, endpoint: pathname,
          status: 'completed', result: { data: [{ ...result, ...file }] } }, 202);
      }
      result.b64_json = body.hires_fix ? images.second : images.first;
      return route.fulfill({ contentType: 'text/event-stream', body: 'data: ' + JSON.stringify(result) + '\n\n' });
    }
    errors.push(pathname);
    return send({});
  });
  const select = name => page.getByRole('combobox', { name, exact: true });
  const button = name => page.getByRole('button', { name, exact: true });
  const label = name => page.getByLabel(name, { exact: true });
  const text = name => page.getByText(name, { exact: true });
  const go = button('Generate'), picker = select('Image model'), sampler = select('Sampler');
  await page.goto(base + '?mode=image');
  await picker.selectOption('studio');
  await label('Image description').fill('Green hills');
  await label('New seed each time').uncheck();
  await label('Seed').fill('18446744073709551615');
  await label('Steps').fill('24');
  await label('Guidance').fill('7.5');
  await label('Add LoRA').selectOption('ink');
  await sampler.selectOption('dpmpp_2m_sde_karras');
  assert.deepEqual(await sampler.locator('option').evaluateAll(opts => opts.map(o => o.value)), ['', ...samplers]);
  await label('CLIP skip').fill('13');
  assert.ok(await go.isDisabled());
  await label('CLIP skip').fill('2');
  await label('Hires fix').check();
  await text('512 × 512 → 768 × 768').waitFor();
  await text('Second pass · 18 of 36 steps').waitFor();
  await select('Size').selectOption('-1');
  await label('Width').fill('322');
  assert.ok(await go.isDisabled());
  await label('Width').fill('320');
  await label('Height').fill('192');
  await label('Hires scale').fill('1.01');
  assert.ok(await go.isDisabled());
  await label('Hires scale').fill('2');
  await label('Hires steps').fill('10');
  await label('Hires strength').fill('0.02');
  assert.ok(await go.isDisabled());
  await label('Hires strength').fill('0.7');
  await text('Second pass · 7 of 10 steps').waitFor();
  await button('Reset hires settings').click();
  await text('320 × 192 → 512 × 320').waitFor();
  await text('Pipeline settings').click();
  await select('Prompt syntax').selectOption('compel');
  assert.equal(await sampler.count(), 1);
  await go.click();
  await text('Hires fix · 320 × 192 at 1.5×').waitFor();
  await text('Second pass · 18 of 36 steps · strength 0.5').waitFor();
  await text('42 steps (24 + 18)').waitFor();
  await text('CLIP skip 2').waitFor();
  await text('Sampler DPM++ 2M SDE Karras').waitFor();
  assert.deepEqual(requests[0], { model: 'studio', prompt: 'Green hills', response_format: 'b64_json', stream: true, n: 1,
    size: '320x192', steps: 24, guidance: 7.5, seed: '18446744073709551615', sampler: 'dpmpp_2m_sde_karras',
    clip_skip: 2, hires_fix: true, hires_scale: 1.5, hires_steps: 36, hires_strength: .5, prompt_syntax: 'compel', loras: [{ id: 'ink', scale: 1 }] });
  await page.setViewportSize({ width: 320, height: 840 });
  await page.locator('aside.side .disclosure').click();
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await page.setViewportSize({ width: 1280, height: 900 });

  // Replay keeps the original options and leaves the draft intact.
  await sampler.selectOption('ddim');
  await label('Hires strength').fill('0.42');
  await label('CLIP skip').fill('1');
  await Promise.all([page.waitForResponse('**/v1/images/generations'), button('Run again').click()]);
  assert.deepEqual(requests[1], requests[0]);
  assert.equal(await label('Hires strength').inputValue(), '0.42');
  await button('Use as input').click();
  await button('Edit').waitFor();
  assert.ok(await label('Hires fix').isDisabled());
  assert.equal(await label('Hires strength').count(), 0);
  await button('Edit').click();
  await text('Sampler DDIM').waitFor();
  await text('Strength 0.8').waitFor();
  assert.equal(requests[2].sampler, 'ddim');
  assert.equal(requests[2].clip_skip, '1');
  for (const key of ['size', 'hires_fix', 'hires_scale', 'hires_steps', 'hires_strength']) assert.equal(requests[2][key], undefined);
  await select('Edit size').selectOption('match');
  await Promise.all([page.waitForResponse('**/v1/images/edits'), button('Edit').click()]);
  assert.equal(requests.at(-1).size, '512x320');
  await select('Edit size').selectOption('custom');
  await label('Edit width').fill('507');
  assert.ok(await button('Edit').isDisabled());
  await label('Edit width').fill('640');
  await label('Edit height').fill('384');
  await label('Strength').fill('.01');
  assert.ok(await button('Edit').isDisabled());
  await label('Strength').fill('.5');
  await text('Edit · 12 of 24 steps').waitFor();
  await Promise.all([page.waitForResponse('**/v1/images/edits'), button('Edit').click()]);
  assert.equal(requests.at(-1).size, '640x384');
  await button('Clear the image').click();
  await button('Reset hires settings').click();
  await sampler.selectOption('unipc');
  await label('Run in background').check();
  await go.click();
  await text('Sampler UniPC').waitFor();
  assert.equal(requests.at(-1).async, true);
  assert.equal(requests.at(-1).hires_scale, 1.5);
  assert.equal(requests.at(-1).file_mode, 'reference');
  await label('Run in background').uncheck();
  for (const id of ['other', 'large']) {
    await picker.selectOption(id);
    assert.equal(await sampler.inputValue(), '');
    assert.equal(await label('Hires fix').count(), 0);
    assert.equal(await label('CLIP skip').count(), 0);
    if (id === 'large') {
      await text('Pipeline settings').click();
      await text('SDXL framing').waitFor();
    }
    await sampler.selectOption(id === 'other' ? 'kdpm2' : 'dpmpp_2m');
    await Promise.all([page.waitForResponse('**/v1/images/generations'), go.click()]);
    const sent = requests.at(-1);
    assert.equal(sent.sampler, id === 'other' ? 'kdpm2' : 'dpmpp_2m');
    for (const key of ['hires_fix', 'hires_strength', 'clip_skip', 'loras', 'prompt_syntax']) assert.equal(sent[key], undefined);
  }
  await picker.selectOption('generic');
  assert.equal(await sampler.count(), 0);
  assert.deepEqual(errors, []);
}

async function main() {
  const { preview } = await import('vite');
  const vite = await preview({ root: path.resolve(__dirname, '..'), mode: 'native', base: '/', preview: { host: '127.0.0.1', port: 0 } });
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    await smoke(await browser.newPage(), vite.resolvedUrls.local[0]);
    console.log('Stable Diffusion hires fix, CLIP skip, sampler choices, replay, edits and signed jobs passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
