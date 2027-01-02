// Real Web Audio graph with silent PCM. Deliver the chunks independently,
// so the first-audio assertion cannot pass by playing the completed WAV.
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require('playwright');

async function smoke(page, base) {
  page.setDefaultTimeout(6000);
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.addInitScript(pcm => {
    const stats = window.stats = { bodies: [], rates: [], starts: [], closed: 0, opened: 0, aborts: 0, released: [] };
    const revoke = URL.revokeObjectURL.bind(URL);
    URL.revokeObjectURL = url => { stats.released.push(url); revoke(url); };
    window.AudioContext = class extends AudioContext {
      constructor() { super(); stats.opened++; }
      close() { stats.closed++; return super.close(); }
      createBufferSource() {
        const node = super.createBufferSource();
        const start = node.start.bind(node);
        node.start = when => { stats.rates.push(node.buffer.sampleRate); stats.starts.push(when); start(when); };
        return node;
      }
    };
    const realFetch = window.fetch;
    window.fetch = async (url, init) => {
      if (!String(url).endsWith('/v1/audio/speech')) return realFetch(url, init);
      stats.bodies.push(JSON.parse(init.body));
      const enc = new TextEncoder();
      const body = new ReadableStream({
        start(controller) {
          const send = value => controller.enqueue(enc.encode('data: ' + JSON.stringify(value) + '\n\n'));
          window.finish = () => {
            send({ type: 'speech.audio.delta', sample_rate: 24000, audio: pcm });
            send({ type: 'speech.audio.done', sample_rate: 24000, usage: { output_tokens: 12 } });
            controller.close();
          };
          init.signal.addEventListener('abort', () => { stats.aborts++; controller.error(init.signal.reason); });
          send({ type: 'speech.audio.delta', sample_rate: 24000, audio: pcm });
        },
      });
      return new Response(body, { headers: { 'Content-Type': 'text/event-stream' } });
    };
  }, Buffer.alloc(24000).toString('base64'));
  await page.route(/\/(api|v1)\//, async route => {
    const { pathname } = new URL(route.request().url());
    const send = json => route.fulfill({ json });
    if (pathname === '/api/web/info') return send({ oxinfer: true, features: { files: true } });
    if (pathname === '/api/web/status') return send({ role: 'user', models: [
      { id: 'voice', kind: 'speech', capabilities: ['text-to-speech', 'text-to-audio'], loaded: true, state: 'ready' },
    ], downloads: [] });
    if (pathname === '/v1/audio/voices') return send({ family: 'zonos3_small', data: [] });
    errors.push(pathname);
    return send({});
  });
  const button = name => page.getByRole('button', { name, exact: true });
  const field = name => page.getByLabel(name, { exact: true });
  const stats = () => page.evaluate(() => window.stats);
  await page.goto(base + '?mode=speak');
  const live = field('Play while generating');
  assert(!(await live.isChecked()));
  const batch = page.getByLabel(/Generate one clip per line/);
  await batch.check();
  assert.equal(await live.count(), 0);
  await batch.uncheck();
  await live.check();
  await field('Max frames (15/s)').fill('9001');
  await button('Speak').click();
  await page.getByText(/Use a whole number of frames/).waitFor();
  assert.equal((await stats()).bodies.length, 0);
  await field('Max frames (15/s)').fill('44');
  const received = page.getByText('Received 0.5 s of audio…');
  await button('Speak').click();
  await received.waitFor();
  const first = await stats();
  assert.equal(first.bodies[0].stream_format, 'sse');
  assert.equal(first.bodies[0].response_format, 'pcm');
  assert.equal(first.bodies[0].max_frames, 44);
  assert.equal(first.bodies[0].file_mode, undefined);
  assert.deepEqual(first.rates, [24000]);
  assert.equal(await page.locator('audio').count(), 0);
  await page.evaluate(() => window.finish());
  const clip = page.locator('.clip audio');
  await clip.waitFor();
  assert.equal(await clip.getAttribute('autoplay'), null);
  const starts = (await stats()).starts;
  assert.equal(starts.length, 2);
  assert(starts[1] >= starts[0] + .5 - 1e-6);
  await page.getByText(/1\.0 s at 24000 Hz · 12 output tokens/).waitFor();
  const [wav] = await Promise.all([page.waitForEvent('download'), page.getByText('Download WAV').click()]);
  const raw = await fs.readFile(await wav.path());
  assert.equal(raw.readUInt32LE(24), 24000);
  assert.equal(raw.readUInt32LE(40), 48000);
  assert.equal(raw.length, 48044);
  await page.waitForFunction(() => window.stats.closed === 1);
  await button('Speak').click();
  await received.waitFor();
  await button('Stop playback').click();
  assert.equal((await stats()).closed, 2);
  await button('Cancel').click();
  await button('Speak').waitFor();
  assert.equal((await stats()).aborts, 1);
  assert.equal(await clip.count(), 1);
  await button('Speak').click();
  await received.waitFor();
  await page.getByRole('link', { name: 'Chat', exact: true }).click();
  await page.waitForFunction(() => window.stats.closed === 3);
  await page.evaluate(() => window.finish());
  await page.getByRole('link', { name: 'Audio', exact: true }).click();
  await clip.nth(1).waitFor();
  assert.equal(await page.locator('audio[autoplay]').count(), 0);
  assert.equal((await stats()).starts.length, 4, 'leaving Speak must stop further playback');
  await button('Speak').click();
  await received.waitFor();
  await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent('pagehide')));
  const final = await stats();
  assert.equal(final.opened, 4);
  assert.equal(final.opened, final.closed);
  assert.equal(final.aborts, 2);
  assert.equal(final.released.filter(u => u.startsWith('blob:')).length, 2);
  assert.equal(await clip.count(), 0);
  assert.deepEqual(errors, []);
}

async function main() {
  const { preview } = await import('vite');
  const vite = await preview({ root: path.resolve(__dirname, '..'), mode: 'native', base: '/', preview: { host: '127.0.0.1', port: 0 } });
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    await smoke(await browser.newPage(), vite.resolvedUrls.local[0]);
    console.log('Streaming PCM playback, WAV export, cancellation and resource cleanup passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
