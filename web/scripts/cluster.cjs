// Optional native UI smoke test using two simulated cluster members.
const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright');

async function smoke(page, url) {
  page.setDefaultTimeout(8000);
  const errors = [], calls = [], previews = [];
  page.on('pageerror', e => errors.push(e.message));
  const id = 'my-glimmer';
  const source = 'AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q8_0';
  const options = ['parallel=4', 'system=x=y'];
  const nodes = [{ id: 'a', name: 'shiro', self: true }, { id: 'b', name: 'gpujp' }];
  let second = false, admin = true, split = false, kind = 'chat', response = 'ok';
  await page.route(/\/(api|v1)\//, async (route) => {
    const pathname = new URL(route.request().url()).pathname;
    const send = json => route.fulfill({ json });
    if (pathname === '/api/web/info') return send({ oxinfer: true });
    if (pathname === '/api/web/status') return send({ role: 'admin', admin, models: [], downloads: [], cluster: 1 });
    const loaded = nodes.slice(0, second ? 2 : 1);
    if (pathname === '/v1/cluster/models') return send({
      members: nodes, downloads: [], models: [{
        id, source, options, loaded, loading: [], members: loaded.map(n => ({ ...n, loaded: true })),
        kind, usable: true, disk: nodes, state: 'loaded',
      }],
    });
    if (pathname === '/v1/cluster') {
      return send({ cluster: {
        enabled: true, id: 'a', listen: '127.0.0.1:8081',
        members: nodes.map(n => ({
          ...n, state: 'up', links: [],
          models: loaded.includes(n) ? [{ id, kind, device: 'cuda', requests: n.self ? 5 : 0, split: split && n.self ? { worker_name: 'tail' } : null, queued: n.self ? 1 : 0, parallel: 4 }] : [],
          load: { models: n.self ? { [id]: { session_tokens_per_sec: 47.2, session_samples: 7, tokens_per_sec: 150.7 } } : {} },
        })),
        totals: { members: { up: 2, total: 2 }, requests: 5, memory: {}, compute: [], models: split
          ? [{ id, members: ['shiro', 'tail'], split: true }, { id, members: ['gpujp'] }]
          : [{ id, members: loaded.map(n => n.name) }] },
      } });
    }
    if (pathname === '/v1/cluster/models/route') {
      previews.push(route.request().postDataJSON());
      if (response === 'error') return route.fulfill({ status: 503, json: { error: { message: 'Try later' } } });
      return send({ model: id, horizon_tokens: 2000, candidates: response === 'empty' ? [] : [
        { id: 'b', name: 'gpujp', local: false, state: 'ready', requests: 0, parallel: 4, available: 4,
          tokens_per_sec: 47.2, finish_seconds: 42.4, device: 'cuda', basis: 'Median of 7 replies' },
        { id: 'a', name: 'shiro', local: true, state: 'queued', requests: 5, parallel: 4, available: 0,
          tokens_per_sec: null, finish_seconds: null, device: 'cuda', basis: null, suspect: true, draining: true },
      ] });
    }
    if (pathname === '/v1/cluster/models/load' || pathname === '/v1/cluster/models/unload') {
      calls.push(route.request().postDataJSON());
      second = pathname.endsWith('/load');
      return send({ id, unloaded: !second });
    }
    return send({});
  });
  await page.goto(url + '?mode=cluster');
  const panel = page.getByRole('region', { name: /Loaded models/ });
  await panel.getByText('1 queued').waitFor();
  assert.match(await panel.innerText(), /47\.2 tok\/s per reply/);
  assert.match(await panel.innerText(), /150\.7 tok\/s combined/);
  const load = panel.getByRole('button', { name: 'Load my-glimmer on gpujp' });
  const unload = panel.getByRole('button', { name: 'Unload my-glimmer on gpujp' });
  await load.click();
  await unload.waitFor();
  assert.deepEqual(calls, [{ model: source, id, options, member: 'b' }]);
  assert.equal(await panel.getByRole('button', { name: /Unload.*shiro/ }).count(), 0);
  const preview = panel.getByRole('button', { name: 'Preview routing for my-glimmer' });
  const refresh = panel.getByRole('button', { name: 'Refresh routing for my-glimmer' });
  const order = panel.getByRole('region', { name: 'Routing preview for my-glimmer' });
  assert.equal(previews.length, 0);
  await preview.click();
  await order.getByText(/Likely next host/).waitFor();
  assert.deepEqual(previews, [{ model: id }]);
  assert.equal(await order.locator('li').count(), 2);
  assert.match(await order.locator('li').first().innerText(), /gpujp.*Ready.*4 of 4 sessions free.*42\.4 s.*47\.2 tok\/s/s);
  assert.match(await order.locator('li').last().innerText(), /shiro.*Queued.*Recent stall.*Draining.*No time estimate/s);
  assert.doesNotMatch(await order.innerText(), /NaN|null|undefined/);
  await page.setViewportSize({ width: 340, height: 768 });
  await panel.getByText('No recent decode sample').waitFor();
  assert(await panel.evaluate(p => p.scrollWidth <= p.clientWidth + 1));
  await page.waitForResponse(r => new URL(r.url()).pathname === '/v1/cluster');
  assert.equal(previews.length, 1, 'polling cluster status must not request a new preview');
  response = 'empty';
  await refresh.click();
  await order.getByText(/No listed copy/).waitFor();
  assert.equal(await order.locator('li').count(), 0);
  response = 'error';
  await refresh.click();
  await order.getByRole('alert').waitFor();
  assert.match(await order.innerText(), /Try later/);
  response = 'ok';
  await refresh.click();
  await order.getByText(/Likely next host/).waitFor();
  assert.equal(previews.length, 4);
  assert.equal(calls.length, 1, 'preview must not request a load or unload');
  await panel.getByRole('button', { name: 'Hide routing for my-glimmer' }).click();
  assert.equal(await order.count(), 0);
  page.once('dialog', d => d.dismiss());
  await unload.click();
  assert.equal(calls.length, 1);
  page.once('dialog', d => d.accept());
  await unload.click();
  await load.waitFor();
  assert.deepEqual(calls[1], { id, member: 'b' });
  admin = false;
  await page.reload();
  await panel.getByText('1 queued').waitFor();
  assert.equal(await panel.getByRole('button').count(), 0);
  // The same ID can be split on two members as well as loaded whole on a third.
  admin = second = split = true;
  await page.reload();
  await panel.getByText(/Split · shiro/).waitFor();
  assert.equal(await panel.locator('.copy').count(), 2);
  assert.equal(await panel.getByRole('button').count(), 1);
  assert.equal(await preview.count(), 1);
  kind = 'image';
  await page.reload();
  await panel.getByText('1 queued').waitFor();
  assert.equal(await preview.count(), 0);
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
    console.log('Cluster load, unload, session rates, queue, routing preview, narrow layout and read-only state passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}

main().catch((e) => { console.error(e); process.exitCode = 1; });
