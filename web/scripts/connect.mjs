// Exercise the exact clipboard strings. PATH has only Python and our recorders.
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setupCommand } from '../src/lib/connect.js';

const home = mkdtempSync(join(tmpdir(), "oxinfer connect '"));
const bin = join(home, 'bin');
const origin = 'http://[::1]:8080';
const model = "-my 'model' ; $(printf unsafe > executed) \"$HOME\" `printf unsafe > executed` Δ";
const runtime = 'test-only-environment-value';
const env = { HOME: home, PATH: bin, OXINFER_API_KEY: runtime, ANTHROPIC_API_KEY: 'ambient', ANTHROPIC_BASE_URL: 'unchanged' };
const setup = (client, mode, needsKey, extra = {}) => {
  const command = setupCommand({ origin, model, client, mode, needsKey, ...extra });
  assert.ok(command);
  assert.ok(!command.includes(runtime));
  assert.equal(command.includes('OXINFER_API_KEY'), needsKey);
  return command;
};

function run(command, extra = {}, fails = false) {
  const result = spawnSync('/bin/sh', ['-c', command], { cwd: home, env: { ...env, ...extra }, encoding: 'utf8' });
  assert.ifError(result.error);
  assert.equal(existsSync(join(home, 'executed')), false);
  if (fails) assert.notEqual(result.status, 0);
  else assert.equal(result.status, 0, result.stderr);
  return result.stdout;
}

const read = (path) => readFileSync(path, 'utf8');
const checkPrivate = (path) => assert.equal(statSync(path).mode & 0o777, 0o600);

try {
  mkdirSync(bin);
  const python = execFileSync('python3', ['-I', '-c', 'import sys; print(sys.executable)'], {
    cwd: home, env: { HOME: home, PATH: process.env.PATH }, encoding: 'utf8',
  }).trim();
  symlinkSync(python, join(bin, 'python3'));
  for (const client of ['claude', 'codex', 'opencode']) {
    writeFileSync(join(bin, client), `#!/usr/bin/env python3
import json,os,sys
print(json.dumps(dict(client="${client}",args=sys.argv[1:],env=dict(os.environ))))
`, { mode: 0o700 });
  }

  for (const auth of [true, false]) {
    const url = origin + '/mcp';
    const expected = {
      claude: ['mcp', 'add', '--scope', 'user', '--transport', 'http', 'oxinfer', url,
        ...(auth ? ['--header', 'Authorization: Bearer ${OXINFER_API_KEY}'] : [])],
      codex: ['mcp', 'add', 'oxinfer', '--url', url, ...(auth ? ['--bearer-token-env-var', 'OXINFER_API_KEY'] : [])],
      opencode: ['mcp', 'add', 'oxinfer', '--url', url, ...(auth ? ['--header', 'Authorization=Bearer {env:OXINFER_API_KEY}'] : [])],
    };
    for (const [client, args] of Object.entries(expected)) {
      const got = JSON.parse(run(setup(client, 'mcp', auth)));
      assert.equal(got.client, client);
      assert.deepEqual(got.args, args);
    }

    const once = JSON.parse(run(setup('opencode', 'model', auth, { session: true })));
    assert.deepEqual(once.args, ['--model=oxinfer/' + model]);
    const provider = JSON.parse(once.env.OPENCODE_CONFIG_CONTENT).provider.oxinfer;
    assert.ok(provider.models[model]);
    assert.equal(provider.options.baseURL, origin + '/v1');
    assert.equal(provider.options.apiKey, auth ? '{env:OXINFER_API_KEY}' : undefined);

    const cli = setup('claude', 'model', auth);
    const claude = JSON.parse(run(cli + '\ntest "$ANTHROPIC_BASE_URL" = unchanged && test "$ANTHROPIC_API_KEY" = ambient'));
    assert.equal(claude.client, 'claude');
    assert.equal(claude.env.ANTHROPIC_BASE_URL, origin);
    assert.equal(claude.env.ANTHROPIC_AUTH_TOKEN, auth ? runtime : 'oxinfer');
    assert.ok(!claude.env.ANTHROPIC_API_KEY);
    for (const variant of ['MODEL', 'SMALL_FAST_MODEL', 'DEFAULT_HAIKU_MODEL', 'DEFAULT_SONNET_MODEL', 'DEFAULT_OPUS_MODEL']) {
      assert.equal(claude.env['ANTHROPIC_' + variant], model);
    }
    if (auth) run(cli, { OXINFER_API_KEY: '' }, true);

    const codex = JSON.parse(run(setup('codex', 'model', auth)));
    assert.equal(codex.client, 'codex');
    assert.deepEqual(codex.args.slice(0, 3), ['-c', 'model_provider="oxinfer"', '-c']);
    assert.ok(codex.args[3].startsWith('model_providers.oxinfer={'));
    assert.ok(codex.args[3].includes('wire_api="responses"'));
    assert.ok(codex.args[3].includes(`base_url="${origin}/v1"`));
    assert.equal(codex.args[3].includes('env_key="OXINFER_API_KEY"'), auth);
    assert.equal(codex.args[4], '--model=' + model);
  }

  const dir = join(home, '.config', 'opencode');
  const path = join(dir, 'opencode.json');
  const meta = {
    name: "Vision's model", attachment: true, tool_call: true, reasoning: false, temperature: true,
    modalities: { input: ['text', 'image'], output: ['text'] }, limit: { context: 4096, output: 512 },
  };
  const install = setup('opencode', 'model', true, { entry: { ...meta, options: { apiKey: runtime }, extra: runtime } });
  run(install);
  const fresh = JSON.parse(read(path)).provider.oxinfer;
  assert.equal(fresh.npm, '@ai-sdk/openai-compatible');
  assert.deepEqual(fresh.options, { baseURL: origin + '/v1', apiKey: '{env:OXINFER_API_KEY}' });
  assert.deepEqual(fresh.models[model], meta);
  assert.ok(!read(path).includes(runtime));
  checkPrivate(path);

  const original = {
    model: 'other/selected', theme: 'dark', mcp: { tools: { type: 'remote', url: 'http://example.invalid' } },
    provider: { other: { models: { selected: {} } }, oxinfer: {
      name: 'Custom', options: { baseURL: origin + '/v1', timeout: 60 }, models: { existing: { name: 'Keep me' } },
    } },
  };
  const before = JSON.stringify(original);
  writeFileSync(path, before);
  const inode = statSync(path).ino;
  run(install);
  assert.notEqual(statSync(path).ino, inode);
  const cfg = JSON.parse(read(path));
  const provider = cfg.provider.oxinfer;
  assert.deepEqual(provider.models[model], meta);
  assert.deepEqual(provider.models.existing, original.provider.oxinfer.models.existing);
  assert.equal(provider.name, 'Custom');
  assert.equal(provider.options.timeout, 60);
  assert.equal(cfg.model, original.model);
  assert.deepEqual(cfg.mcp, original.mcp);
  assert.deepEqual(cfg.provider.other, original.provider.other);
  const backups = () => readdirSync(dir).filter((f) => f.endsWith('.bak'));
  assert.equal(backups().length, 1);
  const backup = join(dir, backups()[0]);
  assert.equal(read(backup), before);
  checkPrivate(backup);
  checkPrivate(path);
  const saved = statSync(path).ino;
  run(install);
  assert.equal(statSync(path).ino, saved);
  assert.equal(backups().length, 1);

  for (const bad of [
    '{// keep this comment\n"theme":"one"}', '{"theme":"one",}', '{"theme":"one","theme":"two"}',
    '[]', '{"provider":[]}', '{"providers":{"oxinfer":{}}}', '{"provider":{"oxinfer":{"options":{"baseURL":"http://other/v1"}}}}',
    JSON.stringify({ provider: { oxinfer: { ...fresh, npm: 'custom' } } }),
    JSON.stringify({ provider: { oxinfer: { ...fresh, options: { ...fresh.options, apiKey: '{env:OTHER}' } } } }),
    JSON.stringify({ provider: { oxinfer: { ...fresh, models: { [model]: { attachment: false } } } } }),
  ]) {
    writeFileSync(path, bad);
    run(install, {}, true);
    assert.equal(read(path), bad);
    assert.equal(backups().length, 1);
  }

  // Native MCP setup currently creates strict JSON in an opencode.jsonc file.
  const xdg = join(home, 'xdg');
  const od = join(xdg, 'opencode');
  const xc = join(od, 'opencode.jsonc');
  mkdirSync(od, { recursive: true });
  const mcp = { oxinfer: { type: 'remote', url: origin + '/mcp' } };
  writeFileSync(xc, JSON.stringify({ mcp }));
  run(setup('opencode', 'model', false), { XDG_CONFIG_HOME: xdg });
  const updated = JSON.parse(read(xc));
  assert.deepEqual(updated.mcp, mcp);
  assert.equal(updated.provider.oxinfer.models[model].name, model + ' (oxinfer)');
  assert.ok(!('apiKey' in updated.provider.oxinfer.options));
  writeFileSync(xc, '{/* JSONC */}');
  run(install, { XDG_CONFIG_HOME: xdg }, true);
  assert.equal(read(xc), '{/* JSONC */}');
  const xj = join(od, 'opencode.json');
  assert.equal(existsSync(xj), false);
  // When both files exist, retain the unrelated MCP entry in the second file.
  writeFileSync(xc, JSON.stringify({ mcp }));
  writeFileSync(xj, '{}');
  run(install, { XDG_CONFIG_HOME: xdg });
  assert.deepEqual(JSON.parse(read(xj)).provider.oxinfer, fresh);
  assert.equal(read(xc), JSON.stringify({ mcp }));
  const target = read(xj);
  rmSync(xc);
  symlinkSync(xj, xc);
  run(install, { XDG_CONFIG_HOME: xdg }, true);
  assert.equal(read(xj), target);

  assert.equal(setupCommand({ client: 'codex', mode: 'model', origin, model: '' }), '');
  assert.ok(setupCommand({ client: 'codex', mode: 'mcp', origin }));
  assert.throws(() => setup('codex', 'model', false, { origin: 'https://user:pass@localhost' }), TypeError);
  console.log('connect: six commands, auth variants, quoting and OpenCode config checks passed');
} finally {
  rmSync(home, { recursive: true, force: true });
}
