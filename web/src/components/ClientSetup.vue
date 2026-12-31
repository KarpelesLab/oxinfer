<script setup>
import { computed, ref, watch } from 'vue';
import { setupCommand } from '../lib/connect.js';
import { store, opencode, refreshOpencode } from '../lib/native.js';

const props = defineProps({
  models: Array,
  startWithModel: Boolean,
  model: String,
  needsKey: Boolean,
  copied: String,
});
const emit = defineEmits(['copy', 'select']);
const clients = { opencode: 'OpenCode', claude: 'Claude Code', codex: 'Codex' };
const client = ref('opencode');
const mode = ref(props.startWithModel ? 'model' : 'mcp');
const saveModel = ref(true);
const install = computed(() => mode.value === 'mcp' || (client.value === 'opencode' && saveModel.value));
const endpoint = location.origin + '/mcp';
const command = computed(() => setupCommand({
  client: client.value,
  mode: mode.value,
  origin: location.origin,
  model: props.models.length ? props.model : '',
  entry: store.status?.role === 'user' ? undefined : opencode.status?.entries?.[props.model],
  needsKey: props.needsKey,
  session: !install.value,
}));
const copyId = computed(() => [client.value, mode.value, props.model, props.needsKey, install.value].join('/'));
const local = ref(null);
const busy = ref('');
const error = ref('');
const message = ref('');
// The server checks the actual connection, role and origin before reading any
// files. Skip this request altogether on other hosts and for user keys.
const onDevice = /^(?:localhost|127(?:\.\d+){3}|\[::1\])$/i.test(location.hostname);
watch(() => store.status?.role, async (role, _, onCleanup) => {
  local.value = null;
  message.value = error.value = '';
  if (!onDevice || role !== 'admin') return;
  let active = true;
  onCleanup(() => (active = false));
  try {
    const result = await store.api.get('api/web/mcp');
    if (active) local.value = result;
  } catch (e) {
    // A loopback address may be a proxy. Copying commands is still available.
    if (active && ![403, 404].includes(e.status)) error.value = e.message;
  }
}, { immediate: true });

async function change(c) {
  const installing = c.state === 'absent';
  busy.value = c.id;
  message.value = error.value = '';
  try {
    const r = await store.api.post('api/web/mcp', { client: c.id, action: installing ? 'install' : 'remove' });
    if (store.status?.role !== 'admin') return;
    local.value = r;
    message.value = (r.changed ? (installing ? 'Added' : 'Removed') + ' oxinfer. Restart ' + c.name + '.' : 'Already up to date.') +
      (r.backup ? ' Backup saved to ' + r.backup : '');
    if (c.id === 'opencode') await refreshOpencode(true);
  } catch (e) {
    if (store.status?.role === 'admin') error.value = e.message;
  } finally {
    busy.value = '';
  }
}
</script>

<template>
  <section class="setup" aria-label="Connect an agent">
    <div class="line">
      <div class="modes" role="group" aria-label="Connection type">
        <button type="button" :aria-pressed="mode === 'mcp'" @click="mode = 'mcp'">MCP tools</button>
        <button type="button" :aria-pressed="mode === 'model'" @click="mode = 'model'">Chat model</button>
      </div>
      <label class="inline">App
        <select v-model="client" aria-label="App">
          <option v-for="(name, id) in clients" :key="id" :value="id">{{ name }}</option>
        </select>
      </label>
    </div>
    <template v-if="mode === 'mcp'">
      <p>Let your agent discover models across the cluster, generate images, transcribe audio and run other tools with the same permissions as the API.</p>
      <div class="line">
        <code>{{ endpoint }}</code>
        <button type="button" class="link" @click="emit('copy', 'mcp-url', endpoint)">{{ copied === 'mcp-url' ? 'Copied' : 'Copy MCP URL' }}</button>
      </div>
    </template>
    <template v-else>
      <p>Use a model served by oxinfer as the chat model in {{ clients[client] }}.</p>
      <select v-if="models.length" class="field" aria-label="Chat model to connect" :value="model" @change="emit('select', $event.target.value)">
        <option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }}{{ m.loaded ? ' (loaded)' : '' }}</option>
      </select>
      <p v-else class="hint">No chat models are available to this account yet. MCP tools can still use other models.</p>
      <label v-if="models.length && client === 'opencode'" class="inline">
        <input v-model="saveModel" type="checkbox" /> Save in OpenCode for future sessions
      </label>
    </template>
    <template v-if="command">
      <div class="line">
        <h3>{{ install ? 'Add to ' : 'Start ' }}{{ clients[client] }}</h3>
        <button type="button" class="primary" @click="emit('copy', copyId, command)">{{ copied === copyId ? 'Copied' : 'Copy command' }}</button>
      </div>
      <pre class="command" tabindex="0"><code>{{ command }}</code></pre>
      <p v-if="needsKey" class="hint">Export <code>OXINFER_API_KEY</code> in the shell that runs {{ clients[client] }}. The command keeps your key off the clipboard.</p>
      <p v-if="mode === 'mcp'" class="hint">Run this in a terminal on your computer, then restart {{ clients[client] }}. Ask your agent which models are available.</p>
      <p v-else-if="install" class="hint">Run with Python 3 in a POSIX shell to merge into an OpenCode JSON configuration. Existing files are backed up. For files with comments, clear the checkbox to start one session. Restart OpenCode and choose <code>oxinfer/{{ model }}</code> in <code>/models</code>.</p>
      <p v-else class="hint">Run in a POSIX shell to start one session. Your default model stays the same.</p>
    </template>
    <div v-if="mode === 'mcp' && local" class="local">
      <h3>Set up MCP on this computer</h3>
      <p class="hint">These buttons edit the selected app’s user configuration on the machine running oxinfer. The connection uses local administrator access.</p>
      <div v-for="c in local.clients" :key="c.id" class="line client">
        <div>
          <strong>{{ c.name }}</strong>
          <div class="hint mono">{{ c.path }}</div>
          <div v-if="c.error" class="hint">{{ c.error }}</div>
        </div>
        <button v-if="['installed', 'absent'].includes(c.state)" type="button" class="quiet small"
          :disabled="!!busy" :aria-label="c.state === 'installed' ? 'Remove MCP from ' + c.name : 'Add MCP to ' + c.name"
          @click="change(c)">{{ busy === c.id ? 'Saving…' : c.state === 'installed' ? 'Remove MCP' : 'Add MCP' }}</button>
        <span v-else class="badge warn">{{ c.state === 'conflict' ? 'Name in use' : 'Unavailable' }}</span>
      </div>
    </div>
    <p v-if="message" class="hint" role="status">{{ message }}</p>
    <p v-if="error" role="alert">{{ error }}</p>
  </section>
</template>

<style scoped>
.setup {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 0.75rem;
  padding: 1rem;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: var(--surface);
  overflow-wrap: anywhere;
}
.line {
  display: flex;
  gap: 0.6rem;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
}
.line > div { min-width: 0; }
.setup p, .setup h3, .setup button, .setup label { margin: 0; }
.setup h3 { font: 650 1.05rem var(--display); }
.command {
  margin: 0;
  padding: 0.8rem;
  background: var(--paper);
  border-radius: 4px;
  white-space: pre-wrap;
  font-size: 0.82rem;
  max-height: 13rem;
  overflow: auto;
}
.command code { padding: 0; border: 0; background: none; font-size: inherit; }
.local { margin-top: 0.25rem; }
.local p { margin: 0.35rem 0 0.75rem; }
.client { padding: 0.55rem 0; border-top: 1px solid var(--line); }
.client .hint { margin-top: 0.1rem; }
[role='alert'] { color: var(--error); }
</style>
