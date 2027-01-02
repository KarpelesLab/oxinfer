<script setup>
import { writeClipboard } from '../lib/clipboard.js';
// The server's API keys (docs/server.md, "API keys"): making one, the list, revoking. A view of
// GET /v1/keys, for an admin only. A key is shown once, when it is made: the server keeps its
// SHA-256, so neither this page nor the server can show it again.
import { computed, onMounted, onUnmounted, ref } from 'vue';
import { store, fmtAgo } from '../lib/native.js';
import HfTokenSetting from './HfTokenSetting.vue';

const list = ref(null);
const error = ref('');
const notice = ref('');
const busy = ref('');
const name = ref('');
const role = ref('user');
// The key just made, until it is dismissed.
const made = ref(null);
let timer = null;

async function load() {
  if (document.hidden) return;
  try {
    list.value = await store.api.keys();
    if (!busy.value && error.value.startsWith('The keys')) error.value = '';
  } catch (e) {
    error.value = `The keys could not be read (${e.message}).`;
  }
}

const keys = computed(() => list.value?.data || []);
const active = computed(() => keys.value.filter((k) => !k.revoked));
const revoked = computed(() => keys.value.filter((k) => k.revoked));
const readOnly = computed(() => store.status?.admin === false);
const others = computed(() => store.status?.cluster || 0);
// A key is typed into no page, but it is shown by this one: over plain HTTP from another
// machine it crosses the network in the clear.
const plain = computed(() => location.protocol !== 'https:' && !['localhost', '127.0.0.1', '[::1]'].includes(location.hostname));

async function create() {
  busy.value = 'add';
  error.value = '';
  notice.value = '';
  try {
    made.value = await store.api.addKey({ name: name.value.trim() || undefined, role: role.value });
    name.value = '';
  } catch (e) {
    error.value = e.message;
  } finally {
    busy.value = '';
    await load();
  }
}

async function copy() {
  try {
    await writeClipboard(made.value.key);
    notice.value = 'Copied.';
  } catch {
    notice.value = 'Select the key and copy it.';
  }
}

function dismiss() {
  made.value = null;
  notice.value = '';
}

async function revoke(k) {
  const what = k.role === 'admin' ? 'Whoever manages this server with it is locked out' : 'Whoever uses it is refused';
  if (!window.confirm(`Revoke ${k.name}? ${what} from the next request on${others.value ? ', on every member of the cluster' : ''}. A revoked key cannot be restored.`)) return;
  busy.value = `revoke:${k.id}`;
  error.value = '';
  try {
    await store.api.revokeKey(k.id);
    if (made.value?.id === k.id) made.value = null;
  } catch (e) {
    error.value = e.message;
  } finally {
    busy.value = '';
    await load();
  }
}

function onVisible() {
  if (!document.hidden) load();
}

onMounted(() => {
  load();
  timer = setInterval(load, 5000);
  document.addEventListener('visibilitychange', onVisible);
});
onUnmounted(() => {
  clearInterval(timer);
  document.removeEventListener('visibilitychange', onVisible);
});
</script>

<template>
  <main class="layout manage">
    <aside class="side">
      <section aria-labelledby="ky-new-h">
        <h2 id="ky-new-h">New key</h2>
        <form @submit.prevent="create">
          <label class="block">Name<input v-model="name" class="field" type="text" maxlength="64" placeholder="Who or what it is for" spellcheck="false" autocomplete="off" /></label>
          <fieldset class="roles">
            <legend>What it may do</legend>
            <label><input v-model="role" type="radio" value="user" /> <strong>User</strong><span class="hint">Chat, images, audio, video, embeddings and reranking with the models that are already downloaded. It can have such a model loaded. It cannot download, delete or configure anything, and sees neither the keys nor the cluster.</span></label>
            <label><input v-model="role" type="radio" value="admin" /> <strong>Admin</strong><span class="hint">Everything: models, downloads, the cluster and these keys.</span></label>
          </fieldset>
          <button type="submit" class="primary" :disabled="readOnly || busy === 'add'">{{ busy === 'add' ? 'Making…' : 'Make the key' }}</button>
        </form>
        <p v-if="list && !list.network_needs_key" class="hint">This server has no key yet. From its first key on, requests from other machines need one; before, anyone who can reach it can use its models. This computer itself keeps its access without a key when the server listens on a loopback address.</p>
        <p v-if="others" class="hint">Keys are the whole cluster's: a key made or revoked here is made or revoked on the {{ others }} other member{{ others === 1 ? '' : 's' }} within seconds.</p>
        <p v-if="readOnly" class="hint">Read-only: the server listens on a network address without an API key.</p>
      </section>
    </aside>

    <section class="pane" aria-label="API keys">
      <p v-if="error" class="error" role="alert">{{ error }}</p>

      <section v-if="made" class="made" aria-labelledby="ky-made-h">
        <h2 id="ky-made-h">{{ made.role === 'admin' ? 'Admin' : 'User' }} key “{{ made.name }}”</h2>
        <p class="mono key" aria-label="The new key">{{ made.key }}</p>
        <p class="hint">Copy it now. Only its SHA-256 is stored, so it cannot be shown again; if it is lost, revoke it and make another.</p>
        <p v-if="plain" class="hint warn-text">This page is not on HTTPS: the key crossed the network unencrypted on its way here. On the machine itself, <span class="mono">oxinfer keys add</span> prints one.</p>
        <p v-if="made.first && !made.loopback" class="hint warn-text">This is the server's first key: from now on it takes no request from the network without a key.</p>
        <p v-else-if="made.first" class="hint">This is the server's first key. It listens on a loopback address, which stays open to this computer without a key.</p>
        <button type="button" class="quiet" @click="copy">Copy</button>
        <button type="button" class="quiet gap" @click="dismiss">Done</button>
        <span v-if="notice" class="hint gap" role="status">{{ notice }}</span>
      </section>

      <section class="block-section" aria-labelledby="ky-list-h">
        <h2 id="ky-list-h">Keys <span class="count">{{ active.length }}</span></h2>
        <p v-if="!list && !error" class="empty-note">Reading the keys…</p>
        <p v-else-if="list && !active.length" class="empty-note">No key yet.</p>
        <div v-else-if="list" class="table-wrap">
          <table class="cache">
            <thead>
              <tr>
                <th scope="col">Name</th>
                <th scope="col">Role</th>
                <th scope="col">Id</th>
                <th scope="col">Made</th>
                <th scope="col">Last used</th>
                <th scope="col"><span class="sr-only">Actions</span></th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="k in active" :key="k.id">
                <td><strong>{{ k.name }}</strong></td>
                <td><span :class="['badge', 'flat', k.role === 'admin' ? 'warn' : 'good']">{{ k.role === 'admin' ? 'Admin' : 'User' }}</span></td>
                <td class="mono">{{ k.id }}</td>
                <td>{{ fmtAgo(k.created) }}</td>
                <td>{{ fmtAgo(k.last_used) }}</td>
                <td><button type="button" class="link danger" :disabled="readOnly || busy === `revoke:${k.id}`" @click="revoke(k)">Revoke</button></td>
              </tr>
            </tbody>
          </table>
        </div>
        <p v-if="list" class="hint">The key the server was started with (<span class="mono">--api-key</span>) is not in this list: it is not stored, not shared with a cluster, and is changed by restarting the server. Last use is noted to the minute.</p>
      </section>

      <HfTokenSetting class="block-section" />
      <HfTokenSetting kind="civitai" class="block-section" />

      <section v-if="revoked.length" class="block-section" aria-labelledby="ky-revoked-h">
        <h2 id="ky-revoked-h">Revoked <span class="count">{{ revoked.length }}</span></h2>
        <div class="table-wrap">
          <table class="cache">
            <thead>
              <tr>
                <th scope="col">Name</th>
                <th scope="col">Role</th>
                <th scope="col">Id</th>
                <th scope="col">Made</th>
                <th scope="col">Last used</th>
                <th scope="col">Revoked</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="k in revoked" :key="k.id" class="gone">
                <td>{{ k.name }}</td>
                <td>{{ k.role === 'admin' ? 'Admin' : 'User' }}</td>
                <td class="mono">{{ k.id }}</td>
                <td>{{ fmtAgo(k.created) }}</td>
                <td>{{ fmtAgo(k.last_used) }}</td>
                <td>{{ fmtAgo(k.revoked) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p class="hint">Revoked keys are kept, so that a copy of the store that still has one as good (a member of the cluster that was away) cannot bring it back.</p>
      </section>
    </section>
  </main>
</template>

<style scoped>
.manage {
  grid-template-columns: minmax(16rem, 21rem) 1fr;
}
.pane {
  overflow-y: auto;
  padding: 1.25rem clamp(1rem, 4vw, 3rem) 3rem;
}
.block-section + .block-section,
.made + .block-section {
  margin-top: 2.25rem;
}
.count {
  margin-left: 0.3rem;
  color: var(--muted);
  font-weight: 500;
  font-size: 0.85rem;
}
.empty-note {
  margin: 0.5rem 0 0;
  color: var(--muted);
  font-family: var(--display);
  font-size: 1.15rem;
}
.roles {
  margin: 0.9rem 0 0;
  padding: 0;
  border: 0;
}
.roles legend {
  padding: 0;
  font-size: 0.9rem;
}
.roles label {
  display: block;
  margin-top: 0.5rem;
}
.roles .hint {
  display: block;
  margin: 0.15rem 0 0 1.45rem;
}
.side form .primary {
  margin-top: 0.9rem;
}
.made {
  padding: 1rem 1.25rem 1.1rem;
  border: 1px solid var(--line);
  border-radius: 6px;
}
.made h2 {
  margin-top: 0;
}
.key {
  margin: 0.6rem 0;
  overflow-wrap: anywhere;
  user-select: all;
  font-size: 1rem;
}
.table-wrap {
  /* Keep the absolutely positioned Actions label within the scrolling table. */
  position: relative;
  overflow-x: auto;
}
.cache {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.9rem;
}
.cache th {
  text-align: left;
  font-family: var(--display);
  font-weight: 600;
  color: var(--muted);
  border-bottom: 1px solid var(--line);
  padding: 0.35rem 0.6rem 0.35rem 0;
  white-space: nowrap;
}
.cache td {
  padding: 0.4rem 0.6rem 0.4rem 0;
  border-bottom: 1px solid var(--line);
  vertical-align: top;
}
.cache td.mono {
  white-space: nowrap;
}
.gone td {
  color: var(--muted);
}
.badge.flat {
  margin-left: 0;
}
.gap {
  margin-left: 0.45rem;
}
.warn-text {
  color: var(--copper);
}
@media (max-width: 760px) {
  .manage {
    grid-template-columns: 1fr;
  }
}
</style>
