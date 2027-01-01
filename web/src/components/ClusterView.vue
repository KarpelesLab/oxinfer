<script setup>
import { writeClipboard } from '../lib/clipboard.js';
// The cluster this server is a member of (docs/cluster.md): with one member, the controls to
// take part, show this machine's secret and join another; with two or more, the totals, the
// members with what each advertises, and the links between them. A view of GET /v1/cluster,
// read every two seconds while the page is shown.
import { computed, onMounted, onUnmounted, ref } from 'vue';
import { store, fmtBytes } from '../lib/native.js';

const node = ref(null);
const error = ref('');
const notice = ref('');
const busy = ref('');
const secret = ref('');
const joinAddr = ref('');
const joinSecret = ref('');
const connectAddr = ref('');
let timer = null;

async function load() {
  if (document.hidden) return;
  try {
    node.value = await store.api.cluster();
    if (!busy.value) error.value = error.value.startsWith('The cluster') ? '' : error.value;
  } catch (e) {
    error.value = `The cluster could not be read (${e.message}).`;
  }
}

const c = computed(() => node.value?.cluster);
const members = computed(() => c.value?.members || []);
const totals = computed(() => c.value?.totals);
const many = computed(() => members.value.length >= 2);
const readOnly = computed(() => store.status?.admin === false);
// The secret is typed into, and shown by, a page: over plain HTTP from another machine it
// crosses the network in the clear.
const plain = computed(() => location.protocol !== 'https:' && !['localhost', '127.0.0.1', '[::1]'].includes(location.hostname));

const STATE = {
  up: ['Up', 'good'],
  down: ['Down', 'bad'],
  unreachable: ['Unreachable', 'warn'],
  draining: ['Draining', 'warn'],
  upgrading: ['Updating', 'warn'],
  incompatible: ['Incompatible', 'bad'],
};

function badge(m) {
  return STATE[m.state] || [m.state, ''];
}

function rate(x) {
  return x ? x.toFixed(1) : '0';
}

function memoryUsed(t) {
  return t?.memory?.total ? Math.min(1, t.memory.used / t.memory.total) : 0;
}

function deviceLine(d) {
  if (!d) return '—';
  const name = d.name ? ` (${d.name})` : '';
  return `${d.backend}${name}`;
}

function memoryKind(d) {
  if (!d || d.unified == null) return '';
  return d.unified ? 'unified with the GPU' : d.vram_total ? `plus ${fmtBytes(d.vram_total)} of GPU memory` : '';
}

function ms(us) {
  if (us == null) return '—';
  return us < 1000 ? `${(us / 1000).toFixed(2)} ms` : `${(us / 1000).toFixed(1)} ms`;
}

function speed(bps) {
  if (bps == null) return '—';
  const bits = bps * 8;
  return bits >= 1e9 ? `${(bits / 1e9).toFixed(1)} Gb/s` : `${(bits / 1e6).toFixed(0)} Mb/s`;
}

function linkSpeed(mbps) {
  if (mbps == null) return '—';
  return mbps >= 1000 ? `${mbps / 1000} Gb/s` : `${mbps} Mb/s`;
}

async function act(key, fn, done) {
  busy.value = key;
  error.value = '';
  notice.value = '';
  try {
    const v = await fn();
    notice.value = done?.(v) || '';
  } catch (e) {
    error.value = e.message;
  } finally {
    busy.value = '';
    await load();
  }
}

function enable() {
  act('enable', () => store.api.clusterPost('enable', {}));
}

function showSecret() {
  if (secret.value) {
    secret.value = '';
    return;
  }
  act('secret', () => store.api.clusterPost('secret', {}), (v) => {
    secret.value = v.secret;
    return '';
  });
}

async function copySecret() {
  try {
    await writeClipboard(secret.value);
    notice.value = 'Copied.';
  } catch {
    notice.value = 'Select the secret and copy it.';
  }
}

function join() {
  act(
    'join',
    () => store.api.clusterPost('join', { addr: joinAddr.value.trim(), secret: joinSecret.value.trim() }),
    (v) => {
      joinSecret.value = '';
      secret.value = '';
      return `Joined the cluster of ${v.joined}.`;
    },
  );
}

function connect() {
  act(
    'connect',
    () => store.api.clusterPost('connect', { addr: connectAddr.value.trim() }),
    (v) => {
      connectAddr.value = '';
      const id = v.member.id.slice(0, 8);
      return `Connected to ${v.member.name || id} (node ${id}) at ${v.connected}.`;
    },
  );
}

function leave() {
  if (!window.confirm('Leave the cluster? This machine forgets the other members and takes a new secret of its own.')) return;
  act('leave', () => store.api.clusterPost('leave', {}), () => {
    secret.value = '';
    return 'Left the cluster.';
  });
}

function forget(m) {
  if (!window.confirm(`Drop ${m.name} from the map? It comes back if it is still a member and answers again.`)) return;
  act(`forget:${m.id}`, () => store.api.clusterPost('forget', { id: m.id }));
}

function onVisible() {
  if (!document.hidden) load();
}

onMounted(() => {
  load();
  timer = setInterval(load, 2000);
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
      <section aria-labelledby="cl-node-h">
        <h2 id="cl-node-h">This machine</h2>
        <dl v-if="c" class="speed">
          <dt>Cluster</dt>
          <dd>{{ c.enabled ? (many ? `${members.length} members` : 'on, alone') : 'off' }}</dd>
          <template v-if="c.enabled">
            <dt>Cluster port</dt>
            <dd class="mono">{{ c.listen || '—' }}</dd>
            <dt>Node</dt>
            <dd class="mono">{{ c.id?.slice(0, 8) }}</dd>
          </template>
        </dl>
        <p v-if="c && !c.enabled" class="hint">Machines running oxinfer can work as one: they share their models, send each request to the machine that should run it, and split a model too large for one of them. Taking part opens one more port, for the members' encrypted links.</p>
        <button v-if="c && !c.enabled" type="button" class="primary" :disabled="readOnly || busy === 'enable'" @click="enable">Take part</button>
      </section>

      <section v-if="c?.enabled" aria-labelledby="cl-secret-h">
        <h2 id="cl-secret-h">Secret</h2>
        <p class="hint">Whoever holds the secret is a member. Give it to a machine that joins, and to no one else.</p>
        <p v-if="plain" class="hint warn-text">This page is not on HTTPS: shown or typed here, the secret crosses the network unencrypted. On the machine itself, <span class="mono">oxinfer cluster secret</span> prints it.</p>
        <button type="button" class="quiet" :disabled="readOnly || busy === 'secret'" @click="showSecret">{{ secret ? 'Hide the secret' : 'Show the secret' }}</button>
        <template v-if="secret">
          <p class="mono secret" aria-label="Cluster secret">{{ secret }}</p>
          <button type="button" class="quiet" @click="copySecret">Copy</button>
        </template>
      </section>

      <section v-if="c?.enabled" aria-labelledby="cl-connect-h">
        <h2 id="cl-connect-h">Connect to an address</h2>
        <form @submit.prevent="connect">
          <label class="block">A member's address<input v-model="connectAddr" class="field" type="text" placeholder="203.0.113.7:8081" spellcheck="false" autocomplete="off" required /></label>
          <button type="submit" class="quiet" :disabled="readOnly || busy === 'connect' || !connectAddr.trim()">{{ busy === 'connect' ? 'Connecting…' : 'Connect' }}</button>
        </form>
        <p class="hint">For a member of this cluster that the others do not lead to (another network). The secret this machine holds is used; none is typed.</p>
      </section>

      <section v-if="c?.enabled" aria-labelledby="cl-join-h">
        <h2 id="cl-join-h">Join a cluster</h2>
        <form @submit.prevent="join">
          <label class="block">A member's address<input v-model="joinAddr" class="field" type="text" placeholder="192.168.1.20:8080" spellcheck="false" autocomplete="off" required /></label>
          <label class="block">That cluster's secret<input v-model="joinSecret" class="field" type="password" placeholder="oxc1-…" spellcheck="false" autocomplete="off" required /></label>
          <button type="submit" class="primary" :disabled="readOnly || busy === 'join' || !joinAddr.trim() || !joinSecret.trim()">{{ busy === 'join' ? 'Joining…' : 'Join' }}</button>
        </form>
        <p class="hint">This machine's own secret is replaced by the cluster's.</p>
        <button v-if="many" type="button" class="link danger" :disabled="readOnly || busy === 'leave'" @click="leave">Leave the cluster</button>
      </section>
      <p v-if="readOnly" class="hint">Read-only: the server listens on a network address without an API key.</p>
    </aside>

    <section class="pane" aria-label="Cluster">
      <p v-if="error" class="error" role="alert">{{ error }}</p>
      <p v-if="notice" class="hint" role="status">{{ notice }}</p>
      <p v-if="!node && !error" class="empty-note">Reading the cluster…</p>
      <p v-if="c && !many" class="empty-note">{{ c.enabled ? 'No other member yet. Join a cluster, or give this machine’s address and secret to another one.' : 'This server takes no part in a cluster.' }}</p>
      <ul v-if="c?.seeds?.length" class="hint seeds">
        <li v-for="s in c.seeds" :key="s.addr">Looking for a member at <span class="mono">{{ s.addr }}</span>{{ s.error ? `: ${s.error}` : '…' }}</li>
      </ul>

      <template v-if="many && totals">
        <section class="block-section" aria-labelledby="cl-totals-h">
          <h2 id="cl-totals-h">Cluster <span class="count">{{ totals.members.up }} of {{ totals.members.total }} up{{ totals.members.draining ? `, ${totals.members.draining} draining` : '' }}{{ totals.members.down ? `, ${totals.members.down} down` : '' }}{{ totals.members.unreachable ? `, ${totals.members.unreachable} unreachable` : '' }}{{ totals.members.incompatible ? `, ${totals.members.incompatible} incompatible` : '' }}</span></h2>
          <div class="tiles">
            <div class="tile">
              <div class="tile-label">Memory</div>
              <div class="tile-value">{{ fmtBytes(totals.memory.available) }} <span class="muted">free of {{ fmtBytes(totals.memory.total) }}</span></div>
              <div class="bar thin" role="img" :aria-label="`${fmtBytes(totals.memory.used)} of ${fmtBytes(totals.memory.total)} in use`">
                <div class="fill" :style="{ width: `${(memoryUsed(totals) * 100).toFixed(1)}%` }"></div>
              </div>
              <div class="hint">
                <template v-if="totals.memory.unified_members && !totals.memory.discrete_gpu_members">Unified memory: the GPUs use the same.</template>
                <template v-else-if="totals.memory.unified_members">{{ totals.memory.unified_members }} of the machines share it with their GPU.</template>
                <template v-if="totals.memory.for_models != null"> {{ fmtBytes(totals.memory.for_models) }} left for models.</template>
                <template v-if="totals.vram"> GPU memory: {{ totals.vram.free != null ? `${fmtBytes(totals.vram.free)} free of ` : '' }}{{ fmtBytes(totals.vram.total) }}.</template>
              </div>
            </div>
            <div class="tile">
              <div class="tile-label">Compute</div>
              <div v-for="k in totals.compute" :key="k.backend + k.name" class="tile-line">
                <strong>{{ k.count }} × {{ k.backend }}</strong><span v-if="k.name" class="muted gap">{{ k.name }}</span>
              </div>
            </div>
            <div class="tile">
              <div class="tile-label">Tokens per second</div>
              <div class="tile-value">{{ rate(totals.tokens_per_sec) }} <span class="muted">now</span></div>
              <div class="hint">Best seen: {{ rate(totals.peak_tokens_per_sec) }} (the sum of each member's observed peak, not a capacity).</div>
            </div>
            <div class="tile">
              <div class="tile-label">Requests</div>
              <div class="tile-value">{{ totals.requests }} <span class="muted">running</span></div>
            </div>
          </div>
        </section>

        <section class="block-section" aria-labelledby="cl-models-h">
          <h2 id="cl-models-h">Loaded models <span class="count">{{ totals.models.length }}</span></h2>
          <p v-if="!totals.models.length" class="empty-note">No model is loaded on any member.</p>
          <div v-else class="table-wrap">
            <table class="cache">
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  <th scope="col">On</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="m in totals.models" :key="m.id + m.members.join()">
                  <td><span class="mono">{{ m.id }}</span><span v-if="m.split" class="badge flat gap">split</span></td>
                  <td>{{ m.split ? `${m.members[0]} (first layers) and ${m.members.slice(1).join(', ')} (the rest)` : m.members.join(', ') }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <section class="block-section" aria-labelledby="cl-members-h">
          <h2 id="cl-members-h">Members</h2>
          <div class="table-wrap">
            <table class="cache live">
              <thead>
                <tr>
                  <th scope="col">Machine</th>
                  <th scope="col">State</th>
                  <th scope="col">Compute</th>
                  <th scope="col" class="num-col">Memory</th>
                  <th scope="col">Models</th>
                  <th scope="col" class="num-col">Requests</th>
                  <th scope="col" class="num-col">tok/s</th>
                  <th scope="col"><span class="sr-only">Actions</span></th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="m in members" :key="m.id">
                  <td>
                    <strong>{{ m.name }}</strong><span v-if="m.self" class="hint gap">this machine</span>
                    <div class="hint">oxinfer {{ m.version || '?' }} · <span class="mono">{{ m.id.slice(0, 8) }}</span></div>
                  </td>
                  <td>
                    <span :class="['badge', 'flat', badge(m)[1]]">{{ badge(m)[0] }}</span>
                    <div v-if="m.error" class="hint">{{ m.error }}</div>
                    <div v-if="m.upgrade?.note" class="hint">{{ m.upgrade.note }}</div>
                    <div v-if="m.reverse?.kept" class="hint">It cannot dial this machine: {{ m.reverse.kept }} reverse links are kept open to it.</div>
                  </td>
                  <td>
                    {{ deviceLine(m.device) }}
                    <div v-if="m.device?.cores" class="hint">{{ m.device.cores }} cores, {{ m.device.cpu }}</div>
                  </td>
                  <td class="num-col">
                    <template v-if="m.memory?.total">{{ fmtBytes(m.memory.available ?? m.memory.total) }} <span class="muted">free of {{ fmtBytes(m.memory.total) }}</span></template>
                    <template v-else>—</template>
                    <div v-if="memoryKind(m.device)" class="hint">{{ memoryKind(m.device) }}</div>
                    <div v-if="m.memory?.free != null" class="hint">{{ fmtBytes(m.memory.free) }} for models</div>
                  </td>
                  <td>
                    <div v-for="x in m.models || []" :key="x.id">
                      <span class="mono">{{ x.id }}</span><span class="hint gap">{{ fmtBytes(x.memory) }}{{ x.device ? `, ${x.device}` : '' }}{{ x.split ? `, first layers; the rest on ${x.split.worker_name}` : '' }}</span>
                    </div>
                    <div v-for="x in m.tails || []" :key="'t' + x.model + x.front">
                      <span class="mono">{{ x.model }}</span><span class="hint gap">{{ fmtBytes(x.bytes) }}, last layers (from layer {{ x.from }})</span>
                    </div>
                    <span v-if="!(m.models || []).length && !(m.tails || []).length">—</span>
                  </td>
                  <td class="num-col">{{ m.load?.requests ?? '—' }}<div v-if="m.inflight" class="hint">{{ m.inflight }} sent from here</div></td>
                  <td class="num-col">{{ m.load ? rate(m.load.tokens_per_sec) : '—' }}<div v-if="m.load" class="hint">best seen {{ rate(m.load.peak_tokens_per_sec) }}</div></td>
                  <td><button v-if="!m.self && m.state === 'down'" type="button" class="link" :disabled="readOnly" @click="forget(m)">Forget</button></td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <section class="block-section" aria-labelledby="cl-links-h">
          <h2 id="cl-links-h">Links from this machine</h2>
          <p class="hint">Each address a member is known at is tried and measured: the round trip of a small request, the rate of a short burst through the encrypted link, the smaller of the two interfaces' MTUs and link speeds. The address in use is the working one that costs least. A member that no address reaches (behind a NAT) keeps connections open to this machine instead: a reverse link, measured the same way.</p>
          <div class="table-wrap">
            <table class="cache live">
              <thead>
                <tr>
                  <th scope="col">To</th>
                  <th scope="col">Address</th>
                  <th scope="col" class="num-col">Round trip</th>
                  <th scope="col" class="num-col">Throughput</th>
                  <th scope="col" class="num-col">MTU</th>
                  <th scope="col" class="num-col">Link speed</th>
                  <th scope="col">Through</th>
                </tr>
              </thead>
              <tbody>
                <template v-for="m in members.filter((x) => !x.self)" :key="m.id">
                  <tr v-for="l in m.links" :key="m.id + l.addr">
                    <td>{{ m.name }}</td>
                    <td>
                      <template v-if="l.reverse">Reverse link <span class="hint">(it connects to this machine; {{ l.parked }} open)</span></template>
                      <span v-else class="mono">{{ l.addr }}</span><span v-if="l.preferred" class="badge flat good gap">in use</span><span v-else-if="l.ok === false" class="badge flat warn gap">{{ l.reverse ? 'not answering' : 'unreachable' }}</span>
                      <div v-if="l.error && l.ok === false" class="hint">{{ l.error }}</div>
                    </td>
                    <td class="num-col">{{ ms(l.rtt_us) }}</td>
                    <td class="num-col">{{ speed(l.bytes_per_sec) }}</td>
                    <td class="num-col">{{ l.mtu ?? '—' }}</td>
                    <td class="num-col">{{ linkSpeed(l.link_mbps) }}</td>
                    <td class="mono">{{ l.iface || '—' }}</td>
                  </tr>
                </template>
              </tbody>
            </table>
          </div>
        </section>
      </template>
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
.block-section + .block-section {
  margin-top: 2.25rem;
}
.count {
  margin-left: 0.3rem;
  color: var(--muted);
  font-weight: 500;
  font-size: 0.85rem;
}
.muted {
  color: var(--muted);
}
.empty-note {
  margin: 0.5rem 0 0;
  color: var(--muted);
  font-family: var(--display);
  font-size: 1.15rem;
}
.tiles {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(13rem, 1fr));
  gap: 1.25rem 2rem;
  margin-top: 0.75rem;
}
.tile-label {
  font-family: var(--display);
  font-weight: 600;
  color: var(--muted);
  font-size: 0.9rem;
}
.tile-value {
  font-family: var(--display);
  font-size: 1.5rem;
  font-variant-numeric: tabular-nums;
}
.tile-value .muted {
  font-size: 0.9rem;
}
.tile-line {
  margin-top: 0.2rem;
}
.table-wrap {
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
.cache .hint {
  margin-top: 0.1rem;
}
.live td {
  font-variant-numeric: tabular-nums;
}
.num-col {
  text-align: right;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.bar.thin {
  height: 4px;
  margin-top: 0.3rem;
  min-width: 6rem;
}
.badge.flat {
  margin-left: 0;
}
.gap,
.badge.flat.gap {
  margin-left: 0.45rem;
}
.secret {
  overflow-wrap: anywhere;
  user-select: all;
  font-size: 0.85rem;
}
.seeds {
  padding-left: 1.1rem;
}
.warn-text {
  color: var(--copper);
}
.side form .primary,
.side form .quiet {
  margin-top: 0.6rem;
}
@media (max-width: 760px) {
  .manage {
    grid-template-columns: 1fr;
  }
}
</style>
