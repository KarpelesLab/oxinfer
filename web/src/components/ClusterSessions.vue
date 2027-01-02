<script setup>
// A model may be loaded on several members. The per-session rate is what
// the scheduler sees. The cluster's headline rate combines every session.
import { computed, ref } from 'vue';
import ClusterRoute from './ClusterRoute.vue';
import { store, refresh, fmtBytes } from '../lib/native.js';

const props = defineProps({ models: Array, members: Array, readOnly: Boolean });
const emit = defineEmits(['changed']);
const pending = ref(null);
const error = ref('');
const notice = ref('');

const groups = computed(() => {
  const byId = new Map((store.cluster?.models || []).map(m => [m.id, m]));
  const seen = new Set();
  return props.models.map(model => {
    const spec = byId.get(model.id);
    const copies = [];
    const standby = [];
    for (const node of props.members) {
      const live = node.models?.find(m => m.id === model.id);
      // Totals list split pairs separately from full copies of the same ID.
      if (live && (!!live.split !== !!model.split || (model.split && model.members[0] !== node.name))) continue;
      if (live && ['up', 'draining', 'upgrading'].includes(node.state)) {
        copies.push({ node, live, rates: node.load?.models?.[model.id] });
      } else if (!model.split && !spec?.split && spec?.source && node.state === 'up') {
        const entry = spec.members?.find(m => m.id === node.id);
        const loading = spec.loading?.some(m => m.id === node.id);
        if (loading || (!entry?.loaded && spec.disk?.some(m => m.id === node.id))) {
          standby.push({ node, loading, failed: entry?.state === 'error' ? entry.load?.error : '' });
        }
      }
    }
    for (const copy of copies) {
      copy.canUnload = !props.readOnly && !model.split && !spec?.split && copy.node.state === 'up' && copy.live.requests === 0
        && copies.some(other => other.node.id !== copy.node.id && other.node.state === 'up');
    }
    // The request routes by ID, even if a split and a full copy coexist.
    const chat = spec?.kind === 'chat' || copies.some(({ live }) => live.kind === 'chat');
    const preview = chat && !seen.has(model.id) && store.status?.admin === true && !props.readOnly;
    seen.add(model.id);
    return { model, spec, copies, standby, preview };
  });
});

function sessions(m) {
  if (m.parallel == null) return m.requests == null ? 'Loaded' : `${m.requests} requests`;
  const running = Math.min(m.parallel, Math.max(0, (m.requests || 0) - (m.queued || 0)));
  return `${running} / ${m.parallel} sessions`;
}

async function change(group, node, action) {
  if (pending.value || props.readOnly) return;
  const id = group.model.id;
  if (action === 'unload' && !window.confirm(`Unload ${id} on ${node.name}? Other copies and files on disk will stay in place.`)) return;
  pending.value = { id, node: node.id };
  notice.value = error.value = '';
  try {
    if (action === 'load') {
      // Preserve the exact model alias, variant and ordered load options.
      await store.api.clusterLoad(group.spec.source, { id, options: group.spec.options, member: node.id });
      notice.value = `Requested a copy of ${id} on ${node.name}. It will take requests once loaded.`;
    } else {
      const result = await store.api.clusterUnload(id, { member: node.id });
      notice.value = result.unloaded ? `Unloaded ${id} on ${node.name}.` : `No copy of ${id} was unloaded on ${node.name}.`;
    }
    await refresh();
    emit('changed');
  } catch (e) {
    error.value = e.message;
  } finally {
    pending.value = null;
  }
}
</script>

<template>
  <div class="sessions">
    <p v-if="error" role="alert" class="error">{{ error }}</p>
    <p v-if="notice" role="status" class="hint">{{ notice }}</p>
    <article v-for="group in groups" :key="JSON.stringify([group.model.id, group.model.members, group.model.split])" class="copies">
      <h3 class="mono">{{ group.model.id }}</h3>
      <p v-if="group.model.split" class="hint">Split · {{ group.model.members[0] }} runs the first layers and {{ group.model.members.slice(1).join(', ') }} runs the rest.</p>
      <p v-else-if="!group.copies.length" class="hint">{{ group.model.members.join(', ') }}</p>
      <div v-for="{ node, live, rates, canUnload } in group.copies" :key="node.id" class="copy">
        <div>
          <strong>{{ node.name }}</strong> <span v-if="live.replica" class="badge flat">Auto copy</span>
          <div class="hint">{{ live.device }}<template v-if="live.vram"> · {{ fmtBytes(live.vram) }} VRAM</template></div>
        </div>
        <div>
          <span>{{ sessions(live) }}</span>
          <div v-if="live.queued" class="queue">{{ live.queued }} queued</div>
        </div>
        <div>
          <template v-if="rates?.session_tokens_per_sec > 0">
            <strong>{{ rates.session_tokens_per_sec.toFixed(1) }}</strong> tok/s per reply
            <div class="hint">Median of {{ rates.session_samples }} {{ rates.session_samples === 1 ? 'reply' : 'replies' }}</div>
          </template>
          <span v-else-if="live.kind === 'chat'" class="hint">No recent decode sample</span>
          <div v-if="rates?.tokens_per_sec > 0" class="hint">{{ rates.tokens_per_sec.toFixed(1) }} tok/s combined now</div>
        </div>
        <button v-if="canUnload" type="button" class="link" :disabled="!!pending" :aria-label="`Unload ${group.model.id} on ${node.name}`" @click="change(group, node, 'unload')">Unload copy</button>
      </div>
      <div v-for="{ node, loading, failed } in group.standby" :key="'standby-' + node.id" class="standby">
        <div>
          <span class="hint">{{ loading ? 'Loading' : 'On disk' }} on </span><strong>{{ node.name }}</strong>
          <div v-if="failed" class="error">{{ failed }}</div>
        </div>
        <button v-if="!loading && !readOnly" type="button" class="quiet" :disabled="!!pending" :aria-label="`Load ${group.model.id} on ${node.name}`" @click="change(group, node, 'load')">{{ pending?.id === group.model.id && pending.node === node.id ? 'Requesting…' : 'Load copy' }}</button>
      </div>
      <ClusterRoute v-if="group.preview" :model="group.model.id" />
    </article>
    <p class="hint">Each loaded copy can serve requests. A model on disk must load first. Rates per reply measure decoding after the first token.</p>
  </div>
</template>

<style scoped>
.sessions { overflow-wrap: anywhere; }
.copies { border-top: 1px solid var(--line); padding: 0.8rem 0; font-variant-numeric: tabular-nums; }
.copies h3 { margin: 0 0 0.5rem; font-size: 0.9rem; }
.copy { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 0.8fr) minmax(0, 1.5fr) auto; }
.copy, .standby { gap: 0.6rem; align-items: center; padding: 0.45rem 0; font-size: 0.9rem; }
.standby { display: flex; flex-wrap: wrap; justify-content: space-between; }
.standby button { margin: 0; }
.queue { color: var(--copper); font-weight: 600; }
@media (max-width: 940px) {
  .copy { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .copy button { justify-self: start; }
}
</style>
