<script setup>
import { computed } from 'vue';
import { newAdapters } from '../lib/adapters.js';

const fields = defineModel({ required: true });
defineProps({ choose: Boolean });
const image = computed(() => fields.value.target === 'image');
const configured = computed(() => {
  const { fixed, named, warm, cache, clip, megabytes } = fields.value;
  return fixed.length || named.length || warm.length || cache !== '' || clip !== '' || megabytes !== '';
});
const choices = computed(() => fields.value.named.filter(f => f.id.trim()));
let next = 0;
const key = () => 'adapter-' + ++next;
function removeNamed(row) {
  fields.value.named.splice(fields.value.named.indexOf(row), 1);
  // Keep the remaining order and scales. Leave an explicit empty slot
  // so the mix cannot silently apply to a different adapter.
  for (const mix of fields.value.warm) {
    for (const layer of mix.layers) if (layer.adapter === row.key) layer.adapter = '';
  }
}
function addMix() {
  const mix = { key: key(), layers: [] };
  addLayer(mix);
  fields.value.warm.push(mix);
}
function addLayer(mix) {
  const option = choices.value.find(row => !mix.layers.some(layer => layer.adapter === row.key));
  if (option) mix.layers.push({ key: key(), adapter: option.key, scale: 1 });
}
function moveUp(list, index) {
  list.splice(index - 1, 0, ...list.splice(index, 1));
}
</script>

<template>
  <details class="more adapters">
    <summary>{{ choose ? 'LoRA adapters' : image ? 'Stable Diffusion LoRAs and caches' : 'Language LoRAs' }}{{ configured ? ' · configured' : '' }}</summary>
    <label v-if="choose" class="block">Adapter target
      <select class="field" :value="fields.target" @change="fields = newAdapters($event.target.value)">
        <option value="">Choose a model type</option>
        <option value="chat">Language model</option>
        <option value="image">Stable Diffusion 1.x, 2.x or XL</option>
      </select>
      <small v-if="configured" class="hint">Changing the target clears these adapter settings.</small>
    </label>
    <template v-if="fields.target">
      <p v-if="image" class="hint">Use compatible Stable Diffusion 1.x, 2.x or XL adapters. Files must be readable on the selected server.</p>
      <p v-else class="hint">For compatible language models, use a PEFT directory or llama.cpp GGUF adapter on the selected server.</p>
      <h4>Fixed adapters</h4>
      <p class="hint">Always active for every request, in the order shown.</p>
      <div v-for="(row, i) in fields.fixed" :key="row.key" class="box">
        <div class="grid">
          <label class="block">Fixed adapter {{ i + 1 }}
            <input class="field" v-model.trim="row.path" spellcheck="false" autocomplete="off" placeholder="Path on server" />
          </label>
          <label class="block">Scale
            <input class="field" type="number" step="any" v-model.number="row.scale" :aria-label="'Fixed scale ' + (i + 1)" />
          </label>
        </div>
        <div class="row-actions wrap">
          <button v-if="i" type="button" class="link" @click="moveUp(fields.fixed, i)">Move up</button>
          <button type="button" class="link" @click="fields.fixed.splice(i, 1)">Remove fixed adapter</button>
        </div>
      </div>
      <button type="button" class="quiet small" @click="fields.fixed.push({ key: key(), path: '', scale: 1 })">Add fixed adapter</button>
      <template v-if="!image && fields.fixed.length">
        <label class="inline"><input type="checkbox" v-model="fields.merge" /> Merge into the weights at load</label>
        <p class="hint">Merging reduces work at inference. Quantized weights can lose precision when quantized again. Leave off to apply the adapters at runtime.</p>
      </template>

      <template v-if="image">
        <h4>Selectable adapters</h4>
        <p class="hint">Callers can choose these by ID in Image or through the API. Each request can mix up to eight.</p>
        <div v-for="(row, i) in fields.named" :key="row.key" class="box">
          <div class="grid">
            <label class="block">Adapter ID {{ i + 1 }}
              <input class="field" v-model.trim="row.id" autocomplete="off" spellcheck="false" placeholder="ink" />
            </label>
            <label class="block">Adapter file {{ i + 1 }}
              <input class="field" v-model.trim="row.path" autocomplete="off" spellcheck="false" placeholder="Path on server" />
            </label>
          </div>
          <button type="button" class="link" @click="removeNamed(row)">Remove selectable adapter</button>
        </div>
        <button type="button" class="quiet small" @click="fields.named.push({ key: key(), id: '', path: '' })">Register adapter</button>

        <h4>Cache and startup</h4>
        <div class="grid">
          <label class="block">Mix cache (0–16)<input class="field" v-model.trim="fields.cache" inputmode="numeric" placeholder="1" /></label>
          <label class="block">Mix cache size (MiB)<input class="field" v-model.trim="fields.megabytes" inputmode="numeric" placeholder="No limit" /></label>
          <label class="block">CLIP cache (0–16)<input class="field" v-model.trim="fields.clip" inputmode="numeric" placeholder="Empty prompt only" /></label>
        </div>
        <p class="hint">Set the mix cache to zero to release each blend after use. The size limit covers changed matrices. Allow extra memory for device copies and generation.</p>
        <p class="hint">A positive CLIP cache keeps prompt tokens and embeddings in memory across requests by different users. Zero turns it off.</p>
        <template v-if="fields.named.length || fields.warm.length">
          <h4>Prepare mixes at load</h4>
          <p class="hint">The first matching request can skip the CPU merge. Match the order and scales exactly. Prepared mixes must fit the cache and can be evicted later.</p>
          <div v-for="(mix, i) in fields.warm" :key="mix.key" class="box">
            <strong>Mix {{ i + 1 }}</strong>
            <div v-for="(layer, j) in mix.layers" :key="layer.key">
              <div class="grid">
                <label class="block">Adapter
                  <select class="field" v-model="layer.adapter" :aria-label="'Mix ' + (i + 1) + ' adapter ' + (j + 1)">
                    <option value="">Choose adapter</option>
                    <option v-for="f of choices" :key="f.key" :value="f.key" :disabled="mix.layers.some(l => l !== layer && l.adapter === f.key)">{{ f.id }}</option>
                  </select>
                </label>
                <label class="block">Scale
                  <input type="number" class="field" v-model.number="layer.scale" min="-4" max="4" step="any" :aria-label="'Mix ' + (i + 1) + ' scale ' + (j + 1)" />
                </label>
              </div>
              <div class="row-actions wrap">
                <button v-if="j" type="button" class="link" @click="moveUp(mix.layers, j)">Move up</button>
                <button v-if="mix.layers.length > 1" type="button" class="link" @click="mix.layers.splice(j, 1)">Remove from mix</button>
              </div>
            </div>
            <div class="row-actions wrap">
              <button type="button" class="quiet small" @click="addLayer(mix)" :disabled="mix.layers.length >= Math.min(8, choices.length)">Add to mix</button>
              <button type="button" class="link" @click="fields.warm.splice(i, 1)">Remove mix</button>
            </div>
          </div>
          <button type="button" class="quiet small" @click="addMix" :disabled="!choices.length || fields.warm.length >= 16">Prepare a mix</button>
        </template>
      </template>
      <div v-if="configured" class="reset">
        <button type="button" class="link" @click="fields = newAdapters(fields.target)">Clear adapter settings</button>
      </div>
    </template>
  </details>
</template>

<style scoped>
.adapters { margin-top: 1rem; overflow-wrap: anywhere; }
h4 { margin: .85rem 0 0; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 10rem), 1fr)); gap: 0 .7rem; }
.block, .field { min-width: 0; }
.box { border: 1px solid var(--line); border-radius: .6rem; padding: .75rem; margin: .5rem 0; }
.box .block { margin: 0 0 .4rem; }
.box .row-actions { margin-top: .4rem; }
.reset { margin-top: 1rem; }
</style>
