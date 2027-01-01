<script setup>
// Commands are fixed templates, never interpolated catalog or cluster text.
import { computed, ref } from 'vue';
import CopyText from './CopyText.vue';

const props = defineProps({ runtime: { type: String, required: true } });
const specs = {
  skycua: { name: 'SkyCUA', port: 8000, model: 'sky=Accio-Lab/SkyCUA-27B', next: 'Tools → Computer use' },
  joi: { name: 'Joi', port: 8834, model: 'avatar=tencent/Joi-C1-Avatar', next: 'Create → Video' },
  fermion: { name: 'Fermion', port: 8000, model: 'n=FermionResearch/Neutrino-2', next: 'Chat' },
};
const spec = computed(() => specs[props.runtime]);
const port = ref(spec.value.port);
const valid = computed(() => Number.isInteger(port.value) && port.value > 0 && port.value <= 65535);
const command = computed(() => `oxinfer web --model ${spec.value.model} --${props.runtime}-port ${port.value}`);
</script>

<template>
  <section class="stack guide" :aria-label="spec.name + ' service setup'">
    <h4>Prepare {{ spec.name }} on the oxinfer host</h4>
    <template v-if="runtime === 'skycua'">
      <p>Install the <a href="https://github.com/Accio-org/SkyCUA#quick-start-with-the-skycua-vllm-engine" target="_blank" rel="noreferrer">SkyCUA runtime</a>.
        Set <code>MODEL</code> to a folder for the policy and base model.</p>
      <code>hf download Accio-Lab/SkyCUA-27B --local-dir "$MODEL"</code>
      <code>skycua-serve --model "$MODEL" --backend vllm</code>
      <p>Review proposed actions on a screenshot. The tool leaves desktop control to you.</p>
    </template>
    <template v-else-if="runtime === 'fermion'">
      <p>Review the <a href="https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md" target="_blank" rel="noreferrer">Fermion license</a>
        and <a href="https://www.fermionresearch.com/docs/quickstart/" target="_blank" rel="noreferrer">install Fermion</a>.
        Fermion downloads and manages the weights. Use its listening port below.</p>
      <code>fermion serve neutrino-2</code>
    </template>
    <template v-else>
      <p>Review the <a href="https://huggingface.co/tencent/Joi-C1-Avatar/blob/main/LICENSE-Model.txt" target="_blank" rel="noreferrer">model license</a>
        and follow <a href="https://github.com/Tencent/Joi-C1-Avatar#readme" target="_blank" rel="noreferrer">Tencent’s installation instructions</a>.
        In the activated environment, run these commands from the Joi checkout. The service keeps its own inputs and outputs.</p>
      <code>python run.py assets prepare --scope upload</code>
      <code>python run.py assets verify --scope upload</code>
      <code v-if="valid">python run.py serve --port {{ port }}</code>
    </template>
    <label>{{ spec.name }} port
      <input type="number" min="1" max="65535" step="1" v-model.number="port" :aria-invalid="!valid" />
    </label>
    <p v-if="!valid" role="alert" class="error">Enter a port from 1 to 65535.</p>
    <template v-else>
      <p>Keep the service on loopback. Start oxinfer on a different port in another terminal, then open <strong>{{ spec.next }}</strong>.</p>
      <code>{{ command }}</code>
      <CopyText :key="command" :label="'Copy ' + spec.name + ' setup command'" :text="command" caption="Copy command" />
    </template>
  </section>
</template>

<style scoped>
.guide { min-width: 0; font-size: .92rem; gap: .6rem; }
.guide p, .guide h4 { margin: 0; }
.guide > code { display: block; padding: .45rem .65rem; background: var(--surface); overflow-wrap: anywhere; }
.guide input { width: 6rem; margin-left: .35rem; padding: .3rem; background: var(--surface); border: 1px solid var(--line); border-radius: 4px; }
.guide button { justify-self: start; }
</style>
