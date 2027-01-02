<script>
// Compute availability once per inventory, even on a long chat transcript.
import { computed, inject } from 'vue';
import { modelsOf, store } from '../lib/native.js';

const canChat = computed(() => modelsOf('chat').length > 0);
const canStore = computed(() => !!store.status?.response_storage && modelsOf('responses').length > 0);
const canSpeak = computed(() => modelsOf('speech').length > 0);
</script>

<script setup>
defineProps({ text: String, reply: Boolean, background: Boolean });
const open = inject('openText', null);
</script>

<template>
  <template v-if="open && text">
    <button v-if="!reply && canChat" type="button" class="link" :disabled="!!store.running.chat"
      title="Open a draft in chat" @click="open('chat', text)">Use in chat</button>
    <button v-if="background && canStore" type="button" class="link" @click="open('responses', text)">Draft background reply</button>
    <button v-if="canSpeak" type="button" class="link" :disabled="!!store.running.speech"
      title="Review the text and voice before generating audio" @click="open('speak', text)">Use in speech</button>
  </template>
</template>
