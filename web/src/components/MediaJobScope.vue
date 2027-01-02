<script setup>
// Jobs can outlive an individual tool but never the signed-in user.
// Each access change unmounts this provider and stops its poller.
import { provide, watch } from 'vue';
import { useBackgroundJobs } from '../lib/backgroundJobs.js';
import { store } from '../lib/native.js';

const jobs = useBackgroundJobs(store.api, 'media');
provide('mediaJobs', jobs);
watch(jobs.active, active => { store.running.mediaJobs = active; });
</script>

<template><slot /></template>
