// Only follow jobs started in this tab or opened explicitly with an ID.
// Scope them to the current view and its access key.
import { computed, markRaw, onBeforeUnmount, ref, watch } from 'vue';
import { currentJob, running } from './jobs.js';

export const responseId = id => typeof id === 'string' && /^resp_[a-f0-9]{32}$/.test(id);
export const mediaJobId = id => typeof id === 'string' && /^job_[a-zA-Z0-9_-]{1,160}$/.test(id);

export function useBackgroundJobs(api, type) {
  const media = type === 'media';
  const path = media ? 'v1/jobs/' : 'v1/responses/';
  const validId = media ? mediaJobId : responseId;
  const object = media ? 'job' : 'response';
  function checked(data, id) {
    if (!validId(data?.id) || (id && data.id !== id) || data.object !== object ||
        !['queued', 'in_progress', 'completed', 'incomplete', 'cancelled', 'failed'].includes(data.status)) {
      throw new Error('The server did not return a matching ' + object + '.');
    }
    return data;
  }

  const jobs = ref([]);
  const selected = ref('');
  const job = computed(() => jobs.value.find(j => j.id === selected.value));
  const full = computed(() => jobs.value.length >= 32);
  const controller = new AbortController();
  const { signal } = controller;

  function remember(data, input = '') {
    const { id } = checked(data);
    const summary = input.trim().slice(0, 100);
    jobs.value.unshift({
      id, summary, cancelling: !!data.cancel_requested, data: markRaw(currentJob(null, data)),
      error: '', operation: '', revision: 0, deliveryChecks: 0,
    });
    selected.value = id;
    return jobs.value[0];
  }
  function forget(row) {
    jobs.value = jobs.value.filter(j => j.id !== row.id);
    if (selected.value === row.id) selected.value = jobs.value[0]?.id || '';
  }

  // Cancellation must stay available even if a poll is slow. Ignore a
  // stale reply or network error once a newer request has taken over.
  async function update(row, operation = 'refresh') {
    if (row.operation && !(row.operation === 'refresh' && operation === 'cancel')) return;
    const revision = ++row.revision;
    row.operation = operation;
    row.error = '';
    try {
      const url = path + row.id;
      if (operation === 'delete') {
        const result = await (await api.raw(url, { method: 'DELETE', signal })).json();
        if (result.deleted !== true || result.id !== row.id) throw new Error('Deletion was not confirmed.');
        forget(row);
        return;
      }
      const result = operation === 'cancel' ? await api.post(url + '/cancel', {}, { signal }) : await api.get(url, { signal });
      if (revision === row.revision) {
        const next = currentJob(row.data, checked(result, row.id));
        // A callback update must not replace a signed URL during playback.
        if (operation === 'delivery') {
          if (next.callback_status !== row.data.callback_status) row.data = markRaw({ ...row.data, callback_status: next.callback_status });
          return;
        }
        row.data = markRaw(next);
        // Some pipelines can stop only between steps. An accepted
        // cancellation can still report in_progress for several polls.
        if (operation === 'cancel' || row.data.cancel_requested) row.cancelling = running(row.data);
      }
    } catch (e) {
      if (revision === row.revision && !signal.aborted) row.error = reason(e);
    } finally {
      if (revision === row.revision) row.operation = '';
    }
  }
  function reason(e) {
    return e.status === 404 ? (media ? 'Job' : 'Response') + ' not found. Check the server and API key. The job may have expired or been deleted.' : e.message;
  }
  async function resume(id) {
    if (!validId(id)) throw new Error('Enter a valid ' + object + ' ID.');
    const row = jobs.value.find(j => j.id === id);
    if (row) {
      selected.value = row.id;
      return update(row);
    }
    if (full.value) throw new Error('Forget a job in this tab before opening another.');
    try {
      remember(checked(await api.get(path + id, { signal }), id));
    } catch (e) {
      throw new Error(reason(e));
    }
  }

  const active = computed(() => jobs.value.some(j => running(j.data) && !j.error));
  // Delivery can finish shortly after inference. Bound these checks and
  // keep the result usable even if the receiver never responds.
  const deliveryPending = row => row.data.callback_status === 'pending' && row.deliveryChecks < 3;
  const polling = computed(() => active.value || jobs.value.some(row => !row.error && deliveryPending(row)));
  function poll() {
    if (document.hidden) return;
    for (const row of jobs.value) {
      if (row.error || row.operation) continue;
      if (running(row.data)) update(row);
      else if (deliveryPending(row)) {
        row.deliveryChecks++;
        update(row, 'delivery');
      }
    }
  }
  watch(polling, (busy, _, cleanup) => {
    if (!busy) return;
    const timer = setInterval(poll, 2500);
    document.addEventListener('visibilitychange', poll);
    cleanup(() => {
      clearInterval(timer);
      document.removeEventListener('visibilitychange', poll);
    });
  });
  onBeforeUnmount(() => controller.abort());
  return { jobs, job, selected, active, full, signal, remember, resume, update, forget };
}
